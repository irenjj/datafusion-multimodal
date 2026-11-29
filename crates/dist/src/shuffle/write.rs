// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use datafusion::arrow::array::{Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::arrow::ipc::CompressionType;
use datafusion::arrow::ipc::writer::{
    DictionaryTracker, IpcDataGenerator, IpcWriteContext, IpcWriteOptions, StreamWriter,
    write_message,
};
use datafusion::common::{Result, exec_datafusion_err, exec_err, plan_err};
use datafusion::physical_plan::metrics::Time;
use datafusion::physical_plan::repartition::BatchPartitioner;
use datafusion::physical_plan::{Partitioning, SendableRecordBatchStream};
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, PutPayloadMut};
use sha2::{Digest, Sha256};

use super::{
    IPC_END, MAX_SINGLE_PUT_BYTES, ShufflePartitionRange, ShufflePartitioning,
    ShuffleSplitCheckpoint, attempt_path, checksum,
};
use crate::sink::{stage_path, write_immutable};

/// Compression for the Arrow IPC streams. Availability depends on Cargo feature unification.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub enum ShuffleCompression {
    /// Write plain IPC. Available in every build.
    #[default]
    Uncompressed,
    /// Write IPC with LZ4 frame compression.
    Lz4,
    /// Write IPC with Zstandard compression.
    Zstd,
}

impl ShuffleCompression {
    /// Probe the linked Arrow writer with a nonempty batch.
    pub fn is_available(self) -> bool {
        self.options().is_ok()
    }

    fn options(self) -> Result<IpcWriteOptions> {
        let compression = match self {
            Self::Uncompressed => return Ok(IpcWriteOptions::default()),
            Self::Lz4 => CompressionType::LZ4_FRAME,
            Self::Zstd => CompressionType::ZSTD,
        };
        let options =
            IpcWriteOptions::default().try_with_compression(Some(compression))?;
        let batch = RecordBatch::try_from_iter([(
            "probe",
            Arc::new(Int32Array::from(vec![0; 64])) as _,
        )])?;
        let mut writer = StreamWriter::try_new_with_options(
            io::sink(),
            &batch.schema(),
            options.clone(),
        )?;
        writer.write(&batch).map_err(|error| {
            exec_datafusion_err!("Arrow IPC compression {self:?} is unavailable: {error}")
        })?;
        Ok(options)
    }
}

/// Limits and encoding for one map attempt.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct ShuffleWriteOptions {
    /// Total encoded bucket bytes retained in memory while ingesting batches.
    /// Zero spills all nonempty buckets. IPC encoding may also allocate scratch for one batch.
    pub buffer_bytes: usize,
    /// Hard limit on the assembled single PUT, whose payload is resident in memory.
    pub max_put_bytes: u64,
    /// Requested IPC compression. Unavailable codecs cause a construction error.
    pub compression: ShuffleCompression,
}

impl Default for ShuffleWriteOptions {
    fn default() -> Self {
        Self {
            buffer_bytes: 8 * 1024 * 1024,
            max_put_bytes: 128 * 1024 * 1024,
            compression: ShuffleCompression::Uncompressed,
        }
    }
}

/// Writes all buckets of one map attempt to one immutable object.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct ConsolidatedShuffleSink {
    store: Arc<dyn ObjectStore>,
    stage_root: Path,
    schema: SchemaRef,
    partitioning: Partitioning,
    options: ShuffleWriteOptions,
    ipc_options: IpcWriteOptions,
}

impl ConsolidatedShuffleSink {
    /// Build a sink. `UnknownPartitioning(1)` requests a gather.
    pub fn try_new(
        store: Arc<dyn ObjectStore>,
        stage_root: Path,
        schema: SchemaRef,
        partitioning: Partitioning,
        options: ShuffleWriteOptions,
    ) -> Result<Self> {
        ShufflePartitioning::try_from(&partitioning)?;
        if !(1..=MAX_SINGLE_PUT_BYTES).contains(&options.max_put_bytes) {
            return plan_err!(
                "Shuffle single PUT limit must be in 1..={MAX_SINGLE_PUT_BYTES} bytes"
            );
        }
        // Validate the IPC schema also for splits that never produce a batch.
        StreamWriter::try_new(io::sink(), &schema)?;
        Ok(Self {
            store,
            stage_root,
            schema,
            partitioning,
            ipc_options: options.compression.options()?,
            options,
        })
    }

    /// Write an independent map input. Round robin starts at bucket zero.
    pub async fn write(
        &self,
        split_id: u64,
        attempt_id: u32,
        input: SendableRecordBatchStream,
    ) -> Result<ShuffleSplitCheckpoint> {
        self.write_partition(split_id, attempt_id, 0, 1, input)
            .await
    }

    /// Write a map input with its original partition index and partition count.
    ///
    /// The input coordinates seed round robin exactly as in `RepartitionExec`.
    pub async fn write_partition(
        &self,
        split_id: u64,
        attempt_id: u32,
        input_partition: usize,
        input_partitions: usize,
        mut input: SendableRecordBatchStream,
    ) -> Result<ShuffleSplitCheckpoint> {
        if attempt_id > u32::from(u16::MAX) {
            return exec_err!(
                "Shuffle attempt {attempt_id} exceeds the four-digit path limit"
            );
        }
        if input_partition >= input_partitions || input.schema() != self.schema {
            return exec_err!(
                "Shuffle input partition or stream schema does not match the sink"
            );
        }

        let count = self.partitioning.partition_count();
        let mut partitioner = match &self.partitioning {
            Partitioning::UnknownPartitioning(1) => None,
            partitioning => Some(BatchPartitioner::try_new(
                partitioning.clone(),
                Time::new(),
                input_partition,
                input_partitions,
            )?),
        };
        let mut buffers =
            Buckets::new(count, &self.schema, &self.ipc_options, self.options);
        while let Some(batch) = input.try_next().await? {
            if batch.schema() != self.schema {
                return exec_err!("Shuffle batch schema does not match the sink");
            }
            // Pass empty batches to the round-robin partitioner so they advance its cursor.
            match &mut partitioner {
                Some(partitioner) => partitioner
                    .partition(batch, |index, bucket| buffers.push(index, &bucket))?,
                None => buffers.push(0, &batch)?,
            }
        }

        let (payload, partitions, sha256) = buffers.finish()?;
        let object_path = attempt_path(split_id, attempt_id);
        let path = stage_path(&self.stage_root, &object_path);
        let total_len = payload.content_length() as u64;
        write_immutable(self.store.as_ref(), &path, payload.freeze(), &sha256).await?;
        Ok(ShuffleSplitCheckpoint {
            split_id,
            attempt_id,
            object_path,
            total_len,
            partitions,
            sha256,
        })
    }
}

struct Buckets<'a> {
    buckets: Vec<Bucket>,
    budget: Budget,
    options: &'a IpcWriteOptions,
    generator: IpcDataGenerator,
    schema_header: Vec<u8>,
    dict_count: usize,
}

impl<'a> Buckets<'a> {
    fn new(
        partitions: usize,
        schema: &Schema,
        options: &'a IpcWriteOptions,
        limits: ShuffleWriteOptions,
    ) -> Self {
        let generator = IpcDataGenerator::default();
        let mut tracker = DictionaryTracker::new(false);
        let schema_header = generator
            .schema_to_bytes_with_dictionary_tracker(schema, &mut tracker, options)
            .ipc_message;
        Self {
            buckets: (0..partitions).map(|_| Bucket::default()).collect(),
            budget: Budget {
                remaining: limits.buffer_bytes,
                len: 0,
                max_len: limits.max_put_bytes,
                spill: SpillDirectory::default(),
            },
            options,
            generator,
            schema_header,
            dict_count: tracker.dict_id().len(),
        }
    }

    fn push(&mut self, index: usize, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let bucket = &mut self.buckets[index];
        let mut writer = BucketWriter {
            bucket,
            budget: &mut self.budget,
            index,
            file: None,
        };
        if writer.bucket.rows == 0 {
            let schema = datafusion::arrow::ipc::writer::EncodedData {
                ipc_message: self.schema_header.clone(),
                arrow_data: vec![],
            };
            write_message(&mut writer, schema, self.options)?;
        }

        // Emit complete dictionaries for each batch. A tracker per bucket would
        // otherwise retain Arrow arrays outside the encoded bucket budget.
        let mut tracker = DictionaryTracker::new(false);
        for _ in 0..self.dict_count {
            tracker.next_dict_id();
        }
        let (dicts, encoded) = self.generator.encode(
            batch,
            &mut tracker,
            self.options,
            &mut IpcWriteContext::default(),
        )?;
        for message in dicts.into_iter().chain(std::iter::once(encoded)) {
            write_message(&mut writer, message, self.options)?;
        }
        writer.bucket.rows = writer
            .bucket
            .rows
            .checked_add(batch.num_rows() as u64)
            .ok_or_else(|| exec_datafusion_err!("Shuffle row count overflow"))?;
        Ok(())
    }

    fn finish(mut self) -> Result<(PutPayloadMut, Vec<ShufflePartitionRange>, String)> {
        let mut payload = PutPayloadMut::new();
        let mut ranges = Vec::with_capacity(self.buckets.len());
        let mut hash = Sha256::new();
        for (index, mut bucket) in self.buckets.into_iter().enumerate() {
            if bucket.rows != 0 {
                BucketWriter {
                    bucket: &mut bucket,
                    budget: &mut self.budget,
                    index,
                    file: None,
                }
                .write_all(&IPC_END)?;
            }
            let rows = bucket.rows;
            let bytes = bucket.into_bytes()?;
            ranges.push(ShufflePartitionRange {
                offset: payload.content_length() as u64,
                len: bytes.len() as u64,
                rows,
                sha256: checksum(&bytes),
            });
            if !bytes.is_empty() {
                hash.update(&bytes);
                payload.push(bytes.into());
            }
        }
        Ok((payload, ranges, hex::encode(hash.finalize())))
    }
}

#[derive(Default)]
struct Bucket {
    data: Vec<u8>,
    spill: Option<PathBuf>,
    len: u64,
    rows: u64,
}

impl Bucket {
    fn into_bytes(self) -> Result<Vec<u8>> {
        if let Some(path) = &self.spill {
            let len = usize::try_from(self.len).map_err(|_| {
                exec_datafusion_err!("Shuffle spill cannot fit in a single PUT")
            })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|error| {
                exec_datafusion_err!("Cannot allocate shuffle PUT payload: {error}")
            })?;
            File::open(path)?
                .take(self.len + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() != len {
                return exec_err!("Shuffle spill size changed before upload");
            }
            return Ok(bytes);
        }
        Ok(self.data)
    }
}

struct Budget {
    remaining: usize,
    len: u64,
    max_len: u64,
    spill: SpillDirectory,
}

struct BucketWriter<'a> {
    bucket: &'a mut Bucket,
    budget: &'a mut Budget,
    index: usize,
    file: Option<File>,
}

impl Write for BucketWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let len = data.len() as u64;
        if len > self.budget.max_len - self.budget.len {
            return Err(io::Error::other(format!(
                "Shuffle attempt exceeds the single PUT limit of {} bytes",
                self.budget.max_len,
            )));
        }

        if self.bucket.spill.is_none() && data.len() <= self.budget.remaining {
            self.bucket
                .data
                .try_reserve_exact(data.len())
                .map_err(io::Error::other)?;
            self.bucket.data.extend_from_slice(data);
            self.budget.remaining -= data.len();
        } else {
            self.spill_file()?.write_all(data)?;
        }
        self.budget.len += len;
        self.bucket.len += len;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.as_mut().map_or(Ok(()), Write::flush)
    }
}

impl BucketWriter<'_> {
    fn spill_file(&mut self) -> io::Result<&mut File> {
        if self.file.is_none() {
            let file = if let Some(path) = &self.bucket.spill {
                OpenOptions::new().append(true).open(path)?
            } else {
                let path = self.budget.spill.get()?.join(self.index.to_string());
                let mut file = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(&path)?;
                file.write_all(&self.bucket.data)?;
                self.budget.remaining += self.bucket.data.len();
                self.bucket.data = Vec::new();
                self.bucket.spill = Some(path);
                file
            };
            self.file = Some(file);
        }
        self.file
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing shuffle spill file"))
    }
}

#[derive(Default)]
struct SpillDirectory(Option<PathBuf>);

impl SpillDirectory {
    fn get(&mut self) -> io::Result<&FsPath> {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        if self.0.is_none() {
            let mut dir = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir.mode(0o700);
            }
            let epoch = SystemTime::UNIX_EPOCH.elapsed().map_err(io::Error::other)?;
            let name = format!(
                "df-dist-shuffle-{}-{}-{}",
                std::process::id(),
                epoch.as_nanos(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            );
            let path = std::env::temp_dir().join(name);
            dir.create(&path)?;
            self.0 = Some(path);
        }
        self.0
            .as_deref()
            .ok_or_else(|| io::Error::other("Missing shuffle spill directory"))
    }
}

impl Drop for SpillDirectory {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_dir_all(path);
        }
    }
}
