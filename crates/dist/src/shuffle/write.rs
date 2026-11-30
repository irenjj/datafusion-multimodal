// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Cursor, Read, Write};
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
    IPC_END, MAX_SEGMENTS, MAX_SINGLE_PUT_BYTES, ShufflePartitionRange,
    ShufflePartitionSlice, ShufflePartitioning, ShuffleSegment, ShuffleSplitCheckpoint,
    attempt_path, checksum, segment_path,
};
use crate::sink::{stage_path, write_immutable};

// Enough room for a typical small IPC stream. Large messages may span segments.
const MIN_SEGMENT_BYTES: u64 = 512;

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
    /// Hard limit on each single PUT, including when below `max_segment_bytes`.
    /// A limit below 512 bytes only permits single-object attempts.
    pub max_put_bytes: u64,
    /// Maximum bytes per segment, including portions of IPC framing and batches.
    pub max_segment_bytes: u64,
    /// Requested IPC compression. Unavailable codecs cause a construction error.
    pub compression: ShuffleCompression,
}

impl Default for ShuffleWriteOptions {
    fn default() -> Self {
        Self {
            buffer_bytes: 8 * 1024 * 1024,
            max_put_bytes: 128 * 1024 * 1024,
            max_segment_bytes: 64 * 1024 * 1024,
            compression: ShuffleCompression::Uncompressed,
        }
    }
}

impl ShuffleWriteOptions {
    fn segment_limit(self) -> u64 {
        self.max_segment_bytes.min(self.max_put_bytes)
    }

    pub(crate) fn validate_segment_limit(self) -> Result<()> {
        if !(MIN_SEGMENT_BYTES..=MAX_SINGLE_PUT_BYTES).contains(&self.max_segment_bytes)
            || usize::try_from(self.max_segment_bytes).is_err()
        {
            return plan_err!(
                "Shuffle segment limit must be in {MIN_SEGMENT_BYTES}..={MAX_SINGLE_PUT_BYTES} bytes and fit the target address space"
            );
        }
        Ok(())
    }
}

/// Writes all buckets of a map attempt to immutable objects in bucket order.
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
        options.validate_segment_limit()?;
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
        let mut writer = self.begin_partition(
            split_id,
            attempt_id,
            input_partition,
            input_partitions,
            &input.schema(),
        )?;
        while let Some(batch) = input.try_next().await? {
            writer.push(&batch)?;
        }
        writer.finish().await
    }

    pub(crate) fn begin_partition(
        &self,
        split_id: u64,
        attempt_id: u32,
        input_partition: usize,
        input_partitions: usize,
        schema: &SchemaRef,
    ) -> Result<ShufflePartitionWriter<'_>> {
        if attempt_id > u32::from(u16::MAX) {
            return exec_err!(
                "Shuffle attempt {attempt_id} exceeds the four-digit path limit"
            );
        }
        if input_partition >= input_partitions || schema != &self.schema {
            return exec_err!(
                "Shuffle input partition or stream schema does not match the sink"
            );
        }

        let count = self.partitioning.partition_count();
        let partitioner = match &self.partitioning {
            Partitioning::UnknownPartitioning(1) => None,
            partitioning => Some(BatchPartitioner::try_new(
                partitioning.clone(),
                Time::new(),
                input_partition,
                input_partitions,
            )?),
        };
        Ok(ShufflePartitionWriter {
            sink: self,
            split_id,
            attempt_id,
            partitioner,
            buffers: Buckets::new(count, &self.schema, &self.ipc_options, self.options),
        })
    }

    async fn write_segment(
        &self,
        split_id: u64,
        attempt_id: u32,
        index: usize,
        payload: PutPayloadMut,
        sha256: String,
    ) -> Result<ShuffleSegment> {
        let object_path = segment_path(split_id, attempt_id, index);
        let path = stage_path(&self.stage_root, &object_path);
        let len = payload.content_length() as u64;
        write_immutable(self.store.as_ref(), &path, payload.freeze(), &sha256).await?;
        Ok(ShuffleSegment {
            object_path,
            len,
            sha256,
        })
    }
}

pub(crate) struct ShufflePartitionWriter<'a> {
    sink: &'a ConsolidatedShuffleSink,
    split_id: u64,
    attempt_id: u32,
    partitioner: Option<BatchPartitioner>,
    buffers: Buckets<'a>,
}

impl ShufflePartitionWriter<'_> {
    pub(crate) fn push(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.schema_ref() != &self.sink.schema {
            return exec_err!("Shuffle batch schema does not match the sink");
        }
        // Pass empty batches to the round-robin partitioner so they advance its cursor.
        match &mut self.partitioner {
            Some(partitioner) => partitioner.partition(batch.clone(), |index, bucket| {
                self.buffers.push(index, &bucket)
            }),
            None => self.buffers.push(0, batch),
        }
    }

    pub(crate) async fn finish(self) -> Result<ShuffleSplitCheckpoint> {
        self.buffers
            .finish(self.sink, self.split_id, self.attempt_id)
            .await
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
        let segment_limit = limits.segment_limit();
        let (max_len, limit) = if segment_limit < MIN_SEGMENT_BYTES {
            (limits.max_put_bytes, "single PUT limit")
        } else {
            (
                segment_limit * MAX_SEGMENTS as u64,
                "segmented attempt limit",
            )
        };
        Self {
            buckets: (0..partitions).map(|_| Bucket::default()).collect(),
            budget: Budget {
                remaining: limits.buffer_bytes,
                len: 0,
                max_len,
                limit,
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

    async fn finish(
        mut self,
        sink: &ConsolidatedShuffleSink,
        split_id: u64,
        attempt_id: u32,
    ) -> Result<ShuffleSplitCheckpoint> {
        for (index, bucket) in self.buckets.iter_mut().enumerate() {
            if bucket.rows != 0 {
                BucketWriter {
                    bucket,
                    budget: &mut self.budget,
                    index,
                    file: None,
                }
                .write_all(&IPC_END)?;
            }
        }

        let total_len = self.budget.len;
        let segment_limit = sink.options.segment_limit();
        let segmented = total_len > segment_limit;
        let mut segments = Vec::new();
        let mut partitions = Vec::with_capacity(self.buckets.len());
        let mut payload = PutPayloadMut::new();
        let mut attempt_hash = Sha256::new();
        let mut segment_hash = Sha256::new();
        let mut logical_offset = 0;
        for bucket in self.buckets {
            let rows = bucket.rows;
            let len = bucket.len;
            let mut bytes = bucket.into_reader()?;
            let mut remaining = len;
            let mut bucket_hash = Sha256::new();
            let mut slices = Vec::new();
            while remaining != 0 {
                let offset = payload.content_length() as u64;
                let slice_len = remaining.min(segment_limit - offset);
                let mut slice = Vec::new();
                slice
                    .try_reserve_exact(slice_len as usize)
                    .map_err(|error| {
                        exec_datafusion_err!(
                            "Cannot allocate shuffle PUT payload: {error}"
                        )
                    })?;
                slice.resize(slice_len as usize, 0);
                bytes.read_exact(&mut slice)?;
                remaining -= slice_len;
                attempt_hash.update(&slice);
                bucket_hash.update(&slice);
                if segmented {
                    segment_hash.update(&slice);
                    slices.push(ShufflePartitionSlice {
                        segment_idx: segments.len(),
                        offset,
                        len: slice_len,
                        rows: if remaining == 0 { rows } else { 0 },
                        sha256: checksum(&slice),
                    });
                }
                payload.push(slice.into());
                if segmented && offset + slice_len == segment_limit {
                    segments.push(
                        sink.write_segment(
                            split_id,
                            attempt_id,
                            segments.len(),
                            std::mem::take(&mut payload),
                            hex::encode(segment_hash.finalize_reset()),
                        )
                        .await?,
                    );
                }
            }
            partitions.push(ShufflePartitionRange {
                offset: logical_offset,
                len,
                rows,
                sha256: hex::encode(bucket_hash.finalize()),
                slices,
            });
            logical_offset += len;
        }

        let sha256 = hex::encode(attempt_hash.finalize());
        let object_path = if segmented {
            if payload.content_length() != 0 {
                segments.push(
                    sink.write_segment(
                        split_id,
                        attempt_id,
                        segments.len(),
                        payload,
                        hex::encode(segment_hash.finalize()),
                    )
                    .await?,
                );
            }
            String::new()
        } else {
            let relative = attempt_path(split_id, attempt_id);
            let path = stage_path(&sink.stage_root, &relative);
            write_immutable(sink.store.as_ref(), &path, payload.freeze(), &sha256)
                .await?;
            relative
        };
        Ok(ShuffleSplitCheckpoint {
            split_id,
            attempt_id,
            object_path,
            total_len,
            partitions,
            sha256,
            segments,
        })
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
    fn into_reader(self) -> Result<Box<dyn Read + Send>> {
        if let Some(path) = &self.spill {
            let file = File::open(path)?;
            if file.metadata()?.len() != self.len {
                return exec_err!("Shuffle spill size changed before upload");
            }
            return Ok(Box::new(file));
        }
        Ok(Box::new(Cursor::new(self.data)))
    }
}

struct Budget {
    remaining: usize,
    len: u64,
    max_len: u64,
    limit: &'static str,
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
                "Shuffle attempt exceeds the {} of {} bytes",
                self.budget.limit, self.budget.max_len,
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
