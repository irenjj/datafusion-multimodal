// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::{io, mem};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::metadata::KeyValue;
use datafusion::parquet::file::properties::WriterProperties;
use object_store::path::Path;
use object_store::{MultipartUpload, ObjectStore, ObjectStoreExt, PutPayloadMut};
use sha2::{Digest, Sha256};

use crate::sink::{DLQ_HASH_METADATA, put_create, verify_sha256, write_immutable};

// Equal-size non-final parts satisfy the restrictions of S3 and compatible stores.
const PART_BYTES: usize = 8 * 1024 * 1024;
const ROW_GROUP_BYTES: usize = 8 * 1024 * 1024;
const ENCODE_CHUNK_ROWS: usize = 1024;
pub(in crate::sink) const INCOMPLETE_PARQUET: &str =
    "df-dist incomplete multipart Parquet\n";

#[derive(Default)]
struct EncodedBytes(PutPayloadMut);

impl io::Write for EncodedBytes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) struct ParquetUpload<'a> {
    writer: ArrowWriter<EncodedBytes>,
    store: &'a dyn ObjectStore,
    path: Path,
    pending: PutPayloadMut,
    multipart: Option<Box<dyn MultipartUpload>>,
    digest: Sha256,
    len: u64,
}

impl<'a> ParquetUpload<'a> {
    pub(super) fn try_new(
        store: &'a dyn ObjectStore,
        path: Path,
        schema: &SchemaRef,
    ) -> Result<Self> {
        let properties = WriterProperties::builder()
            .set_max_row_group_bytes(Some(ROW_GROUP_BYTES))
            .build();
        Ok(Self {
            writer: ArrowWriter::try_new(
                EncodedBytes::default(),
                Arc::clone(schema),
                Some(properties),
            )?,
            store,
            path,
            pending: PutPayloadMut::new(),
            multipart: None,
            digest: Sha256::new(),
            len: 0,
        })
    }

    pub(super) async fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut offset = 0;
        while offset < batch.num_rows() {
            let mut rows = (batch.num_rows() - offset).min(ENCODE_CHUNK_ROWS);
            let chunk = loop {
                let chunk = batch.slice(offset, rows);
                if rows == 1 || encoding_size(&chunk)? <= ROW_GROUP_BYTES {
                    break chunk;
                }
                rows = rows.div_ceil(2);
            };
            self.writer.write(&chunk)?;
            // Dictionary and page buffers can be larger than the encoded estimate.
            if self.writer.memory_size() >= ROW_GROUP_BYTES {
                self.writer.flush()?;
            }
            self.drain().await?;
            offset += rows;
        }
        Ok(())
    }

    pub(super) async fn seal(&mut self, dlq_sha256: Option<&str>) -> Result<()> {
        if let Some(sha256) = dlq_sha256 {
            self.writer.append_key_value_metadata(KeyValue::new(
                DLQ_HASH_METADATA.into(),
                sha256.to_owned(),
            ));
        }
        self.writer.finish()?;
        self.drain().await?;
        if let Some(upload) = &mut self.multipart
            && !self.pending.is_empty()
        {
            upload
                .put_part(mem::take(&mut self.pending).freeze())
                .await?;
        }
        Ok(())
    }

    async fn drain(&mut self) -> Result<()> {
        let encoded = mem::take(&mut self.writer.inner_mut().0).freeze();
        for mut chunk in encoded {
            self.digest.update(&chunk);
            self.len += chunk.len() as u64;
            while !chunk.is_empty() {
                let take = chunk.len().min(PART_BYTES - self.pending.content_length());
                self.pending.push(chunk.split_to(take));
                if self.pending.content_length() == PART_BYTES {
                    let upload = match &mut self.multipart {
                        Some(upload) => upload,
                        None => self
                            .multipart
                            .insert(self.store.put_multipart(&self.path).await?),
                    };
                    // Await one part before asking the execution stream for more rows.
                    upload
                        .put_part(mem::take(&mut self.pending).freeze())
                        .await?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn checksum(&self) -> String {
        hex::encode(self.digest.clone().finalize())
    }

    pub(super) fn len(&self) -> u64 {
        self.len
    }

    pub(super) async fn publish(&mut self, sha256: &str) -> Result<()> {
        let Some(upload) = &mut self.multipart else {
            return write_immutable(
                self.store,
                &self.path,
                mem::take(&mut self.pending).freeze(),
                sha256,
            )
            .await;
        };
        // Reserve the canonical key with the same atomic create used by legacy
        // single-PUT writers. Only the writer that receives the successful
        // reservation can complete an upload over it. Even another writer with
        // identical bytes needs to verify a completed object.
        if !put_create(self.store, &self.path, INCOMPLETE_PARQUET).await? {
            return verify_sha256(self.store, &self.path, sha256).await;
        }
        upload.complete().await?;
        self.multipart = None;
        Ok(())
    }

    pub(super) async fn abort(&mut self) {
        if let Some(upload) = &mut self.multipart {
            let _ = upload.abort().await;
            self.multipart = None;
        }
    }
}

fn encoding_size(batch: &RecordBatch) -> Result<usize> {
    use datafusion::arrow::array::AsArray;
    use datafusion::arrow::datatypes::DataType;

    batch.columns().iter().try_fold(0_usize, |sum, array| {
        let bytes = match array.data_type() {
            DataType::Utf8View => view_size(array.as_string_view().views()),
            DataType::BinaryView => view_size(array.as_binary_view().views()),
            _ => array.to_data().get_slice_memory_size()?,
        };
        Ok(sum.saturating_add(bytes))
    })
}

fn view_size(views: &[u128]) -> usize {
    views
        .iter()
        .map(|view| (*view as u32 as usize).max(16))
        .sum()
}

impl Drop for ParquetUpload<'_> {
    fn drop(&mut self) {
        if let Some(mut upload) = self.multipart.take()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            drop(runtime.spawn(async move {
                let _ = upload.abort().await;
            }));
        }
    }
}
