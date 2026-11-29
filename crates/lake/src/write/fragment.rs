// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, GenericBinaryArray, OffsetSizeTrait, RecordBatch,
};
use datafusion_common::{Result, exec_err, plan_datafusion_err, plan_err};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance::blob::BlobArrayBuilder;
use lance::table::format::{DataFile, Fragment};
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::utils::blob::blob_path;
use lance_file::reader::FileReader;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::{data_file_columns, v1};
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::stream::RecordBatchStreamAdapter;
use lance_table_runtime::TableBuilder;
use lance_table_runtime::blob::locate::data_file_key_from_path;
use lance_table_runtime::paths::DATA_DIR;
use lance_table_runtime::write::{
    FragmentWriteOptions, WriteMode, WriteParams, write_fragments,
};
use object_store::{ObjectStoreExt, path::Path};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

use crate::lance_table::lance_scan_error;
use crate::media::external;

use super::plan::{LanceWriteMode, LanceWritePlan, PlanPayload};

const METADATA_CONCURRENCY: usize = 16;

/// One completed worker attempt and its immutable Lance artifacts.
///
/// # Public Only for Internal Use
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LanceFragmentReceipt {
    /// Fingerprint of the write plan.
    pub plan_fingerprint: String,
    /// Partition covered by the receipt.
    pub partition_id: u32,
    /// Attempt identifier supplied by the caller.
    pub attempt_id: String,
    /// Number of physical rows written.
    pub row_count: u32,
    /// Fragment to publish, absent for an empty partition.
    pub fragment: Option<Fragment>,
    /// Final data-file URI, absent for an empty partition.
    pub artifact_uri: Option<String>,
    /// Size of the data file in bytes, separate from the Blob sidecars.
    pub data_file_size_bytes: u64,
    artifact_id: Option<Uuid>,
    blob_sizes: BTreeMap<u32, u64>,
}

pub(super) async fn write_partition(
    plan: &LanceWritePlan,
    partition_id: u32,
    attempt_id: &str,
    batches: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
    uri: &Url,
    builder: TableBuilder,
) -> Result<LanceFragmentReceipt> {
    let row_count = partition_rows(plan, partition_id)?;
    validate_attempt(attempt_id)?;
    let baseline = plan.open_baseline(&builder).await?;
    let schema = plan.lance_schema(baseline.as_ref())?;
    let version = plan.file_version()?;
    let (store, base, _) = builder
        .build_object_store()
        .await
        .map_err(lance_scan_error)?;
    let mut receipt = LanceFragmentReceipt {
        plan_fingerprint: plan.plan_fingerprint.clone(),
        partition_id,
        attempt_id: attempt_id.to_owned(),
        row_count,
        fragment: None,
        artifact_id: None,
        artifact_uri: None,
        data_file_size_bytes: 0,
        blob_sizes: BTreeMap::new(),
    };
    let payload = Arc::new(plan.payload.clone());
    let target_schema = Arc::new(payload.target_schema.clone());
    let checked = stream::try_unfold(
        (Box::pin(batches), 0, payload, Arc::clone(&target_schema)),
        move |(mut input, rows, payload, target_schema)| async move {
            let Some(batch) = input.try_next().await? else {
                if rows != row_count {
                    return exec_err!(
                        "Lance write partition {partition_id} expected {row_count} rows, received {rows}"
                    );
                }
                return Ok(None);
            };
            if batch.num_rows() > (row_count - rows) as usize {
                return exec_err!(
                    "Lance write partition {partition_id} exceeds its planned {row_count} rows"
                );
            }
            let total = rows + batch.num_rows() as u32;
            let batch = encode_batch(&payload, &target_schema, &batch)?;
            Ok(Some((batch, (input, total, payload, target_schema))))
        },
    );
    if row_count == 0 {
        checked.try_for_each(|_| async { Ok(()) }).await?;
        return Ok(receipt);
    }

    let artifact_id = Uuid::new_v4();
    let stem = artifact_stem(plan, partition_id, attempt_id, artifact_id)?;
    let staging = base
        .clone()
        .join("_write_staging")
        .join(artifact_id.simple().to_string());
    let params = WriteParams {
        mode: match plan.payload.mode {
            LanceWriteMode::Append => WriteMode::Append,
            LanceWriteMode::Create => WriteMode::Create,
            LanceWriteMode::Overwrite => WriteMode::Overwrite,
        },
        max_rows_per_file: row_count as usize,
        max_rows_per_group: (row_count as usize).min(1024),
        max_bytes_per_file: usize::MAX,
        ..Default::default()
    };
    let input = Box::pin(RecordBatchStreamAdapter::new(
        target_schema,
        checked.map_err(|error| lance::Error::io_source(Box::new(error))),
    ));
    let result = async {
        let (mut fragments, _) = Box::pin(write_fragments(
            version,
            baseline.as_ref(),
            Arc::clone(&store),
            &staging,
            schema,
            input,
            params,
            FragmentWriteOptions::default(),
        ))
        .await
        .map_err(lance_scan_error)?;
        let [fragment] = fragments.as_mut_slice() else {
            return exec_err!("Lance write partition {partition_id} did not produce exactly one fragment");
        };
        let [file] = fragment.files.as_mut_slice() else {
            return exec_err!("Lance write partition {partition_id} did not produce exactly one data file");
        };
        if fragment.physical_rows != Some(row_count as usize) {
            return exec_err!("Lance writer returned an unexpected physical row count");
        }
        let final_name = format!("{stem}.lance");
        let artifact_uri = artifact_url(uri.clone(), &final_name)?;
        let file_size = file.file_size_bytes.get().ok_or_else(|| {
            plan_datafusion_err!("Missing Lance writer data-file size")
        })?;
        let blob_sizes = publish(
            &store,
            &staging.clone().join(DATA_DIR),
            &base.join(DATA_DIR),
            &file.path,
            &stem,
            !plan.payload.blob_columns.is_empty(),
        )
        .await?;
        file.path = final_name;
        receipt.fragment = fragments.pop();
        receipt.artifact_id = Some(artifact_id);
        receipt.artifact_uri = Some(artifact_uri.into());
        receipt.data_file_size_bytes = file_size.get();
        receipt.blob_sizes = blob_sizes;
        Ok(receipt)
    }
    .await;
    let cleanup = store.remove_dir_all(staging).await;
    match cleanup {
        Ok(()) | Err(lance::Error::NotFound { .. }) => result,
        Err(error) => {
            let cleanup =
                format!("Could not clean private Lance write staging objects: {error}");
            match result {
                Ok(_) => exec_err!("{cleanup}"),
                Err(error) => Err(error.context(cleanup)),
            }
        }
    }
}

fn encode_batch(
    payload: &PlanPayload,
    target: &Arc<arrow::datatypes::Schema>,
    batch: &RecordBatch,
) -> Result<RecordBatch> {
    if batch.schema_ref().as_ref() != &payload.input_schema {
        return exec_err!(
            "Lance write batch schema differs from the planned input schema"
        );
    }
    let columns = target
        .fields()
        .iter()
        .map(|field| {
            let index = payload.input_schema.index_of(field.name())?;
            let column = batch.column(index);
            if !payload.blob_columns.contains(field.name()) {
                return Ok(Arc::clone(column));
            }
            if let Some(binary) = column.as_binary_opt::<i32>() {
                encode_blob(binary)
            } else if let Some(binary) = column.as_binary_opt::<i64>() {
                encode_blob(binary)
            } else {
                exec_err!(
                    "Expected binary bytes for Lance Blob v2 column {:?}",
                    field.name()
                )
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(Arc::clone(target), columns)?)
}

fn encode_blob<O: OffsetSizeTrait>(values: &GenericBinaryArray<O>) -> Result<ArrayRef> {
    let mut builder = BlobArrayBuilder::new(values.len());
    for value in values {
        match value {
            Some(bytes) => builder.push_bytes(bytes),
            None => builder.push_null(),
        }
        .map_err(lance_scan_error)?;
    }
    builder.finish().map_err(lance_scan_error)
}

async fn publish(
    store: &ObjectStore,
    from: &Path,
    to: &Path,
    staged_file: &str,
    stem: &str,
    has_blobs: bool,
) -> Result<BTreeMap<u32, u64>> {
    let staged_stem = data_file_key_from_path(staged_file);
    let blobs = if has_blobs {
        sidecar_sizes(store, from, staged_stem).await?
    } else {
        BTreeMap::new()
    };
    let mut copied = Vec::new();
    let result = async {
        // A data file can refer to every sidecar from its first descriptor read.
        for id in blobs.keys() {
            let destination = blob_path(to, stem, *id);
            store
                .inner
                .copy_if_not_exists(&blob_path(from, staged_stem, *id), &destination)
                .await?;
            copied.push(destination);
        }
        store
            .inner
            .copy_if_not_exists(
                &from.clone().join(staged_file),
                &to.clone().join(format!("{stem}.lance")),
            )
            .await
    }
    .await;
    if let Err(error) = result {
        // The invocation owns only objects whose conditional copy succeeded.
        for path in copied {
            let _ = store.delete(&path).await;
        }
        return Err(external(error).context(
            "Lance write artifact publication requires CopyMode::Create. Configure Amazon S3 stores with S3CopyIfNotExists::Multipart",
        ));
    }
    Ok(blobs)
}

async fn sidecar_sizes(
    store: &ObjectStore,
    data: &Path,
    stem: &str,
) -> Result<BTreeMap<u32, u64>> {
    let mut sizes = BTreeMap::new();
    let mut objects = store.inner.list(Some(&data.clone().join(stem)));
    while let Some(meta) = objects.try_next().await.map_err(external)? {
        let id = meta
            .location
            .filename()
            .and_then(|name| name.strip_suffix(".blob"))
            .filter(|name| name.len() == 32)
            .and_then(|name| u32::from_str_radix(name, 2).ok())
            .map(u32::reverse_bits)
            .filter(|id| *id != 0 && blob_path(data, stem, *id) == meta.location)
            .ok_or_else(|| {
                plan_datafusion_err!(
                    "Invalid Lance Blob v2 object path {}",
                    meta.location
                )
            })?;
        if meta.size == 0 || sizes.insert(id, meta.size).is_some() {
            return plan_err!("Invalid Lance Blob v2 sidecar size or duplicate object");
        }
    }
    Ok(sizes)
}

pub(super) fn validate_receipts<'a>(
    plan: &LanceWritePlan,
    receipts: &'a [LanceFragmentReceipt],
    uri: &Url,
) -> Result<Vec<&'a LanceFragmentReceipt>> {
    let mut winners = BTreeMap::new();
    let version = plan.file_version()?;
    for receipt in receipts {
        let partition = receipt.partition_id;
        if receipt.plan_fingerprint != plan.plan_fingerprint {
            return plan_err!("Lance write receipt fingerprint does not match the plan");
        }
        if receipt.row_count != partition_rows(plan, partition)? {
            return plan_err!(
                "Lance write receipt row count differs from the plan for partition {partition}"
            );
        }
        if winners.insert(partition, receipt).is_some() {
            return plan_err!("Duplicate Lance write receipt for partition {partition}");
        }
        receipt.validate_artifact(plan, uri, version)?;
    }
    if winners.len() != plan.payload.partition_rows.len() {
        return plan_err!("Missing Lance write partition receipts");
    }
    Ok(winners.into_values().collect())
}

impl LanceFragmentReceipt {
    fn validate_artifact(
        &self,
        plan: &LanceWritePlan,
        uri: &Url,
        version: ConcreteFileVersion,
    ) -> Result<()> {
        validate_attempt(&self.attempt_id)?;
        if self.row_count == 0 {
            if self.fragment.is_some()
                || self.artifact_id.is_some()
                || self.artifact_uri.is_some()
                || self.data_file_size_bytes != 0
                || !self.blob_sizes.is_empty()
            {
                return plan_err!("Empty Lance write partition has artifact metadata");
            }
            return Ok(());
        }
        let invalid = || {
            plan_datafusion_err!(
                "Invalid Lance write artifact for partition {}",
                self.partition_id
            )
        };
        let fragment = self.fragment.as_ref().ok_or_else(invalid)?;
        let [file] = fragment.files.as_slice() else {
            return Err(invalid());
        };
        let stem = artifact_stem(
            plan,
            self.partition_id,
            &self.attempt_id,
            self.artifact_id.ok_or_else(invalid)?,
        )?;
        let file_name = format!("{stem}.lance");
        let mut expected = Fragment::new(0);
        expected.physical_rows = Some(self.row_count as usize);
        expected.files.push(file.clone());
        if *fragment != expected
            || file.path != file_name
            || self.artifact_uri.as_deref()
                != Some(artifact_url(uri.clone(), &file_name)?.as_str())
            || file.base_id.is_some()
            || file.file_version().map_err(lance_scan_error)? != version
            || file.file_size_bytes.get().map(u64::from)
                != Some(self.data_file_size_bytes)
            || file.file_metadata_size_bytes.is_some()
            || (plan.payload.blob_columns.is_empty() && !self.blob_sizes.is_empty())
        {
            return Err(invalid());
        }
        Ok(())
    }
}

pub(super) async fn verify_files(
    store: &Arc<ObjectStore>,
    data_dir: &Path,
    plan: &LanceWritePlan,
    schema: &LanceSchema,
    receipts: &[&LanceFragmentReceipt],
) -> Result<()> {
    let version = plan.file_version()?;
    let columns = if version == ConcreteFileVersion::V1 {
        let mut ids = schema.field_ids();
        ids.sort_unstable();
        (ids, vec![])
    } else {
        data_file_columns(version, schema)
    };
    let mut footer_schema = schema.clone();
    for field in &mut footer_schema.fields {
        field.unload_blobs_recursive();
    }
    let scheduler =
        ScanScheduler::new(Arc::clone(store), SchedulerConfig::max_bandwidth(store));
    let populated = receipts.iter().filter_map(|receipt| {
        let file = receipt.fragment.as_ref()?.files.first()?;
        Some((*receipt, file))
    });
    stream::iter(populated)
        .map(|(receipt, file)| async {
            let path = data_dir.clone().join(file.path.as_str());
            if file.fields.as_ref() != columns.0
                || file.column_indices.as_ref() != columns.1
            {
                return plan_err!(
                    "Lance write data-file columns differ from the plan for {path}"
                );
            }
            verify_size(store, &path, receipt.data_file_size_bytes).await?;
            let rows = file_rows(store, &scheduler, &path, file, &footer_schema, version)
                .await?;
            if rows != u64::from(receipt.row_count) {
                return plan_err!(
                    "Lance write data file has {rows} rows, expected {}",
                    receipt.row_count
                );
            }
            if !plan.payload.blob_columns.is_empty() {
                let stem = data_file_key_from_path(&file.path);
                let sizes = sidecar_sizes(store, data_dir, stem).await?;
                if sizes != receipt.blob_sizes {
                    return plan_err!(
                        "Lance Blob v2 sidecars differ from the write receipt for {}",
                        file.path
                    );
                }
                for (id, size) in sizes {
                    verify_size(store, &blob_path(data_dir, stem, id), size).await?;
                }
            }
            Ok(())
        })
        .buffer_unordered(METADATA_CONCURRENCY)
        .try_for_each(|()| async { Ok(()) })
        .await
}

async fn file_rows(
    store: &ObjectStore,
    scheduler: &Arc<ScanScheduler>,
    path: &Path,
    file: &DataFile,
    footer_schema: &LanceSchema,
    version: ConcreteFileVersion,
) -> Result<u64> {
    if version == ConcreteFileVersion::V1 {
        let size = file
            .file_size_bytes
            .get()
            .map(u64::from)
            .unwrap_or_default();
        let size = usize::try_from(size).map_err(external)?;
        let actual = lance_file::determine_file_version(store, path, Some(size))
            .await
            .map_err(lance_scan_error)?;
        if actual != version {
            return plan_err!(
                "Lance write data-file version differs from the plan for {path}"
            );
        }
        let reader = store
            .open_with_size(path, size)
            .await
            .map_err(lance_scan_error)?;
        let metadata = v1::reader::FileReader::read_metadata(reader.as_ref(), None)
            .await
            .map_err(lance_scan_error)?;
        return Ok(metadata.len() as u64);
    }
    let file_scheduler = scheduler
        .open_file(path, &file.file_size_bytes)
        .await
        .map_err(lance_scan_error)?;
    let metadata = FileReader::read_all_metadata(&file_scheduler)
        .await
        .map_err(lance_scan_error)?;
    if metadata.version() != version || metadata.file_schema.as_ref() != footer_schema {
        return plan_err!(
            "Lance write data-file schema or version differs from the plan for {path}"
        );
    }
    Ok(metadata.num_rows)
}

async fn verify_size(store: &ObjectStore, path: &Path, size: u64) -> Result<()> {
    let meta = store.inner.head(path).await.map_err(external)?;
    if meta.size != size {
        return plan_err!("Lance write file {path} size differs from the receipt");
    }
    Ok(())
}

fn partition_rows(plan: &LanceWritePlan, partition_id: u32) -> Result<u32> {
    plan.payload
        .partition_rows
        .get(&partition_id)
        .copied()
        .ok_or_else(|| {
            plan_datafusion_err!("Unknown Lance write partition {partition_id}")
        })
}

fn validate_attempt(attempt_id: &str) -> Result<()> {
    if attempt_id.trim().is_empty() {
        return plan_err!("Lance write attempt ID must be nonempty");
    }
    Ok(())
}

fn artifact_stem(
    plan: &LanceWritePlan,
    partition: u32,
    attempt_id: &str,
    artifact_id: Uuid,
) -> Result<String> {
    validate_attempt(attempt_id)?;
    let attempt = hex::encode(Sha256::digest(attempt_id));
    Ok(format!(
        "df-write-{}-{partition}-{attempt}-{}",
        plan.plan_fingerprint,
        artifact_id.simple()
    ))
}

fn artifact_url(mut uri: Url, name: &str) -> Result<Url> {
    uri.path_segments_mut()
        .map_err(|()| plan_datafusion_err!("Invalid Lance write artifact base"))?
        .pop_if_empty()
        .extend([DATA_DIR, name]);
    Ok(uri)
}
