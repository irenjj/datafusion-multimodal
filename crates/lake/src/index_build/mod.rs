// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Index construction and conditional publication for pinned Lance snapshots.
//!
//! # Public Only for Internal Use:
//! This is not a public API and is for internal use only; see [API policy] for details.
//! [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis

mod vector;

use std::sync::Arc;

use arrow::array::{Array, RecordBatch};
use arrow::compute::{filter_record_batch, is_not_null};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_common::{Result, not_impl_err, plan_datafusion_err, plan_err};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt, stream};
use lance::dataset::transaction::{Operation, Transaction};
use lance::table::format::{IndexFile, IndexMetadata, ManifestBuildConfig};
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::{ROW_ADDR, ROW_ID, ROW_ID_FIELD};
use lance_file::version::ConcreteFileVersion;
use lance_index::progress::noop_progress;
use lance_index::scalar::index_files_to_table;
use lance_index::scalar::inverted::InvertedIndexPlugin;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{BasicTrainer, VALUE_COLUMN_NAME};
use lance_io::object_store::ObjectStore;
use lance_io::stream::BatchStream;
use lance_table_runtime::commit::{
    CommitHooks, CommitTransactionOptions, commit_transaction,
};
use lance_table_runtime::{FragReadConfig, Table};
use object_store::path::Path;
use prost_types::Any;
use uuid::Uuid;

use crate::backfill::BackfillRuntime;
use crate::lance_table::{lance_scan_error, manifest_identity};
use crate::media::external;
use crate::stores::dataset_url;

/// Distance metric for [`LanceVectorIndexOptions`].
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub use lance_linalg::distance::DistanceType;

const FORMAT: ConcreteFileVersion = ConcreteFileVersion::V2_2;
const RESERVATION: &str = ".lake-index-build";
const BATCH_SIZE: u32 = 1024;
const READ_AHEAD: usize = 4;

/// Training and publication settings for a Lance IVF-Flat index.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct LanceVectorIndexOptions<'a> {
    /// Number of IVF partitions. Must be between one and the number of valid vectors.
    pub num_partitions: u32,
    /// Distance metric. Supports L2, cosine and dot product.
    pub distance: DistanceType,
    /// Optional index name. Defaults to `<column>_ivf_flat`.
    pub name: Option<&'a str>,
}

/// Build an IVF-Flat index on a top-level fixed-size list of Float32 values in
/// the latest Lance V2 snapshot. Excludes deleted rows, null lists and lists
/// with null elements. Returns the version published by a single conditional
/// commit. Each build reserves a new UUID directory. If the commit is rejected,
/// its index files remain as unreferenced orphans invisible to readers.
///
/// # Errors
/// Returns an error for an invalid column or index configuration, non-finite
/// vectors, zero-norm cosine vectors, storage failures or a stale baseline.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn build_lance_vector_index<'a>(
    dataset_uri: &str,
    column: &str,
    options: LanceVectorIndexOptions<'_>,
    runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<u64> {
    if options.num_partitions == 0 {
        return plan_err!("Lance IVF partition count must be greater than zero");
    }
    if !matches!(
        options.distance,
        DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
    ) {
        return plan_err!("Unsupported Lance IVF distance {}", options.distance);
    }
    let name = options
        .name
        .map_or_else(|| format!("{column}_ivf_flat"), str::to_owned);
    let build = IndexBuild::open(dataset_uri, column, name, runtime.into()).await?;
    let DataType::FixedSizeList(item, dimension) = build.data_type() else {
        return plan_err!(
            "Lance vector column {column:?} must be FixedSizeList<Float32>"
        );
    };
    if item.data_type() != &DataType::Float32 || dimension <= 0 {
        return plan_err!(
            "Lance vector column {column:?} must be FixedSizeList<Float32> with a positive dimension"
        );
    }
    vector::build(build, dimension, options.num_partitions, options.distance).await
}

/// Build a BM25 inverted index on a top-level Utf8 or LargeUtf8 column in the
/// latest Lance V2 snapshot. Excludes deleted rows and null text. Returns the
/// version published by a single conditional commit. Each build reserves a
/// new UUID directory. If the commit is rejected, its index files remain as
/// unreferenced orphans invisible to readers.
///
/// # Errors
/// Returns an error for an invalid column or index name, no non-null documents,
/// storage failures or a stale baseline.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn build_lance_fts_index<'a>(
    dataset_uri: &str,
    column: &str,
    index_name: Option<&str>,
    runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<u64> {
    let name = index_name.map_or_else(|| format!("{column}_fts"), str::to_owned);
    let build = IndexBuild::open(dataset_uri, column, name, runtime.into()).await?;
    let data_type = build.data_type();
    if !matches!(data_type, DataType::Utf8 | DataType::LargeUtf8) {
        return plan_err!(
            "Lance full-text column {column:?} must be Utf8 or LargeUtf8, found {data_type}"
        );
    }

    let schema = build.scan_schema();
    let mut rows = build.scan();
    let first = rows
        .try_next()
        .await
        .map_err(lance_scan_error)?
        .ok_or_else(|| {
            plan_datafusion_err!(
                "Lance full-text column {column:?} has no non-null live documents"
            )
        })?;
    let plugin = InvertedIndexPlugin;
    let request = plugin
        .new_training_request("{}", schema.field(0))
        .map_err(lance_scan_error)?;
    let (store, root) = build.reserve().await?;
    let index_store = LanceIndexStore::with_format_version(
        store,
        root,
        Arc::new(LanceCache::with_capacity(1024 * 1024)),
        FORMAT,
    );
    let rows = stream::iter([Ok(first)])
        .chain(rows)
        .map_err(lance_scan_error);
    let trained = plugin
        .train_index(
            Box::pin(RecordBatchStreamAdapter::new(schema, rows)),
            &index_store,
            request,
            None,
            noop_progress(),
        )
        .await
        .map_err(lance_scan_error)?;
    build
        .publish(
            trained.index_details,
            trained.index_version,
            index_files_to_table(trained.files),
        )
        .await
}

struct IndexBuild {
    table: Table,
    projection: Arc<LanceSchema>,
    name: String,
    uuid: Uuid,
}

impl IndexBuild {
    async fn open(
        dataset_uri: &str,
        column: &str,
        name: String,
        runtime: BackfillRuntime<'_>,
    ) -> Result<Self> {
        if name.trim().is_empty() || name.starts_with("__lance_") {
            return plan_err!("Invalid Lance index name {name:?}");
        }
        let uri = dataset_url(dataset_uri, "Lance index build")?;
        let table = runtime
            .lance_builder(&uri)
            .load()
            .await
            .map_err(lance_scan_error)?;
        if table.manifest().data_storage_format.lance_file_format()
            == ConcreteFileVersion::V1
        {
            return not_impl_err!("Lance index build requires V2 storage");
        }
        let field = table
            .schema()
            .fields
            .iter()
            .find(|field| field.name == column)
            .ok_or_else(|| {
                plan_datafusion_err!(
                    "Lance top-level index column {column:?} does not exist"
                )
            })?;
        let projection = Arc::new(LanceSchema {
            fields: vec![field.clone()],
            metadata: Default::default(),
        });
        if table.count_fragments() == 0 {
            return plan_err!("Cannot build a Lance index on an empty table");
        }
        if table.iter_fragments().any(|f| u32::try_from(f.id).is_err()) {
            return plan_err!("Lance index build requires fragment IDs that fit in u32");
        }
        if table
            .load_index_metadata()
            .await
            .map_err(lance_scan_error)?
            .iter()
            .any(|index| index.name == name)
        {
            return plan_err!("Lance index {name:?} already exists");
        }
        Ok(Self {
            table,
            projection,
            name,
            uuid: Uuid::new_v4(),
        })
    }

    fn data_type(&self) -> DataType {
        self.projection.fields[0].data_type()
    }

    fn scan_schema(&self) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, self.data_type(), false),
            ROW_ID_FIELD.as_ref().clone(),
        ]))
    }

    fn scan(&self) -> BatchStream {
        let projection = Arc::clone(&self.projection);
        let schema = self.scan_schema();
        // Address-based datasets use physical addresses as index keys. A
        // stable-row-ID dataset must keep its logical keys through compaction.
        let stable = self.table.manifest().uses_stable_row_ids();
        let row_key = if stable { ROW_ID } else { ROW_ADDR };
        stream::iter(self.table.get_fragments())
            .then(move |fragment| {
                let projection = Arc::clone(&projection);
                async move {
                    let config = FragReadConfig::default()
                        .with_row_address(!stable)
                        .with_row_id(stable);
                    let reader = fragment.open(&projection, config).await?;
                    Ok::<_, lance::Error>(
                        reader.read_all(BATCH_SIZE).await?.buffered(READ_AHEAD),
                    )
                }
            })
            .try_flatten()
            .try_filter_map(move |batch| {
                let schema = Arc::clone(&schema);
                async move {
                    let batch =
                        filter_record_batch(&batch, &is_not_null(batch.column(0))?)?;
                    if batch.num_rows() == 0 {
                        return Ok(None);
                    }
                    let keys = batch.column_by_name(row_key).ok_or_else(|| {
                        lance::Error::internal(format!(
                            "Lance fragment scan omitted {row_key}"
                        ))
                    })?;
                    if keys.null_count() != 0 {
                        return Err(lance::Error::internal(format!(
                            "Lance fragment scan returned a null {row_key}"
                        )));
                    }
                    Ok(Some(RecordBatch::try_new(
                        schema,
                        vec![Arc::clone(batch.column(0)), Arc::clone(keys)],
                    )?))
                }
            })
            .boxed()
    }

    async fn ensure_current(&self) -> Result<()> {
        let (latest, _) = self
            .table
            .latest_manifest()
            .await
            .map_err(lance_scan_error)?;
        let base = self.table.manifest();
        if latest.version != base.version
            || manifest_identity(&latest) != manifest_identity(base)
        {
            return plan_err!(
                "Lance index build baseline {} is stale. Latest version is {}",
                base.version,
                latest.version
            );
        }
        Ok(())
    }

    async fn reserve(&self) -> Result<(Arc<ObjectStore>, Path)> {
        let store = self
            .table
            .object_store(None)
            .await
            .map_err(lance_scan_error)?;
        let root = self.table.indices_dir().join(self.uuid.to_string());
        store
            .put_if_absent(&root.clone().join(RESERVATION), Default::default())
            .await
            .map_err(|error| {
                external(error).context("Cannot reserve Lance index UUID directory")
            })?;
        Ok((store, root))
    }

    async fn publish(
        self,
        details: Any,
        index_version: u32,
        mut files: Vec<IndexFile>,
    ) -> Result<u64> {
        self.ensure_current().await?;
        if !files.iter().any(|file| file.path == RESERVATION) {
            files.push(IndexFile {
                path: RESERVATION.to_owned(),
                size_bytes: 0,
                file_metadata_size_bytes: None,
            });
        }
        let version = self.table.version_id();
        let metadata = IndexMetadata {
            uuid: self.uuid,
            name: self.name.clone(),
            fields: vec![self.projection.fields[0].id],
            covering_fields: vec![],
            dataset_version: version,
            fragment_bitmap: Some(self.table.fragment_bitmap().as_ref().clone()),
            index_details: Some(Arc::new(details)),
            index_version: i32::try_from(index_version).map_err(|_| {
                plan_datafusion_err!("Invalid Lance index version {index_version}")
            })?,
            created_at: None,
            base_id: None,
            files: Some(files),
            clustering_id: None,
            metadata: Default::default(),
        };
        let transaction = Transaction::new(
            version,
            Operation::CreateIndex {
                new_indices: vec![metadata],
                removed_indices: vec![],
            },
            None,
        );
        let store = self
            .table
            .object_store(None)
            .await
            .map_err(lance_scan_error)?;
        let build_config = ManifestBuildConfig::default();
        let commit_config = Default::default();
        let options = CommitTransactionOptions::new(
            &build_config,
            &commit_config,
            self.table.manifest_location().naming_scheme,
        )
        .with_expected_latest_version(version);
        match Box::pin(commit_transaction(
            &self.table,
            &store,
            self.table.commit_handler().as_ref(),
            &transaction,
            options,
            CommitHooks::default(),
        ))
        .await
        {
            Ok((manifest, _)) => Ok(manifest.version),
            Err(error) => {
                if matches!(
                    error,
                    lance::Error::CommitConflict { .. }
                        | lance::Error::RetryableCommitConflict { .. }
                ) {
                    self.ensure_current().await?;
                }
                Err(lance_scan_error(error).context(
                    "Cannot publish the Lance index with an atomic manifest create",
                ))
            }
        }
    }
}
