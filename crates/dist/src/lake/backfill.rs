// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use datafusion::arrow::array::{RecordBatchReader, UInt64Array};
use datafusion::arrow::compute::{concat_batches, take_record_batch};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::catalog::TableProvider;
use datafusion::common::{
    DataFusionError, Result, exec_datafusion_err, exec_err, not_impl_err,
    plan_datafusion_err, plan_err,
};
use datafusion::datasource::physical_plan::FileScanConfigBuilder;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::parquet::arrow::arrow_reader::{
    ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder,
};
use datafusion::physical_plan::{ExecutionPlan, stream::RecordBatchStreamAdapter};
use datafusion::prelude::SessionContext;
use datafusion_lake::backfill::{
    BackfillPlan, BackfillReceipt, BackfillRuntime, BackfillTarget, BackfillWorkUnit,
    bridge_backfill_stage, finalize_backfill, prepare_backfill, write_backfill_unit,
};
use datafusion_lake::dist::{LAKE_SCAN_PROTOCOL_NAME, LAKE_SCAN_PROTOCOL_VERSION};
use datafusion_lake::{
    LakeObjectStores, LakeSplitExt, LakeSplitPayload, LanceReadOnlyTable,
};
use datafusion_proto::protobuf::{
    PhysicalPlanNode, Schema as WireSchema, physical_expr_node::ExprType,
    physical_plan_node::PhysicalPlanType,
};
use futures::{TryStreamExt, stream};
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

use super::{LakeScanPayload, lake_config, storage_error::storage_error};
use crate::StagePlan;
use crate::codec::VersionedExtensionNode;
use crate::fingerprint::{encode_schema, split_fingerprint};
use crate::manifest_table::{PublishedStage, check_local_file, load_manifest};
use crate::plan::decode_lake_split;
use crate::sink::{BackfillOrder, DATA_FILE, attempt_path, is_sha256, stage_path};

const JOB_SCHEMA: &str = "df-lance-backfill-job-v1";
const READ_WINNER: &str = "Read Lance backfill winner";

/// Credential-free description of a prepared Lance backfill.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LanceBackfillJob {
    schema: String,
    job_fingerprint: String,
    generation: Uuid,
    plan: BackfillPlan,
    units: Vec<BackfillWorkUnit>,
    winners: Vec<Winner>,
    order: BackfillOrder,
    input_schema: Vec<u8>,
    stage_store: String,
    stage_root: String,
    local_root: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Winner {
    fragment_id: u32,
    split_id: u64,
    winning_attempt_id: u32,
    data_rel_path: String,
    data_bytes: u64,
    data_sha256: String,
    output_rows: u64,
    lake_split: Vec<u8>,
}

impl LanceBackfillJob {
    /// Credential-free URI of the target dataset.
    #[doc(hidden)]
    #[must_use]
    pub fn dataset_uri(&self) -> &str {
        self.plan.dataset_uri()
    }

    /// Object store URL for the published stage.
    #[doc(hidden)]
    #[must_use]
    pub fn stage_store(&self) -> &str {
        &self.stage_store
    }

    /// Physical work inventory for scheduling.
    #[doc(hidden)]
    #[must_use]
    pub fn units(&self) -> &[BackfillWorkUnit] {
        &self.units
    }

    fn validate(&self) -> Result<()> {
        if self.schema != JOB_SCHEMA {
            return plan_err!("Unsupported Lance backfill job schema");
        }
        if self.job_fingerprint != self.fingerprint()? {
            return plan_err!(
                "Lance backfill job fingerprint does not match its payload"
            );
        }
        validate_stage_store(&ObjectStoreUrl::parse(self.stage_store())?)?;
        Path::parse(&self.stage_root)?;
        if self
            .local_root
            .as_ref()
            .is_some_and(|path| !path.is_absolute())
        {
            return plan_err!("The local Lance backfill stage root must be absolute");
        }
        if !self
            .winners
            .iter()
            .map(|winner| winner.fragment_id)
            .eq(self.units().iter().map(|unit| unit.fragment_id))
            || !self
                .units()
                .windows(2)
                .all(|pair| pair[0].fragment_id < pair[1].fragment_id)
        {
            return plan_err!(
                "Lance backfill job requires one ordered winner per fragment"
            );
        }
        for winner in &self.winners {
            if winner.data_rel_path
                != attempt_path(winner.split_id, winner.winning_attempt_id, DATA_FILE)
                || winner.data_bytes == 0
                || !is_sha256(&winner.data_sha256)
            {
                return plan_err!("Invalid winner checkpoint in Lance backfill job");
            }
        }
        Ok(())
    }

    fn attempt_id(&self, fragment: u32, attempt: u32) -> String {
        let digest = Sha256::new()
            .chain_update(self.job_fingerprint.as_bytes())
            .chain_update(fragment.to_be_bytes())
            .chain_update(attempt.to_be_bytes())
            .finalize();
        format!("{attempt:08x}-{}", hex::encode(digest))
    }

    fn bridge<'a, File, Read>(
        &'a self,
        mut select_file: impl FnMut(&'a Winner) -> File,
        open: impl FnMut(File) -> Read,
    ) -> Result<Vec<(BackfillWorkUnit, SendableRecordBatchStream)>>
    where
        Read: Future<Output = Result<SendableRecordBatchStream>> + Send + 'static,
    {
        let work = bridge_backfill_stage(
            &self.plan,
            self.winners
                .iter()
                .map(|winner| (winner.split_id, winner.lake_split.as_slice())),
            self.winners
                .iter()
                .map(|winner| (winner.split_id, select_file(winner))),
            open,
        )?;
        if !work.iter().map(|(unit, _)| unit).eq(self.units()) {
            return plan_err!(
                "Lance backfill job work units do not match the planned fragments"
            );
        }
        Ok(work)
    }

    fn fingerprint(&self) -> Result<String> {
        // The Lake plan already fingerprints its payload. Use its stable identifier
        // here, avoiding re-encoding Arrow IPC metadata while hashing the job.
        let mut value = serde_json::to_value((
            &self.schema,
            self.generation,
            &self.plan.plan_fingerprint,
            &self.units,
            &self.winners,
            &self.order,
            &self.input_schema,
            &self.stage_store,
            &self.stage_root,
            &self.local_root,
        ))
        .map_err(|_| {
            plan_datafusion_err!("Cannot encode Lance backfill job inventory")
        })?;
        value.sort_all_objects();
        let bytes = serde_json::to_vec(&value).map_err(|_| {
            plan_datafusion_err!("Cannot encode Lance backfill job inventory")
        })?;
        Ok(hex::encode(Sha256::digest(bytes)))
    }
}

pub(crate) fn backfill_order(
    stage: &StagePlan,
    row_key: Option<&str>,
) -> Option<BackfillOrder> {
    let plan = PhysicalPlanNode::decode(stage.plan_bytes.as_slice()).ok()?;
    let mut key = row_key.and_then(|name| {
        let mut fields = stage
            .output_schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, field)| field.name() == name);
        let (index, _) = fields.next()?;
        fields.next().is_none().then_some(index)
    });
    let mut preserves_order = true;
    let mut node = &plan;
    loop {
        node = match node.physical_plan_type.as_ref()? {
            PhysicalPlanType::Projection(projection) => {
                key = key.and_then(|index| {
                    match projection.expr.get(index)?.expr_type.as_ref()? {
                        ExprType::Column(column) => Some(column.index as usize),
                        _ => None,
                    }
                });
                projection.input.as_deref()?
            }
            PhysicalPlanType::Filter(filter) => {
                if !filter.projection.is_empty() {
                    key = key.and_then(|index| {
                        filter.projection.get(index).map(|&i| i as usize)
                    });
                }
                filter.input.as_deref()?
            }
            PhysicalPlanType::CoalesceBatches(coalesce) => coalesce.input.as_deref()?,
            PhysicalPlanType::Extension(extension) if extension.plan_name.is_none() => {
                let named =
                    VersionedExtensionNode::decode(extension.node.as_slice()).ok()?;
                match (named.extension_name.as_str(), extension.inputs.as_slice()) {
                    (LAKE_SCAN_PROTOCOL_NAME, [])
                        if named.schema_version == LAKE_SCAN_PROTOCOL_VERSION =>
                    {
                        let payload =
                            LakeScanPayload::decode(named.payload.as_slice()).ok()?;
                        if let Some(output) = row_key {
                            let schema =
                                WireSchema::decode(payload.output_schema.as_deref()?)
                                    .ok()?;
                            return Some(
                                match key.and_then(|index| schema.columns.get(index)) {
                                    Some(field) => BackfillOrder::Key {
                                        source: field.name.clone(),
                                        output: output.into(),
                                    },
                                    None => BackfillOrder::RequiresKey,
                                },
                            );
                        }
                        return Some(
                            if preserves_order && unfiltered_lance(&payload.scan) {
                                BackfillOrder::Position
                            } else {
                                BackfillOrder::RequiresKey
                            },
                        );
                    }
                    ("df.llm.exec", [child]) if matches!(named.schema_version, 1 | 2) => {
                        preserves_order = false;
                        child
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
    }
}

fn unfiltered_lance(scan: &[u8]) -> bool {
    // The Lake v1 route exposes a scan payload, but no accessor for its pushed filter.
    let header = b"DFLKS1\0\x01\0\0\0";
    scan.strip_prefix(header)
        .and_then(|json| serde_json::from_slice::<serde_json::Value>(json).ok())
        .is_some_and(|scan| {
            scan["engine"] == "lance" && scan.get("filter").is_some_and(|f| f.is_null())
        })
}

/// Add the winning result columns of a complete Lance stage to its source dataset.
///
/// The source snapshot must still be current. Each fragment must supply every
/// visible row and the published stage must contain no DLQ rows. For plans
/// that may reorder rows, pass an unchanged, non-null unique source column
/// through the stage as its row key. The row key is consumed for alignment.
/// Deletion vectors retain their physical offsets in the new column files.
/// Returns the published Lance dataset version.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn backfill_lance(
    ctx: &SessionContext,
    stage_store: ObjectStoreUrl,
    output_root: &Path,
    dataset: &str,
    stores: &LakeObjectStores,
) -> Result<u64> {
    let (job, first_reader) =
        prepare_job(ctx, stage_store, output_root, dataset, stores).await?;
    let work = backfill_work(ctx, &job, stores, None, Some(first_reader)).await?;
    let mut receipts = Vec::with_capacity(work.len());
    for (unit, batches) in work {
        receipts.push(write_unit(&job, &unit, 0, batches, stores).await?);
    }
    finalize_lance_backfill(&job, &receipts, stores).await
}

/// Validate a finalized stage and prepare its snapshot-bound backfill job.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn prepare_lance_backfill(
    ctx: &SessionContext,
    stage_store: ObjectStoreUrl,
    output_root: &Path,
    dataset: &str,
    stores: &LakeObjectStores,
) -> Result<LanceBackfillJob> {
    let (job, _) = prepare_job(ctx, stage_store, output_root, dataset, stores).await?;
    Ok(job)
}

async fn prepare_job(
    ctx: &SessionContext,
    stage_store: ObjectStoreUrl,
    output_root: &Path,
    dataset: &str,
    stores: &LakeObjectStores,
) -> Result<(LanceBackfillJob, ParquetRecordBatchReader)> {
    validate_stage_store(&stage_store)?;
    let store = ctx.runtime_env().object_store(&stage_store)?;
    let dataset = dataset_url(dataset, "Lance backfill")?;
    let stage = load_manifest(store.as_ref(), output_root)
        .await
        .map_err(|error| {
            storage_error(
                stage_store.as_ref(),
                "Read Lance backfill stage manifest",
                error,
            )
        })?;
    let (version, order, winners) = lance_winners(&stage, &dataset)?;
    let first = winners.first().expect("validated nonempty manifest");
    let first_reader = winner_reader(
        store.as_ref(),
        &stage.stage_root,
        stage.local_root.as_deref(),
        first,
    )
    .await
    .map_err(|error| storage_error(stage_store.as_ref(), READ_WINNER, error))?;
    let input_schema = first_reader.schema();
    let (_, columns) = projection(&order, &input_schema)?;
    let new_schema = input_schema.project(&columns)?;
    let (plan, units) = prepare_backfill(
        BackfillTarget::Lance(dataset.as_str()),
        &new_schema,
        BackfillRuntime::from(stores),
    )
    .await
    .map_err(|error| storage_error(&dataset, "Prepare Lance backfill", error))?;
    if plan.dataset_version() != version {
        return plan_err!("Lance backfill source snapshot is stale");
    }
    let mut job = LanceBackfillJob {
        schema: JOB_SCHEMA.into(),
        job_fingerprint: String::new(),
        generation: Uuid::new_v4(),
        plan,
        units,
        winners,
        order,
        input_schema: encode_schema(WireSchema::try_from(input_schema.as_ref())?),
        stage_store: stage_store.to_string(),
        stage_root: stage.stage_root.to_string(),
        local_root: stage.local_root,
    };
    job.job_fingerprint = job.fingerprint()?;
    job.bridge(
        |_| (),
        |_| async { unreachable!("prepare never polls a winner") },
    )?;
    Ok((job, first_reader))
}

fn projection(
    order: &BackfillOrder,
    schema: &Schema,
) -> Result<(Option<usize>, Vec<usize>)> {
    let key = match order {
        BackfillOrder::Position => None,
        BackfillOrder::Key { output, .. } => Some(schema.index_of(output)?),
        BackfillOrder::RequiresKey => {
            return plan_err!("Invalid Lance backfill alignment mode");
        }
    };
    let columns = (0..schema.fields().len())
        .filter(|&index| Some(index) != key)
        .collect();
    Ok((key, columns))
}

/// Write the immutable column file for one fragment and scheduler attempt.
///
/// This operation cannot advance the dataset version. Use a fresh attempt
/// number when retrying a fragment of a prepared job.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn write_lance_backfill_unit(
    ctx: &SessionContext,
    job: &LanceBackfillJob,
    fragment: u32,
    attempt: u32,
    stores: &LakeObjectStores,
) -> Result<BackfillReceipt> {
    job.validate()?;
    if job
        .units()
        .binary_search_by_key(&fragment, |unit| unit.fragment_id)
        .is_err()
    {
        return plan_err!("Unknown Lance backfill fragment {fragment}");
    }
    let (unit, batches) = backfill_work(ctx, job, stores, Some(fragment), None)
        .await?
        .into_iter()
        .find(|(unit, _)| unit.fragment_id == fragment)
        .ok_or_else(|| {
            plan_datafusion_err!("Unknown Lance backfill fragment {fragment}")
        })?;
    write_unit(job, &unit, attempt, batches, stores).await
}

async fn backfill_work(
    ctx: &SessionContext,
    job: &LanceBackfillJob,
    stores: &LakeObjectStores,
    assigned: Option<u32>,
    mut first_reader: Option<ParquetRecordBatchReader>,
) -> Result<Vec<(BackfillWorkUnit, SendableRecordBatchStream)>> {
    let dataset = dataset_url(job.dataset_uri(), "Lance backfill")?;
    let input_schema = WireSchema::decode(job.input_schema.as_slice())
        .map_err(|_| plan_datafusion_err!("Invalid Lance backfill winner schema"))?;
    let input_schema = Arc::new(Schema::try_from(&input_schema)?);
    let (key_index, columns) = projection(&job.order, &input_schema)?;
    let new_schema = Arc::new(input_schema.project(&columns)?);
    let stage_store = ObjectStoreUrl::parse(job.stage_store())?;
    let store = ctx.runtime_env().object_store(&stage_store)?;
    let stage_root = Path::parse(&job.stage_root)?;
    let alignment = match (&job.order, key_index) {
        (BackfillOrder::Key { source, .. }, Some(index)) => Some(Arc::new(
            KeyAlignment::open(ctx, &job.plan, stores, source, index)
                .await
                .map_err(|error| {
                    storage_error(&dataset, "Open Lance backfill key scan", error)
                })?,
        )),
        _ => None,
    };
    let first_id = job.winners.first().map(|winner| winner.fragment_id);
    let columns = Arc::new(columns);
    // Lake checks the complete metadata inventory. In a fragment worker, only
    // the assigned stream owns a future capable of reading a winner.
    job.bridge(
        |winner| {
            assigned
                .is_none_or(|id| id == winner.fragment_id)
                .then_some(winner)
        },
        |selected| {
            let open = selected.map(|winner| {
                let cached = if first_id == Some(winner.fragment_id) {
                    first_reader.take()
                } else {
                    None
                };
                let winner = winner.clone();
                let store = Arc::clone(&store);
                let stage_root = stage_root.clone();
                let local_root = job.local_root.clone();
                let input_schema = Arc::clone(&input_schema);
                let new_schema = Arc::clone(&new_schema);
                let columns = Arc::clone(&columns);
                let alignment = alignment.clone();
                async move {
                    let reader = match cached {
                        Some(reader) => reader,
                        None => winner_reader(
                            store.as_ref(),
                            &stage_root,
                            local_root.as_deref(),
                            &winner,
                        )
                        .await
                        .map_err(|error| error.context(READ_WINNER))?,
                    };
                    if reader.schema() != input_schema {
                        return exec_err!(
                            "Lance backfill winner schemas differ across splits"
                        );
                    }
                    if let Some(alignment) = alignment {
                        let rows = reader.collect::<std::result::Result<Vec<_>, _>>()?;
                        let rows = concat_batches(&input_schema, &rows)?;
                        let rows = alignment
                            .align(winner.fragment_id, rows)
                            .await?
                            .project(&columns)?;
                        Ok(batch_stream(new_schema, stream::iter([Ok(rows)])))
                    } else {
                        let rows = reader.map(move |batch| Ok(batch?.project(&columns)?));
                        Ok(batch_stream(new_schema, stream::iter(rows)))
                    }
                }
            });
            async move {
                open.ok_or_else(|| {
                    exec_datafusion_err!(
                        "Backfill worker tried to read an unassigned winner"
                    )
                })?
                .await
            }
        },
    )
}

async fn write_unit(
    job: &LanceBackfillJob,
    unit: &BackfillWorkUnit,
    attempt: u32,
    batches: SendableRecordBatchStream,
    stores: &LakeObjectStores,
) -> Result<BackfillReceipt> {
    let dataset = dataset_url(job.dataset_uri(), "Lance backfill")?;
    let stage_store = ObjectStoreUrl::parse(job.stage_store())?;
    let fragment = unit.fragment_id;
    write_backfill_unit(
        &job.plan,
        unit,
        &job.attempt_id(fragment, attempt),
        batches,
        BackfillRuntime::from(stores),
    )
    .await
    .map_err(|error| match error {
        DataFusionError::Context(context, source) if context == READ_WINNER => {
            storage_error(stage_store.as_ref(), READ_WINNER, *source)
        }
        error => storage_error(
            &dataset,
            &format!("Write Lance backfill fragment {fragment} with copy-if-not-exists"),
            error,
        ),
    })
}

/// Publish the new dataset version from exactly one receipt per fragment.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn finalize_lance_backfill(
    job: &LanceBackfillJob,
    receipts: &[BackfillReceipt],
    stores: &LakeObjectStores,
) -> Result<u64> {
    job.validate()?;
    if receipts.len() != job.units().len() {
        return plan_err!(
            "Expected {} backfill receipts, received {}",
            job.units().len(),
            receipts.len()
        );
    }
    let mut fragments = BTreeSet::new();
    for receipt in receipts {
        let fragment = receipt.work_unit.fragment_id;
        if job
            .units()
            .binary_search_by_key(&fragment, |unit| unit.fragment_id)
            .ok()
            .is_none_or(|index| job.units()[index] != receipt.work_unit)
        {
            return plan_err!("Backfill receipt work unit does not match the job");
        }
        if !fragments.insert(fragment) {
            return plan_err!("Duplicate backfill receipt for Lance fragment {fragment}");
        }
        let valid_attempt = receipt
            .attempt_id
            .split_once('-')
            .and_then(|(attempt, _)| u32::from_str_radix(attempt, 16).ok())
            .is_some_and(|attempt| {
                receipt.attempt_id == job.attempt_id(fragment, attempt)
            });
        if receipt.plan_fingerprint != job.plan.plan_fingerprint || !valid_attempt {
            return plan_err!(
                "Backfill receipt does not belong to the Lance backfill job"
            );
        }
    }
    let dataset = dataset_url(job.dataset_uri(), "Lance backfill")?;
    finalize_backfill(&job.plan, receipts, BackfillRuntime::from(stores))
        .await
        .map_err(|error| {
            storage_error(
                &dataset,
                "Publish Lance backfill manifest with atomic PutMode::Create",
                error,
            )
        })
}

fn batch_stream(
    schema: SchemaRef,
    batches: impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(schema, batches))
}

fn lance_winners(
    stage: &PublishedStage,
    target: &Url,
) -> Result<(u64, BackfillOrder, Vec<Winner>)> {
    let mut baseline = None;
    let mut winners = BTreeMap::new();
    for split in &stage.manifest.splits {
        let source = split.lake_source.as_ref().ok_or_else(|| {
            plan_datafusion_err!(
                "Lance backfill requires Lake split provenance in the stage manifest"
            )
        })?;
        if split_fingerprint(&stage.manifest.plan_fingerprint, &source.file_proto)
            != split.split_fingerprint
        {
            return plan_err!(
                "Lake split provenance fingerprint differs from the winning checkpoint"
            );
        }
        let (lake, lake_file) = decode_lake_split(&source.file_proto)?;
        let LakeSplitPayload::Lance {
            dataset_uri,
            dataset_version,
            fragment_id,
            row_ranges,
            ..
        } = lake.payload
        else {
            return not_impl_err!(
                "Paimon backfill requires atomic schema-and-snapshot publication"
            );
        };
        if &dataset_url(&dataset_uri, "Lance backfill")? != target {
            return plan_err!(
                "Lance backfill target differs from the stage source dataset"
            );
        }
        if row_ranges.is_some() {
            return plan_err!(
                "Lance backfill requires complete fragments without row ranges"
            );
        }
        let identity = (dataset_version, &source.order);
        if *baseline.get_or_insert(identity) != identity {
            return plan_err!(
                "Lance backfill winners disagree about snapshot or row order"
            );
        }
        if winners
            .insert(
                fragment_id,
                Winner {
                    fragment_id,
                    split_id: split.split_id,
                    winning_attempt_id: split.winning_attempt_id,
                    data_rel_path: split.files.data_rel_path.clone(),
                    data_bytes: split.files.data_bytes,
                    data_sha256: split.files.data_sha256.clone(),
                    output_rows: split.files.output_rows,
                    lake_split: lake_file,
                },
            )
            .is_some()
        {
            return plan_err!("Duplicate winning split for Lance fragment {fragment_id}");
        }
    }
    if stage.manifest.dlq_rows != 0 {
        return plan_err!("Lance backfill requires a stage with zero DLQ rows");
    }
    let (version, order) = baseline.expect("validated nonempty manifest");
    if matches!(order, BackfillOrder::RequiresKey) {
        return plan_err!(
            "Lance backfill requires all visible rows and an unchanged source --row-key for this stage"
        );
    }
    Ok((version, order.clone(), winners.into_values().collect()))
}

fn validate_stage_store(stage_store: &ObjectStoreUrl) -> Result<()> {
    let url: &Url = stage_store.as_ref();
    if !url.username().is_empty() || url.password().is_some() {
        return plan_err!("Lance backfill requires a credential-free stage store URL");
    }
    Ok(())
}

pub(super) fn dataset_url(uri: &str, operation: &str) -> Result<Url> {
    let parsed = if FsPath::new(uri).is_absolute() {
        Url::from_file_path(uri).ok()
    } else {
        Url::parse(uri).ok()
    };
    let mut url = parsed
        .ok_or_else(|| plan_datafusion_err!("{operation} requires a dataset URI"))?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return plan_err!("{operation} requires a credential-free dataset URI");
    }
    url.path_segments_mut()
        .map_err(|()| plan_datafusion_err!("Invalid Lance dataset URI"))?
        .pop_if_empty();
    Ok(url)
}

async fn winner_reader(
    store: &dyn ObjectStore,
    stage_root: &Path,
    local_root: Option<&FsPath>,
    winner: &Winner,
) -> Result<ParquetRecordBatchReader> {
    let relative = &winner.data_rel_path;
    if let Some(root) = local_root {
        check_local_file(&root.join(relative)).await?;
    }
    let path = stage_path(stage_root, relative);
    let bytes = store.get(&path).await?.bytes().await?;
    if bytes.len() as u64 != winner.data_bytes
        || hex::encode(Sha256::digest(&bytes)) != winner.data_sha256
    {
        return exec_err!("Lance backfill winner size or checksum differs at {path}");
    }
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    if u64::try_from(reader.metadata().file_metadata().num_rows()).ok()
        != Some(winner.output_rows)
    {
        return exec_err!("Lance backfill winner row count differs at {path}");
    }
    Ok(reader.build()?)
}

struct KeyAlignment {
    scan: Arc<dyn ExecutionPlan>,
    partitions: HashMap<u32, usize>,
    task_ctx: Arc<TaskContext>,
    key_index: usize,
}

impl KeyAlignment {
    async fn open(
        ctx: &SessionContext,
        plan: &BackfillPlan,
        stores: &LakeObjectStores,
        source: &str,
        key_index: usize,
    ) -> Result<Self> {
        let table = LanceReadOnlyTable::open_with_stores(
            plan.dataset_uri(),
            Some(plan.dataset_version()),
            &Default::default(),
            stores,
        )
        .await?;
        let index = table.schema().index_of(source)?;
        let scan = table.scan(&ctx.state(), Some(&[index]), &[], None).await?;
        let config = lake_config(scan.as_ref())
            .ok_or_else(|| plan_datafusion_err!("Missing Lance backfill source scan"))?;
        let mut partitions = HashMap::new();
        for (partition, group) in config.file_groups.iter().enumerate() {
            let [file] = group.files() else {
                return plan_err!(
                    "Lance backfill key scan requires one fragment per partition"
                );
            };
            let Some(LakeSplitExt {
                payload:
                    LakeSplitPayload::Lance {
                        fragment_id,
                        row_ranges: None,
                        ..
                    },
                ..
            }) = file.extension::<LakeSplitExt>()
            else {
                return plan_err!(
                    "Lance backfill key scan requires whole Lance fragments"
                );
            };
            if partitions.insert(*fragment_id, partition).is_some() {
                return plan_err!(
                    "Duplicate Lance backfill source fragment {fragment_id}"
                );
            }
        }
        // Keep each partition pinned to its fragment even when file streams can steal work.
        let scan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_preserve_order(true)
                .build(),
        );
        Ok(Self {
            scan,
            partitions,
            task_ctx: ctx.task_ctx(),
            key_index,
        })
    }

    async fn align(&self, fragment: u32, rows: RecordBatch) -> Result<RecordBatch> {
        let partition = self.partitions.get(&fragment).ok_or_else(|| {
            plan_datafusion_err!("Missing Lance backfill source fragment {fragment}")
        })?;
        let winner_keys = rows.column(self.key_index);
        if winner_keys.logical_null_count() != 0 {
            return plan_err!("Lance backfill winner row keys must be non-null");
        }
        let encoder =
            RowConverter::new(vec![SortField::new(winner_keys.data_type().clone())])?;
        let mut source_keys = HashMap::new();
        let mut batches = self.scan.execute(*partition, Arc::clone(&self.task_ctx))?;
        while let Some(batch) = batches.try_next().await? {
            let keys = batch.column(0);
            if keys.logical_null_count() != 0 {
                return plan_err!("Lance backfill source row keys must be non-null");
            }
            for key in encoder.convert_columns(std::slice::from_ref(keys))?.iter() {
                let visible_offset = source_keys.len();
                if source_keys
                    .insert(key.data().to_vec(), visible_offset)
                    .is_some()
                {
                    return plan_err!(
                        "Lance backfill source row keys must be unique per fragment"
                    );
                }
            }
        }
        if source_keys.len() != rows.num_rows() {
            return plan_err!(
                "Lance backfill requires all visible rows of fragment {fragment}: expected {}, got {}",
                source_keys.len(),
                rows.num_rows()
            );
        }
        let mut indices = vec![0; rows.num_rows()];
        let encoded = encoder.convert_columns(std::slice::from_ref(winner_keys))?;
        for (row, key) in encoded.iter().enumerate() {
            let offset = source_keys.remove(key.data()).ok_or_else(|| {
                plan_datafusion_err!("Lance backfill winner row key is missing or repeated in fragment {fragment}")
            })?;
            indices[offset] = row as u64;
        }
        Ok(take_record_batch(&rows, &UInt64Array::from(indices))?)
    }
}
