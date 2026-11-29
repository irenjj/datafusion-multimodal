// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use datafusion_common::{Result, plan_datafusion_err, plan_err};
use futures::{Stream, TryStreamExt};
use paimon::Table;
use paimon::arrow::arrow_field_to_paimon_type;
use paimon::backfill_bridge::{
    BackfillColumn, BackfillPlan, BackfillResult, BackfillUnit, commit_backfill,
    plan_backfill, write_backfill_unit,
};
use paimon::spec::{DataFileMeta, TableSchema};
use serde::{Deserialize, Serialize};

use crate::media::external;
use crate::paimon_storage::PaimonStorageConfigs;

use super::BackfillRuntime;
use super::plan::validate_columns;

/// Paimon backfill pinned to one snapshot and its schema. Serialize with Serde
/// for transport between trusted processes running the same bridge version.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PaimonBackfillPlan(BackfillPlan);

impl PaimonBackfillPlan {
    /// The baseline snapshot used to read the source rows.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn snapshot_id(&self) -> i64 {
        self.0.spec().snapshot_id()
    }

    /// Exact Arrow schema for worker batches, including the allocated Paimon
    /// field IDs on the new fields.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn input_schema(&self) -> Result<SchemaRef> {
        self.0.spec().input_schema().map_err(external)
    }
}

/// One complete physical row-ID group from a Paimon backfill plan.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PaimonBackfillUnit(BackfillUnit);

impl PaimonBackfillUnit {
    /// The first physical row ID, unique among the units of the plan.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn first_row_id(&self) -> i64 {
        self.0.first_row_id
    }

    /// Physical row count, including any deleted rows in the group.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn row_count(&self) -> i64 {
        self.0.row_count
    }
}

/// Candidate files staged by one worker attempt.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PaimonBackfillReceipt(BackfillResult);

impl PaimonBackfillReceipt {
    /// The physical group covered by the attempt.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn unit(&self) -> PaimonBackfillUnit {
        PaimonBackfillUnit(self.0.unit().clone())
    }

    /// The worker's attempt ID.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn attempt_id(&self) -> &str {
        self.0.attempt_id()
    }

    /// The staged data files for this attempt.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn files(&self) -> &[DataFileMeta] {
        self.0.files()
    }

    /// Encode the receipt for transport or coordinator recovery.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(external)
    }

    /// Decode a receipt from a trusted worker running the same bridge version.
    ///
    /// # Public Only for Internal Use:
    /// See the [internal API policy] for details.
    /// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(external)
    }
}

/// Plan new nullable columns for a native main-branch Data Evolution table
/// at its current snapshot. The planner allocates Paimon field IDs in memory.
///
/// # Errors
/// Returns an error for an invalid table, stale baseline, or unsupported or
/// conflicting columns.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn prepare_paimon_backfill(
    table: &Table,
    columns: &Schema,
) -> Result<(PaimonBackfillPlan, Vec<PaimonBackfillUnit>)> {
    validate_table(table.schema())?;
    let snapshot = table
        .snapshot_manager()
        .get_latest_snapshot()
        .await
        .map_err(external)?
        .ok_or_else(|| {
            plan_datafusion_err!("Paimon backfill requires an existing snapshot")
        })?;
    let schema = table
        .schema_manager()
        .schema(snapshot.schema_id())
        .await
        .map_err(external)?;
    validate_table(&schema)?;
    validate_columns(schema.fields().iter().map(|field| field.name()), columns)?;
    let columns = columns
        .fields()
        .iter()
        .map(|field| {
            Ok(BackfillColumn {
                name: field.name().clone(),
                data_type: arrow_field_to_paimon_type(field).map_err(external)?,
            })
        })
        .collect::<Result<_>>()?;
    let plan = Box::pin(plan_backfill(table, snapshot.id(), schema.id(), columns))
        .await
        .map_err(external)?;
    let units = plan
        .units()
        .iter()
        .cloned()
        .map(PaimonBackfillUnit)
        .collect();
    Ok((PaimonBackfillPlan(plan), units))
}

/// Plan a backfill with locally resolved FileIO for a filesystem-managed
/// main-branch table. Without a match, use the table's existing FileIO.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn prepare_paimon_backfill_with_storage(
    table: &Table,
    columns: &Schema,
    storage: &PaimonStorageConfigs,
) -> Result<(PaimonBackfillPlan, Vec<PaimonBackfillUnit>)> {
    let table = bind_storage(table, storage)?;
    prepare_paimon_backfill(&table, columns).await
}

/// Stage only the new columns in increasing physical row-ID order, with one
/// position per row in the unit. Use NULL placeholders for deleted rows and
/// use [`PaimonBackfillPlan::input_schema`] for every batch.
///
/// The worker uses the table handle's FileIO. The bridge can abort a failed
/// stream on a best-effort basis. Failed and losing attempts can leave files
/// for reference-aware orphan cleanup.
///
/// # Errors
/// Returns an error for an invalid unit, attempt ID, batch schema or row count,
/// or a read or write failure.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn write_paimon_backfill_unit<'a>(
    table: &Table,
    plan: &PaimonBackfillPlan,
    unit: &PaimonBackfillUnit,
    attempt_id: &str,
    batches: impl Stream<Item = Result<RecordBatch>> + Send,
    _runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<PaimonBackfillReceipt> {
    write_unit(table, plan, unit, attempt_id, batches).await
}

/// Stage a unit as in [`write_paimon_backfill_unit`] using locally resolved
/// FileIO for a filesystem-managed main-branch table. Without a match, use
/// the table's existing FileIO.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn write_paimon_backfill_unit_with_storage(
    table: &Table,
    plan: &PaimonBackfillPlan,
    unit: &PaimonBackfillUnit,
    attempt_id: &str,
    batches: impl Stream<Item = Result<RecordBatch>> + Send,
    storage: &PaimonStorageConfigs,
) -> Result<PaimonBackfillReceipt> {
    let table = bind_storage(table, storage)?;
    write_unit(&table, plan, unit, attempt_id, batches).await
}

async fn write_unit(
    table: &Table,
    plan: &PaimonBackfillPlan,
    unit: &PaimonBackfillUnit,
    attempt_id: &str,
    batches: impl Stream<Item = Result<RecordBatch>> + Send,
) -> Result<PaimonBackfillReceipt> {
    if !plan.0.units().contains(&unit.0) {
        return plan_err!("Paimon backfill unit is not in the pinned plan");
    }
    let batches = batches.map_err(|error| paimon::Error::DataInvalid {
        message: "Paimon backfill batch stream failed".into(),
        source: Some(Box::new(error)),
    });
    write_backfill_unit(table, plan.0.spec(), &unit.0, attempt_id, batches)
        .await
        .map(PaimonBackfillReceipt)
        .map_err(external)
}

/// Publish exactly one selected receipt per unit and return the new snapshot ID.
/// Retain the baseline, plan and chosen files through publication and recovery.
/// An exact replay returns the same ID while the published snapshot is retained.
/// A stale baseline rejects new publication.
///
/// The caller must exclude concurrent table mutations during publication and
/// recovery. The catalog can discover the new schema before the snapshot CAS,
/// and a failed CAS can leave that schema visible. Readers pinned to a snapshot
/// use its schema. This function leaves unreferenced candidate files in place
/// for orphan cleanup.
///
/// # Errors
/// Returns an error for invalid winners, a stale baseline, or a storage or
/// publication failure.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn finalize_paimon_backfill(
    table: &Table,
    plan: &PaimonBackfillPlan,
    receipts: &[PaimonBackfillReceipt],
) -> Result<i64> {
    let winners = receipts
        .iter()
        .map(|receipt| receipt.0.clone())
        .collect::<Vec<_>>();
    Box::pin(commit_backfill(table, &plan.0, &winners))
        .await
        .map_err(external)
}

/// Publish a filesystem-managed main-branch backfill as in
/// [`finalize_paimon_backfill`] with locally resolved FileIO. Without a match,
/// use the table's existing FileIO.
///
/// # Public Only for Internal Use:
/// See the [internal API policy] for details.
/// [internal API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn finalize_paimon_backfill_with_storage(
    table: &Table,
    plan: &PaimonBackfillPlan,
    receipts: &[PaimonBackfillReceipt],
    storage: &PaimonStorageConfigs,
) -> Result<i64> {
    let table = bind_storage(table, storage)?;
    finalize_paimon_backfill(&table, plan, receipts).await
}

fn bind_storage<'a>(
    table: &'a Table,
    storage: &PaimonStorageConfigs,
) -> Result<Cow<'a, Table>> {
    let Some(file_io) = storage.file_io(table.location())? else {
        return Ok(Cow::Borrowed(table));
    };
    // Reconstructing a filesystem handle would discard catalog and branch identity.
    if table.rest_table_uuid().is_some()
        || table.is_branch_reference()
        || !table.is_main_branch()
    {
        return plan_err!(
            "Paimon backfill requires the main branch of a filesystem-managed table"
        );
    }
    Table::from_resolved_schema(
        file_io,
        table.identifier().clone(),
        table.location().to_owned(),
        table.schema().clone(),
        table.branch(),
    )
    .map(Cow::Owned)
    .map_err(external)
}

fn validate_table(schema: &TableSchema) -> Result<()> {
    let options = schema.core_options();
    if options.is_format_table() || !schema.primary_keys().is_empty() {
        return plan_err!("Paimon backfill requires a native table without primary keys");
    }
    if !options.data_evolution_enabled() || !options.row_tracking_enabled() {
        return plan_err!(
            "Paimon backfill requires data-evolution.enabled=true and row-tracking.enabled=true"
        );
    }
    Ok(())
}
