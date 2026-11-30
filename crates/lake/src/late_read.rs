// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Snapshot-bound late materialization of ordinary Lance binary columns.

use std::sync::Arc;

use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Schema};
use datafusion_common::{Result, exec_err, plan_err};
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_plan::ExecutionPlan;
use lance::dataset::ProjectionRequest;
use lance_core::{ROW_ID, ROW_ID_FIELD};

use crate::lance_table::{LanceScan, lance_scan_error};
use crate::scan::{LakeScan, LakeSource};

fn source(plan: &dyn ExecutionPlan) -> Option<(&FileScanConfig, &LanceScan)> {
    let config = plan
        .downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref::<FileScanConfig>()?;
    let source = config.file_source().downcast_ref::<LakeSource>()?;
    match &source.engine {
        LakeScan::Lance(scan) => Some((config, scan)),
        LakeScan::Paimon(_) => None,
    }
}

/// Replace a direct, unordered Lance scan with its lean projection plus the
/// internal row identity. The scan retains its original predicates, snapshot
/// and split assignments.
pub fn project_lance_row_ids(
    plan: &dyn ExecutionPlan,
    binary_columns: &[String],
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((config, scan)) = source(plan) else {
        return Ok(None);
    };
    if plan.downcast_delegate().is_some()
        || config.limit.is_some()
        || config.preserve_order
        || !config.output_ordering.is_empty()
        || config.output_partitioning.is_some()
        || config.expr_adapter_factory.is_some()
    {
        return Ok(None);
    }
    let schema = plan.schema();
    if schema.field_with_name(ROW_ID).is_ok() {
        return Ok(None);
    }
    for name in binary_columns {
        if !schema.field_with_name(name).is_ok_and(|field| {
            matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
        }) {
            return Ok(None);
        }
    }
    let fields = schema
        .fields()
        .iter()
        .filter(|field| !binary_columns.contains(field.name()))
        .cloned()
        .chain(std::iter::once(Arc::new(ROW_ID_FIELD.clone())))
        .collect::<Vec<_>>();
    let lean_schema =
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    Ok(Some(LakeSource::plan(
        LakeScan::Lance(scan.clone()),
        lean_schema,
        None,
        config.file_groups.clone(),
        None,
    )?))
}

/// A late reader bound to the lean scan's opened snapshot and local stores.
#[derive(Clone)]
pub struct LanceLateReader(LanceScan);

impl LanceLateReader {
    /// Construct a reader using the exact same handle as the row-ID scan.
    pub fn try_from_lance_scan(plan: &dyn ExecutionPlan) -> Option<Self> {
        let (_, scan) = source(plan)?;
        plan.schema()
            .field_with_name(ROW_ID)
            .ok()
            .filter(|field| *field == &*ROW_ID_FIELD)?;
        Some(Self(scan.clone()))
    }

    /// Fetch the requested binary columns. Positional alignment is verified
    /// against the actual row IDs returned by the same pinned dataset.
    pub async fn take_binary(
        &self,
        row_ids: &UInt64Array,
        columns: &[String],
    ) -> Result<RecordBatch> {
        if row_ids.null_count() != 0 || row_ids.is_empty() {
            return exec_err!("Expected a non-empty batch of non-null Lance row IDs");
        }
        let dataset = self.0.pinned_dataset().await?;
        let raw_schema = Schema::from(dataset.schema());
        for name in columns {
            let field = raw_schema.field_with_name(name)?;
            if !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
                || dataset
                    .schema()
                    .field(name)
                    .is_some_and(lance_core::datatypes::Field::is_blob)
            {
                return plan_err!(
                    "Lance late read requires ordinary top-level binary columns"
                );
            }
        }
        let projection = ProjectionRequest::try_from_columns(
            columns
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(ROW_ID)),
            dataset.schema(),
        )
        .map_err(lance_scan_error)?;
        let values = dataset
            .take_builder(row_ids.values(), projection)
            .map_err(lance_scan_error)?
            .execute()
            .await
            .map_err(lance_scan_error)?;
        let read_ids = values
            .column_by_name(ROW_ID)
            .and_then(|column| column.as_any().downcast_ref::<UInt64Array>());
        if read_ids != Some(row_ids) {
            return exec_err!("Lance late read row IDs do not match the pinned scan");
        }
        Ok(values)
    }
}
