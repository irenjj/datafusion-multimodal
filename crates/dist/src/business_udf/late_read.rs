// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use datafusion::arrow::array::{RecordBatch, UInt64Array};
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Result, plan_err};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::{
    ExecutionPlan,
    filter::{FilterExec, FilterExecBuilder},
};
use datafusion_lake::late_read::{LanceLateReader, project_lance_row_ids};

use super::{
    exec::{Call, DeferredProjection},
    permanent,
};

pub(super) struct LateBinaryRead {
    schema: SchemaRef,
    deferred: Vec<usize>,
    names: Vec<String>,
    reader: LanceLateReader,
}

impl LateBinaryRead {
    pub fn try_rebuild(
        schema: SchemaRef,
        deferred: Vec<usize>,
        input: &dyn ExecutionPlan,
    ) -> Result<Self> {
        let lean = input.schema();
        let Some((row_id, fields)) = lean.fields().split_last() else {
            return plan_err!("Missing Lance late-read row identity");
        };
        if row_id.name() != "_rowid"
            || deferred.is_empty()
            || deferred.windows(2).any(|pair| pair[0] >= pair[1])
            || deferred.iter().any(|&idx| idx >= schema.fields().len())
            || schema.fields().len().checked_sub(deferred.len()) != Some(fields.len())
            || schema.field_with_name("_rowid").is_ok()
        {
            return plan_err!("Invalid Lance late-read projection");
        }
        let mut remaining = fields.iter();
        let mut names = Vec::with_capacity(deferred.len());
        for (idx, field) in schema.fields().iter().enumerate() {
            if deferred.binary_search(&idx).is_ok() {
                if !is_binary(field.data_type()) {
                    return plan_err!("Only Binary and LargeBinary can be deferred");
                }
                names.push(field.name().clone());
            } else if remaining.next() != Some(field) {
                return plan_err!("Lance late-read projection changed a retained field");
            }
        }
        let mut leaf = input;
        while let Some(filter) = leaf.downcast_ref::<FilterExec>() {
            if filter.projection().is_some() {
                return plan_err!(
                    "Lance late read requires a direct row-ID scan with optional filters"
                );
            }
            leaf = filter.input().as_ref();
        }
        let Some(reader) = LanceLateReader::try_from_lance_scan(leaf) else {
            return plan_err!("Lance late read requires its pinned row-ID scan");
        };
        Ok(Self {
            schema,
            deferred,
            names,
            reader,
        })
    }

    pub fn try_plan(
        input: &Arc<dyn ExecutionPlan>,
        calls: &[Call],
    ) -> Result<Option<(DeferredProjection, Arc<dyn ExecutionPlan>)>> {
        let schema = input.schema();
        if schema
            .fields()
            .iter()
            .map(|f| f.name())
            .collect::<HashSet<_>>()
            .len()
            != schema.fields().len()
        {
            return Ok(None);
        }
        let deferred: BTreeSet<_> = calls
            .iter()
            .flat_map(|call| &call.args)
            .flat_map(collect_columns)
            .map(|column| column.index())
            .filter(|&idx| {
                schema
                    .fields()
                    .get(idx)
                    .is_some_and(|field| is_binary(field.data_type()))
            })
            .collect();
        if deferred.is_empty() {
            return Ok(None);
        }
        let names: Vec<_> = deferred
            .iter()
            .map(|idx| schema.field(*idx).name().clone())
            .collect();
        let Some(lean) = project(input, &names)? else {
            return Ok(None);
        };
        let spec = DeferredProjection {
            schema,
            indices: deferred.into_iter().collect(),
        };
        Ok(Some((spec, lean)))
    }

    pub async fn materialize(&self, batch: &RecordBatch) -> Result<(RecordBatch, usize)> {
        let ids = batch
            .columns()
            .last()
            .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| permanent("invalid Lance late-read row ID array"))?;
        let payload = self.reader.take_binary(ids, &self.names).await?;
        let mut retained = batch.columns().iter();
        let mut read_bytes = 0_usize;
        let columns = self
            .schema
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, field)| {
                if self.deferred.binary_search(&idx).is_ok() {
                    let column =
                        payload.column_by_name(field.name()).ok_or_else(|| {
                            permanent("Lance late read omitted a binary column")
                        })?;
                    read_bytes = read_bytes
                        .saturating_add(column.to_data().get_slice_memory_size()?);
                    Ok(Arc::clone(column))
                } else {
                    Ok(Arc::clone(retained.next().ok_or_else(|| {
                        permanent("Lance late read omitted a retained column")
                    })?))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            RecordBatch::try_new(Arc::clone(&self.schema), columns)?,
            read_bytes,
        ))
    }
}

fn is_binary(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Binary | DataType::LargeBinary)
}

fn project(
    plan: &Arc<dyn ExecutionPlan>,
    deferred: &[String],
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(filter) = plan.downcast_ref::<FilterExec>() else {
        return project_lance_row_ids(plan.as_ref(), deferred);
    };
    if filter.projection().is_some()
        || collect_columns(filter.predicate())
            .iter()
            .any(|column| deferred.iter().any(|name| name == column.name()))
    {
        return Ok(None);
    }
    let Some(child) = project(filter.input(), deferred)? else {
        return Ok(None);
    };
    let schema = child.schema();
    let predicate = Arc::clone(filter.predicate())
        .transform_up(|expr| {
            if let Some(column) = expr.downcast_ref::<Column>() {
                let idx = schema.index_of(column.name())?;
                return Ok(Transformed::yes(Arc::new(Column::new(column.name(), idx))));
            }
            Ok(Transformed::no(expr))
        })
        .data()?;
    Ok(Some(Arc::new(
        FilterExecBuilder::from(filter)
            .with_input(child)
            .with_predicate(predicate)
            .build()?,
    )))
}
