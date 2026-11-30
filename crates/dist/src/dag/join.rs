// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::{self, Formatter};
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    JoinType, Result, exec_err, plan_datafusion_err, plan_err, resources_err,
};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
    ExecutionPlanProperties, PlanProperties, ReplaceChildrenOptions,
    SendableRecordBatchStream,
    joins::NestedLoopJoinExec,
    stream::{EmptyRecordBatchStream, RecordBatchStreamAdapter},
    streaming::{PartitionStream, StreamingTableExec},
};
use futures::{TryStreamExt, future};

use crate::shuffle::{ShufflePartitioning, ShuffleStageReader};

use super::input::{DagInput, InputMode};

const MAX_INPUT_ROWS: u64 = 1_048_576;
const MAX_CANDIDATE_PAIRS: u64 = 16_777_216;
const MAX_BYTES: usize = 128 * 1024 * 1024;
const MAX_BROADCAST_ROWS: u64 = 32_768;
const MAX_BROADCAST_BYTES: usize = 8 * 1024 * 1024;
const MAX_BROADCAST_TASKS: usize = 64;

pub(super) fn parallel_probes(count: usize) -> bool {
    (2..=MAX_BROADCAST_TASKS).contains(&count)
}

pub(super) fn can_broadcast(join_type: JoinType) -> bool {
    // No task can decide whether a build row matched a different probe split.
    matches!(
        join_type,
        JoinType::Inner | JoinType::Right | JoinType::RightSemi | JoinType::RightAnti
    )
}

/// Bind the native template to immutable, budgeted shuffle inputs. Each attempt
/// constructs a native join with one probe partition, so its build bitmap and
/// spill barrier never depend on another independently leased task.
#[derive(Debug)]
pub(super) struct DagNestedLoopJoin {
    template: Arc<dyn ExecutionPlan>,
    build: ShuffleStageReader,
    probe: ShuffleStageReader,
    broadcast: bool,
}

impl DagNestedLoopJoin {
    pub(super) fn try_new(template: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let join = template
            .downcast_ref::<NestedLoopJoinExec>()
            .ok_or_else(|| plan_datafusion_err!("Expected a DAG nested-loop join"))?;
        let build = join_input(join.left().as_ref())?;
        let probe = join_input(join.right().as_ref())?;
        let count = join.right().output_partitioning().partition_count();
        if build.mode != InputMode::Buckets
            || join.left().output_partitioning().partition_count() != 1
            || !matches!(
                (probe.mode, count),
                (InputMode::Buckets, 1) | (InputMode::Winners, 2..)
            )
            || (count > 1
                && (!can_broadcast(*join.join_type()) || !parallel_probes(count)))
        {
            return plan_err!("Invalid DAG nested-loop join input layout");
        }

        let build = build.reader()?.clone();
        let probe = probe.reader()?.clone();
        let (build_rows, build_bytes) = input_size(&build)?;
        let (probe_rows, probe_bytes) = input_size(&probe)?;
        if build_rows.saturating_add(probe_rows) > MAX_INPUT_ROWS
            || build_bytes.saturating_add(probe_bytes) > MAX_BYTES as u64
            || build_rows.saturating_mul(probe_rows) > MAX_CANDIDATE_PAIRS
        {
            return resources_err!(
                "DAG nested-loop join input budget exceeded: build {build_rows} rows/{build_bytes} IPC bytes, probe {probe_rows} rows/{probe_bytes} IPC bytes (limits: {MAX_INPUT_ROWS} total rows, {MAX_BYTES} total IPC bytes, {MAX_CANDIDATE_PAIRS} candidate pairs)"
            );
        }
        let broadcast = count > 1
            && build_rows <= MAX_BROADCAST_ROWS
            && build_bytes <= MAX_BROADCAST_BYTES as u64
            && build_bytes.saturating_mul(count as u64) <= MAX_BYTES as u64;
        Ok(Self {
            template,
            build,
            probe,
            broadcast,
        })
    }
}

impl DisplayAs for DagNestedLoopJoin {
    fn fmt_as(&self, format: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        self.template.fmt_as(format, f)?;
        write!(f, ", dag_broadcast={}", self.broadcast)
    }
}

impl ExecutionPlan for DagNestedLoopJoin {
    fn name(&self) -> &str {
        self.template.name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.template.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.template.children()
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.template.apply_expressions(f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::try_new(
            Arc::clone(&self.template).replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition >= self.properties().output_partitioning().partition_count() {
            return exec_err!("Invalid DAG nested-loop join partition {partition}");
        }
        // If the chosen build is larger than the broadcast budget, task 0 is
        // the entire gather join. The other slots publish empty results.
        if !self.broadcast && partition != 0 {
            return Ok(Box::pin(EmptyRecordBatchStream::new(self.schema())));
        }
        let build = JoinInput {
            reader: self.build.clone(),
            winner: None,
            limit: if self.broadcast {
                MAX_BROADCAST_BYTES
            } else {
                MAX_BYTES
            },
            label: "build",
        };
        let probe = JoinInput {
            reader: self.probe.clone(),
            winner: self.broadcast.then_some(partition),
            limit: MAX_BYTES,
            label: "probe",
        };
        let plan = Arc::clone(&self.template).replace_children(
            vec![build.into_plan()?, probe.into_plan()?],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        Ok(limit_bytes(plan.execute(0, ctx)?, MAX_BYTES, "output"))
    }
}

fn join_input(input: &dyn ExecutionPlan) -> Result<&DagInput> {
    input.downcast_ref::<DagInput>().ok_or_else(|| {
        plan_datafusion_err!("DAG nested-loop join requires shuffle inputs")
    })
}

fn input_size(reader: &ShuffleStageReader) -> Result<(u64, u64)> {
    let manifest = reader.manifest();
    if manifest.partitioning != ShufflePartitioning::Gather {
        return plan_err!("DAG nested-loop join requires one shuffle bucket per winner");
    }
    Ok(manifest
        .winners
        .iter()
        .fold((0_u64, 0_u64), |(rows, bytes), winner| {
            let bucket = &winner.partitions[0];
            (
                rows.saturating_add(bucket.rows),
                bytes.saturating_add(bucket.len),
            )
        }))
}

#[derive(Debug)]
struct JoinInput {
    reader: ShuffleStageReader,
    winner: Option<usize>,
    limit: usize,
    label: &'static str,
}

impl JoinInput {
    fn into_plan(self) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(StreamingTableExec::try_new(
            Arc::clone(self.schema()),
            vec![Arc::new(self)],
            None,
            [],
            false,
            None,
        )?))
    }
}

impl PartitionStream for JoinInput {
    fn schema(&self) -> &SchemaRef {
        &self.reader.manifest().schema
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        limit_bytes(self.reader.read(0, self.winner), self.limit, self.label)
    }
}

fn limit_bytes(
    stream: SendableRecordBatchStream,
    limit: usize,
    label: &'static str,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let mut bytes = 0_usize;
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream.and_then(move |batch| {
            bytes = bytes.saturating_add(batch.get_array_memory_size());
            future::ready(if bytes > limit {
                resources_err!(
                    "DAG nested-loop join {label} exceeds {limit} decoded Arrow bytes"
                )
            } else {
                Ok(batch)
            })
        }),
    ))
}
