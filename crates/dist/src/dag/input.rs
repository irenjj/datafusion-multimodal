// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result, exec_err, plan_datafusion_err, plan_err};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{LexOrdering, PhysicalExpr};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    SendableRecordBatchStream, sorts::sort_preserving_merge::SortPreservingMergeExec,
};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalProtoConverterExtension,
};

use crate::shuffle::{
    BroadcastStageExec, ShufflePartitionExec, ShufflePartitioning, ShuffleStageReader,
    no_children,
};
use crate::{ExtensionOperatorPolicy, NamedPhysicalExtensionCodec};

use super::StageId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputMode {
    /// Output partition p reads bucket p across producer tasks.
    Buckets,
    /// Output partition p reads just the bucket-zero stream from producer p.
    Winners,
    /// The build input is a single partition containing all producer rows.
    Broadcast,
}

/// A leaf used during planning and replaced by a manifest-backed leaf on decode.
#[derive(Clone, Debug)]
pub(super) struct DagInput {
    pub(super) source: StageId,
    pub(super) mode: InputMode,
    pub(super) properties: Arc<PlanProperties>,
    reader: Option<ShuffleStageReader>,
    ordering: Option<LexOrdering>,
}

impl DagInput {
    pub(super) fn new(
        source: StageId,
        mode: InputMode,
        properties: Arc<PlanProperties>,
    ) -> Self {
        Self {
            source,
            mode,
            properties,
            reader: None,
            ordering: None,
        }
    }

    pub(super) fn reader(&self) -> Result<&ShuffleStageReader> {
        self.reader.as_ref().ok_or_else(|| {
            plan_datafusion_err!("Unbound DAG input from stage {}", self.source.0)
        })
    }

    pub(super) fn bind(
        &self,
        reader: &ShuffleStageReader,
        ctx: &TaskContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let manifest = reader.manifest();
        let count = self.properties.output_partitioning().partition_count();
        let matches = match self.mode {
            InputMode::Buckets => manifest.partitions == count,
            InputMode::Winners => {
                manifest.partitioning == ShufflePartitioning::Gather
                    && manifest.winners.len() == count
                    && manifest
                        .winners
                        .iter()
                        .enumerate()
                        .all(|(index, winner)| winner.split_id == index as u64)
            }
            InputMode::Broadcast => manifest.partitioning == ShufflePartitioning::Gather,
        };
        if manifest.schema != self.schema() || !matches {
            return plan_err!(
                "Shuffle manifest is incompatible with input from stage {}",
                self.source.0
            );
        }

        if self.mode == InputMode::Broadcast {
            return Ok(Arc::new(BroadcastStageExec::try_new(reader.clone())?));
        }
        let mut input = self.clone();
        input.reader = Some(reader.clone());
        input.ordering = reader.ordering(ctx)?;
        if self.properties.output_ordering() != input.ordering.as_ref() {
            return plan_err!(
                "Shuffle manifest ordering differs from input from stage {}",
                self.source.0
            );
        }
        Ok(Arc::new(input))
    }
}

impl DisplayAs for DagInput {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "DagInput: stage={}, mode={:?}", self.source.0, self.mode)
    }
}

impl ExecutionPlan for DagInput {
    fn name(&self) -> &str {
        "DagInput"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        no_children(self, &children)
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition >= self.properties.output_partitioning().partition_count() {
            return exec_err!("Invalid DAG input partition {partition}");
        }
        let reader = self.reader()?;
        if self.mode == InputMode::Winners {
            return Ok(reader.read(0, Some(partition)));
        }
        let bucket =
            ShufflePartitionExec::new(reader.clone(), partition, self.ordering.clone())?;
        if let Some(ordering) = &self.ordering {
            return SortPreservingMergeExec::new(ordering.clone(), Arc::new(bucket))
                .execute(0, ctx);
        }
        bucket.execute(0, ctx)
    }
}

/// Resolve each template leaf by its unique producer stage ID.
#[derive(Default, Debug)]
pub(super) struct DagInputCodec(pub(super) BTreeMap<StageId, Arc<dyn ExecutionPlan>>);

impl NamedPhysicalExtensionCodec for DagInputCodec {
    fn extension_name(&self) -> &str {
        "df.dist.dag_input"
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        node.is::<DagInput>().then_some(ExtensionOperatorPolicy {
            map_only: false,
            speculation_allowed: true,
        })
    }

    fn try_encode(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        Ok(node
            .downcast_ref::<DagInput>()
            .map(|node| (1, (node.source.0 as u64).to_le_bytes().to_vec())))
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        _: &TaskContext,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok(id) = <[u8; 8]>::try_from(payload) else {
            return plan_err!("Invalid DAG stage input ID");
        };
        if version != 1 || !inputs.is_empty() {
            return plan_err!("DAG input requires version 1 and no children");
        }
        let index = usize::try_from(u64::from_le_bytes(id)).map_err(|error| {
            plan_datafusion_err!("Invalid DAG stage input ID: {error}")
        })?;
        self.0
            .get(&StageId(index))
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Missing DAG input from stage {index}"))
    }
}
