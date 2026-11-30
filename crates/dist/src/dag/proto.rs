// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{Result, plan_err};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_proto::physical_plan::{
    DefaultPhysicalProtoConverter, PhysicalExtensionCodec, PhysicalPlanDecodeContext,
    PhysicalPlanNodeExt, PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::{
    PhysicalExprNode, PhysicalPlanNode, physical_plan_node::PhysicalPlanType,
    window_agg_exec_node::InputOrderMode as ProtoWindowOrderMode,
};
use prost::{Message, encoding::bytes};

use crate::fingerprint::{encode_plan, encode_schema};

use super::join::DagNestedLoopJoin;

pub(super) struct DagProtoConverter;

impl PhysicalProtoConverterExtension for DagProtoConverter {
    fn proto_to_execution_plan(
        &self,
        proto: &PhysicalPlanNode,
        ctx: &PhysicalPlanDecodeContext<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use PhysicalPlanType::*;
        match &proto.physical_plan_type {
            Some(
                ParquetScan(_)
                | Empty(_)
                | Projection(_)
                | GlobalLimit(_)
                | LocalLimit(_)
                | Aggregate(_)
                | HashJoin(_)
                | Sort(_)
                | CoalesceBatches(_)
                | Filter(_)
                | SortPreservingMerge(_)
                | Union(_)
                | Interleave(_),
            ) => self.default_proto_to_execution_plan(proto, ctx),
            Some(Window(window)) => {
                if window.window_expr.is_empty()
                    || !matches!(
                        window.input_order_mode,
                        None | Some(ProtoWindowOrderMode::Sorted(_))
                    )
                {
                    return plan_err!("Invalid DAG window template");
                }
                self.default_proto_to_execution_plan(proto, ctx)
            }
            Some(NestedLoopJoin(_)) => Ok(Arc::new(DagNestedLoopJoin::try_new(
                self.default_proto_to_execution_plan(proto, ctx)?,
            )?)),
            Some(Extension(extension)) if extension.plan_name.is_none() => {
                self.default_proto_to_execution_plan(proto, ctx)
            }
            _ => plan_err!("Unsupported physical plan node in DAG template"),
        }
    }

    fn execution_plan_to_proto(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<PhysicalPlanNode> {
        #[cfg(feature = "lake")]
        if let Some(proto) = super::lake::encode(plan)? {
            return Ok(proto);
        }
        #[cfg(all(feature = "ai", feature = "lake"))]
        if let Some(llm) = plan.downcast_ref::<datafusion_ai::llm::LlmExec>() {
            // DataFusion's anonymous extension fallback bypasses this converter
            // for direct children. Lake children need the DAG split assignments.
            let child = self.execution_plan_to_proto(llm.input(), codec)?;
            let mut node = Vec::new();
            codec.try_encode(Arc::clone(plan), &mut node, self)?;
            return Ok(PhysicalPlanNode {
                physical_plan_type: Some(PhysicalPlanType::Extension(
                    datafusion_proto::protobuf::PhysicalExtensionNode {
                        node,
                        inputs: vec![child],
                        plan_name: None,
                    },
                )),
            });
        }
        PhysicalPlanNode::try_from_physical_plan_with_converter(
            Arc::clone(plan),
            codec,
            self,
        )
    }

    fn proto_to_physical_expr(
        &self,
        proto: &PhysicalExprNode,
        schema: &Schema,
        ctx: &PhysicalPlanDecodeContext<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        self.default_proto_to_physical_expr(proto, schema, ctx)
    }

    fn physical_expr_to_proto(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<PhysicalExprNode> {
        DefaultPhysicalProtoConverter {}.physical_expr_to_proto(expr, codec)
    }
}

// Keep the DataFusion wire tags while serializing schema metadata in key order
// through every supported DAG operator. Dynamic filters have no consumers in
// the lowered plan, and their IDs are allocated afresh on each plan.
pub(super) fn encode_stage_plan(plan: PhysicalPlanNode) -> Vec<u8> {
    use PhysicalPlanType::*;
    let mut node = Vec::new();
    let tag = match plan.physical_plan_type {
        Some(Empty(mut empty)) => {
            schema(1, empty.schema.take(), &mut node);
            empty.encode_raw(&mut node);
            3
        }
        Some(Projection(mut projection)) => {
            child(1, projection.input.take().map(|n| *n), &mut node);
            schema(4, projection.schema.take(), &mut node);
            projection.encode_raw(&mut node);
            4
        }
        Some(GlobalLimit(mut limit)) => {
            child(1, limit.input.take().map(|n| *n), &mut node);
            limit.encode_raw(&mut node);
            6
        }
        Some(LocalLimit(mut limit)) => {
            child(1, limit.input.take().map(|n| *n), &mut node);
            limit.encode_raw(&mut node);
            7
        }
        Some(Aggregate(mut aggregate)) => {
            child(4, aggregate.input.take().map(|n| *n), &mut node);
            schema(7, aggregate.input_schema.take(), &mut node);
            schema(14, aggregate.schema.take(), &mut node);
            aggregate.dynamic_filter = None;
            aggregate.encode_raw(&mut node);
            8
        }
        Some(HashJoin(mut join)) => {
            child(1, join.left.take().map(|n| *n), &mut node);
            child(2, join.right.take().map(|n| *n), &mut node);
            join_filter(8, join.filter.take(), &mut node);
            join.dynamic_filter = None;
            join.encode_raw(&mut node);
            9
        }
        Some(Sort(mut sort)) => {
            child(1, sort.input.take().map(|n| *n), &mut node);
            sort.dynamic_filter = None;
            sort.encode_raw(&mut node);
            10
        }
        Some(CoalesceBatches(mut coalesce)) => {
            child(1, coalesce.input.take().map(|n| *n), &mut node);
            coalesce.encode_raw(&mut node);
            11
        }
        Some(Filter(mut filter)) => {
            child(1, filter.input.take().map(|n| *n), &mut node);
            filter.encode_raw(&mut node);
            12
        }
        Some(Window(mut window)) => {
            child(1, window.input.take().map(|n| *n), &mut node);
            window.encode_raw(&mut node);
            15
        }
        Some(Union(union)) => {
            children(1, union.inputs, &mut node);
            19
        }
        Some(Interleave(interleave)) => {
            children(1, interleave.inputs, &mut node);
            26
        }
        Some(NestedLoopJoin(mut join)) => {
            child(1, join.left.take().map(|n| *n), &mut node);
            child(2, join.right.take().map(|n| *n), &mut node);
            join_filter(4, join.filter.take(), &mut node);
            join.encode_raw(&mut node);
            22
        }
        Some(Extension(mut extension)) => {
            children(2, std::mem::take(&mut extension.inputs), &mut node);
            extension.encode_raw(&mut node);
            18
        }
        Some(SortPreservingMerge(mut merge)) => {
            child(1, merge.input.take().map(|n| *n), &mut node);
            merge.encode_raw(&mut node);
            21
        }
        _ => return encode_plan(plan),
    };
    let mut bytes = Vec::new();
    bytes::encode(tag, &node, &mut bytes);
    bytes
}

fn child(tag: u32, node: Option<PhysicalPlanNode>, output: &mut Vec<u8>) {
    if let Some(node) = node {
        bytes::encode(tag, &encode_stage_plan(node), output);
    }
}

fn schema(
    tag: u32,
    schema: Option<datafusion_proto::protobuf::Schema>,
    output: &mut Vec<u8>,
) {
    if let Some(schema) = schema {
        bytes::encode(tag, &encode_schema(schema), output);
    }
}

fn children(tag: u32, nodes: Vec<PhysicalPlanNode>, output: &mut Vec<u8>) {
    for node in nodes {
        child(tag, Some(node), output);
    }
}

fn join_filter(
    tag: u32,
    filter: Option<datafusion_proto::protobuf::JoinFilter>,
    output: &mut Vec<u8>,
) {
    if let Some(mut filter) = filter {
        let mut encoded = Vec::new();
        schema(3, filter.schema.take(), &mut encoded);
        filter.encode_raw(&mut encoded);
        bytes::encode(tag, &encoded, output);
    }
}
