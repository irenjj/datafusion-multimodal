// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{ExecutionPlan, proto::ExecutionPlanEncodeCtx};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::{self, PhysicalExprNode};
use prost::Message;

use crate::{ExtensionOperatorPolicy, NamedPhysicalExtensionCodec};
use crate::{codec::VersionedExtensionNode, fingerprint::encode_schema};

use super::exec::{BusinessUdfExec, Call, DeferredProjection};
use super::{BusinessUdfRegistry, permanent};

const NAME: &str = "df.dist.business_udf";
const VERSION: u32 = 1;

#[derive(Debug)]
pub(super) struct BusinessUdfCodec;

#[derive(Message)]
struct Operator {
    #[prost(message, repeated, tag = "1")]
    calls: Vec<WireCall>,
    #[prost(message, optional, tag = "2")]
    deferred: Option<WireDeferredProjection>,
}

#[derive(Message)]
struct WireCall {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(string, tag = "2")]
    sha256: String,
    #[prost(string, tag = "3")]
    contract_sha256: String,
    #[prost(string, tag = "4")]
    output_name: String,
    #[prost(message, repeated, tag = "5")]
    args: Vec<PhysicalExprNode>,
}

#[derive(Message)]
struct WireDeferredProjection {
    #[prost(bytes, tag = "1")]
    original_schema: Vec<u8>,
    #[prost(uint32, repeated, tag = "2")]
    indices: Vec<u32>,
}

impl NamedPhysicalExtensionCodec for BusinessUdfCodec {
    fn extension_name(&self) -> &str {
        NAME
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        node.is::<BusinessUdfExec>()
            .then_some(ExtensionOperatorPolicy {
                map_only: true,
                // The deployment contract permits only deterministic, side-effect-free functions.
                speculation_allowed: true,
            })
    }

    fn try_encode(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        let Some(exec) = node.downcast_ref::<BusinessUdfExec>() else {
            return Ok(None);
        };
        let bytes =
            encode_payload(exec, |arg| converter.physical_expr_to_proto(arg, codec))?;
        Ok(Some((VERSION, bytes)))
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = inputs else {
            return plan_err!("Business UDF operator requires exactly one input");
        };
        if version != VERSION {
            return plan_err!("Unsupported business UDF operator version {version}");
        }
        let registry = BusinessUdfRegistry::from_task(ctx)?;
        let wire = Operator::decode(payload)
            .map_err(|_| permanent("invalid business UDF operator protobuf"))?;
        let deferred = wire
            .deferred
            .map(|read| {
                let proto = protobuf::Schema::decode(read.original_schema.as_slice())
                    .map_err(|_| {
                        plan_datafusion_err!("Invalid business UDF late-read schema")
                    })?;
                Ok::<_, datafusion::common::DataFusionError>(DeferredProjection {
                    schema: Arc::new(Schema::try_from(&proto)?),
                    indices: read.indices.into_iter().map(|idx| idx as usize).collect(),
                })
            })
            .transpose()?;
        let schema = deferred
            .as_ref()
            .map_or_else(|| input.schema(), |read| Arc::clone(&read.schema));
        let decode = PhysicalPlanDecodeContext::new(ctx, codec);
        let calls = wire.calls.into_iter().map(|call| {
            let function = registry.functions.get(&call.name)
                .filter(|function| function.definition.sha256 == call.sha256
                    && function.contract_sha256 == call.contract_sha256)
                .ok_or_else(|| permanent("worker registry disagrees with the pinned business UDF contract"))?;
            let args = call.args.iter().map(|arg| converter.proto_to_physical_expr(arg, &schema, &decode)).collect::<Result<_>>()?;
            Ok(Call { output_name: call.output_name, function: Arc::clone(function), args })
        }).collect::<Result<_>>()?;
        Ok(Arc::new(BusinessUdfExec::try_new(
            Arc::clone(input),
            Arc::new(calls),
            Arc::clone(&registry.endpoint),
            deferred,
        )?))
    }
}

pub(super) fn encode_operator(
    exec: &BusinessUdfExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<protobuf::PhysicalPlanNode> {
    let node = VersionedExtensionNode {
        extension_name: NAME.into(),
        schema_version: VERSION,
        payload: encode_payload(exec, |arg| ctx.encode_expr(arg))?,
    };
    // Use the scoped converter for the child. The upstream anonymous codec
    // fallback directly serializes a child Lake scan as a split-free map template.
    let extension = protobuf::PhysicalExtensionNode {
        node: node.encode_to_vec(),
        inputs: vec![ctx.encode_child(exec.input())?],
        plan_name: None,
    };
    Ok(protobuf::PhysicalPlanNode {
        physical_plan_type: Some(
            protobuf::physical_plan_node::PhysicalPlanType::Extension(extension),
        ),
    })
}

fn encode_payload(
    exec: &BusinessUdfExec,
    encode_arg: impl Fn(&Arc<dyn PhysicalExpr>) -> Result<PhysicalExprNode>,
) -> Result<Vec<u8>> {
    let calls = exec
        .calls
        .iter()
        .map(|call| {
            Ok(WireCall {
                name: call.function.definition.name.clone(),
                sha256: call.function.definition.sha256.clone(),
                contract_sha256: call.function.contract_sha256.clone(),
                output_name: call.output_name.clone(),
                args: call.args.iter().map(&encode_arg).collect::<Result<_>>()?,
            })
        })
        .collect::<Result<_>>()?;
    let deferred = exec
        .deferred
        .as_ref()
        .map(|spec| {
            Ok::<_, datafusion::common::DataFusionError>(WireDeferredProjection {
                original_schema: encode_schema(protobuf::Schema::try_from(
                    spec.schema.as_ref(),
                )?),
                indices: spec.indices.iter().map(|&idx| idx as u32).collect(),
            })
        })
        .transpose()?;
    Ok(Operator { calls, deferred }.encode_to_vec())
}
