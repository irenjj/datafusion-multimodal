// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_lake::search::{
    SEARCH_PROTOCOL_NAME, SEARCH_PROTOCOL_VERSION, SearchCandidatesExec, SearchMergeExec,
    encode_search, rebuild_search,
};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf;
use prost::Message;

use crate::fingerprint::encode_schema;
use crate::{ExtensionOperatorPolicy, NamedPhysicalExtensionCodec};

#[derive(Debug)]
pub(super) struct LakeSearchCodec;

#[derive(Message)]
struct SearchPayload {
    #[prost(bytes, tag = "1")]
    search: Vec<u8>,
    #[prost(bytes, tag = "2")]
    schema: Vec<u8>,
}

impl NamedPhysicalExtensionCodec for LakeSearchCodec {
    fn extension_name(&self) -> &str {
        SEARCH_PROTOCOL_NAME
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        (node.downcast_delegate().is_none()
            && (node.is::<SearchCandidatesExec>() || node.is::<SearchMergeExec>()))
        .then_some(ExtensionOperatorPolicy {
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
        let Some(search) = encode_search(node.as_ref())? else {
            return Ok(None);
        };
        let schema = encode_schema(protobuf::Schema::try_from(node.schema().as_ref())?);
        Ok(Some((
            SEARCH_PROTOCOL_VERSION,
            SearchPayload { search, schema }.encode_to_vec(),
        )))
    }

    fn try_decode(
        &self,
        version: u32,
        bytes: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        _: &TaskContext,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if version != SEARCH_PROTOCOL_VERSION {
            return plan_err!("Unsupported Lake search protocol version {version}");
        }
        let payload = SearchPayload::decode(bytes)
            .map_err(|err| plan_datafusion_err!("Invalid Lake search plan: {err}"))?;
        let schema = protobuf::Schema::decode(payload.schema.as_slice())
            .map_err(|err| plan_datafusion_err!("Invalid Lake search schema: {err}"))?;
        rebuild_search(
            &payload.search,
            inputs,
            Arc::new(Schema::try_from(&schema)?),
        )
    }
}
