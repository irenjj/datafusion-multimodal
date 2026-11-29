// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::datasource::{
    physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder},
    source::DataSourceExec,
};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_lake::dist::{
    bind_split, decode_split, encode_scan, encode_splits, rebuild_scan,
};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::{self, physical_plan_node::PhysicalPlanType};
use prost::Message;

use crate::{
    ExtensionOperatorPolicy, NamedPhysicalExtensionCodec, codec::VersionedExtensionNode,
    fingerprint::encode_schema,
};

const NAME: &str = "df.dist.dag_lake_scan";

#[derive(Message)]
struct LakeScan {
    #[prost(bytes, tag = "1")]
    template: Vec<u8>,
    #[prost(bytes, tag = "2")]
    schema: Vec<u8>,
    #[prost(message, repeated, tag = "3")]
    groups: Vec<LakeGroup>,
}

#[derive(Message)]
struct LakeGroup {
    #[prost(bytes, repeated, tag = "1")]
    splits: Vec<Vec<u8>>,
}

fn config(plan: &dyn ExecutionPlan) -> Option<&FileScanConfig> {
    plan.downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref::<FileScanConfig>()
}

pub(super) fn encode(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<protobuf::PhysicalPlanNode>> {
    let Some(config) = config(plan.as_ref()) else {
        return Ok(None);
    };
    let Some(template) = encode_scan(config)? else {
        return Ok(None);
    };
    // The map-only Lake codec omits assignments. DAG templates preserve the
    // planner's complete partition layout, including empty groups.
    let mut splits = encode_splits(config)?.into_iter();
    let groups = config
        .file_groups
        .iter()
        .map(|group| LakeGroup {
            splits: splits.by_ref().take(group.len()).collect(),
        })
        .collect();
    let payload = LakeScan {
        template,
        schema: encode_schema(protobuf::Schema::try_from(plan.schema().as_ref())?),
        groups,
    };
    let extension = VersionedExtensionNode {
        extension_name: NAME.into(),
        schema_version: 1,
        payload: payload.encode_to_vec(),
    };
    Ok(Some(protobuf::PhysicalPlanNode {
        physical_plan_type: Some(PhysicalPlanType::Extension(
            protobuf::PhysicalExtensionNode {
                node: extension.encode_to_vec(),
                inputs: vec![],
                plan_name: None,
            },
        )),
    }))
}

#[derive(Debug)]
pub(super) struct DagLakeScanCodec;

impl NamedPhysicalExtensionCodec for DagLakeScanCodec {
    fn extension_name(&self) -> &str {
        NAME
    }

    fn operator_policy(&self, _: &dyn ExecutionPlan) -> Option<ExtensionOperatorPolicy> {
        // The existing Lake codec owns the planner policy for DataSourceExec.
        None
    }

    fn try_encode(
        &self,
        _: &Arc<dyn ExecutionPlan>,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        // The DAG converter selects this format independently of the map-only codec.
        Ok(None)
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if version != 1 || !inputs.is_empty() {
            return plan_err!("DAG Lake scan requires version 1 and no inputs");
        }
        let payload = LakeScan::decode(payload)
            .map_err(|error| plan_datafusion_err!("Invalid DAG Lake scan: {error}"))?;
        let schema =
            protobuf::Schema::decode(payload.schema.as_slice()).map_err(|error| {
                plan_datafusion_err!("Invalid DAG Lake scan schema: {error}")
            })?;
        let plan =
            rebuild_scan(&payload.template, Arc::new(Schema::try_from(&schema)?), ctx)?;
        let config = config(plan.as_ref()).ok_or_else(|| {
            plan_datafusion_err!("DAG Lake scan codec did not reconstruct a file scan")
        })?;
        let mut groups = Vec::with_capacity(payload.groups.len());
        for group in payload.groups {
            let mut files = Vec::with_capacity(group.splits.len());
            for split in group.splits {
                let file = decode_split(&split)?;
                // Bind once to validate the split against the pinned scan
                // template. The grouped scan itself opens only the assigned files.
                bind_split(config, file.clone())?;
                files.push(file);
            }
            groups.push(FileGroup::new(files));
        }
        let config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(groups)
            .build();
        Ok(DataSourceExec::from_data_source(config))
    }
}
