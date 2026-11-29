// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_plan::Partitioning;
use datafusion_proto::physical_plan::{
    DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter,
    PhysicalPlanDecodeContext,
    from_proto::{parse_physical_sort_exprs, parse_protobuf_partitioning},
    to_proto::{serialize_partitioning, serialize_physical_sort_exprs},
};
use datafusion_proto::protobuf;
use prost::Message;
use serde::{Deserialize, Serialize};

use crate::fingerprint::{encode_schema, plan_fingerprint};
use crate::shuffle::{ShuffleCompression, ShufflePartitioning, ShuffleWriteOptions};
use crate::{SinkOptions, StagePlan};

use super::input::InputMode;
use super::planner::validate_limits;
use super::{DagOptions, ExecutionDag};

/// Portable physical DAG templates, exchange properties, and split sink options.
/// Instantiate them with the planner-compatible runtime and codecs on each worker.
///
/// # Public Only for Internal Use:
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct DagPlan {
    pub(super) root_stage: usize,
    pub(super) options: Limits,
    pub(super) sink: SinkOptions,
    pub(super) stages: Vec<WireStage>,
}

impl DagPlan {
    /// Capture a lowered DAG without its process-local extension registry.
    pub fn try_new(dag: &ExecutionDag, sink: SinkOptions) -> Result<Self> {
        let options = Limits::from(dag.options);
        let mut stages = Vec::with_capacity(dag.stages.len());
        for stage in &dag.stages {
            let inputs = stage
                .inputs
                .values()
                .map(|input| {
                    let partition_mapping = match input.mode {
                        InputMode::Buckets => ShuffleMapping::SameBucket,
                        InputMode::Winners => ShuffleMapping::SameTask,
                        InputMode::Broadcast => {
                            return Ok(WireInput::Broadcast {
                                source_stage: input.source.0,
                            });
                        }
                    };
                    Ok(WireInput::Shuffle {
                        source_stage: input.source.0,
                        partition_mapping,
                        partitioning: encode_partitioning(
                            input.properties.output_partitioning(),
                        )?,
                    })
                })
                .collect::<Result<_>>()?;
            let ordering = serialize_physical_sort_exprs(
                stage
                    .write_ordering
                    .iter()
                    .flat_map(|order| order.iter().cloned()),
                &DefaultPhysicalExtensionCodec {},
                &DefaultPhysicalProtoConverter {},
            )?;
            stages.push(WireStage {
                stage_id: stage.id.0,
                root_operator: stage.root_operator.clone(),
                task_count: stage.tasks,
                retryable: stage.retryable,
                inputs,
                plan_bytes: stage.plan_bytes.clone(),
                schema_bytes: encode_schema(protobuf::Schema::try_from(
                    stage.schema.as_ref(),
                )?),
                plan_fingerprint: stage.fingerprint.clone(),
                write_partitioning: WirePartitioning {
                    kind: ShufflePartitioning::try_from(&stage.write_partitioning)?,
                    partition_count: stage.write_partitioning.partition_count(),
                    proto: encode_partitioning(&stage.write_partitioning)?,
                },
                write_ordering: ordering.iter().map(Message::encode_to_vec).collect(),
            });
        }
        let root_stage = stages
            .len()
            .checked_sub(1)
            .ok_or_else(|| plan_datafusion_err!("DAG has no final stage"))?;
        let plan = Self {
            root_stage,
            options,
            sink,
            stages,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// The final stage ID, also the final Parquet publication.
    pub fn root_stage(&self) -> usize {
        self.root_stage
    }

    /// Target partition count passed to the worker runtime.
    pub fn workers(&self) -> usize {
        self.options.workers
    }

    /// Check DAG topology and transport limits before rebuilding a worker context.
    pub fn validate(&self) -> Result<()> {
        validate_limits(self.options.into())?;
        if self.stages.len().checked_sub(1) != Some(self.root_stage) {
            return plan_err!("The DAG root must be the last stage");
        }

        // Every stage must be reachable from the root. Together with strict
        // dependency order this also rules out cycles and dangling stage IDs.
        let mut reachable = vec![false; self.stages.len()];
        reachable[self.root_stage] = true;
        for (id, stage) in self.stages.iter().enumerate().rev() {
            if id != stage.stage_id
                || !reachable[id]
                || stage.task_count == 0
                || stage.plan_bytes.is_empty()
                || stage.root_operator.is_empty()
                || stage.write_partitioning.partition_count == 0
            {
                return plan_err!("Invalid DAG stage inventory at stage {id}");
            }
            if (!stage.retryable || id == self.root_stage)
                && (stage.write_partitioning.kind != ShufflePartitioning::Gather
                    || stage.write_partitioning.partition_count != 1)
            {
                return plan_err!(
                    "DAG checkpoint stage {id} must gather into one bucket"
                );
            }
            let mut previous = None;
            for input in &stage.inputs {
                let source = input.source();
                if source >= id || previous.is_some_and(|previous| source <= previous) {
                    return plan_err!("Invalid DAG dependency {source} of stage {id}");
                }
                reachable[source] = true;
                previous = Some(source);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireStage {
    pub(super) stage_id: usize,
    pub(super) root_operator: String,
    pub(super) task_count: usize,
    pub(super) retryable: bool,
    pub(super) inputs: Vec<WireInput>,
    pub(super) plan_bytes: Vec<u8>,
    pub(super) schema_bytes: Vec<u8>,
    pub(super) plan_fingerprint: String,
    pub(super) write_partitioning: WirePartitioning,
    pub(super) write_ordering: Vec<Vec<u8>>,
}

impl WireStage {
    pub(super) fn schema(&self) -> Result<SchemaRef> {
        let proto = decode_proto::<protobuf::Schema>(&self.schema_bytes, "stage schema")?;
        let schema = Arc::new(Schema::try_from(&proto)?);
        if plan_fingerprint(&self.plan_bytes, &schema)? != self.plan_fingerprint {
            return plan_err!(
                "Plan fingerprint does not match DAG stage {}",
                self.stage_id
            );
        }
        Ok(schema)
    }

    pub(super) fn parquet_plan(&self, schema: SchemaRef) -> StagePlan {
        StagePlan {
            stage_id: self.stage_id as u64,
            plan_bytes: self.plan_bytes.clone(),
            output_schema: schema,
            plan_fingerprint: self.plan_fingerprint.clone(),
        }
    }

    pub(super) fn ordering(
        &self,
        ctx: &PhysicalPlanDecodeContext<'_>,
        schema: &Schema,
    ) -> Result<Option<LexOrdering>> {
        let wire = self
            .write_ordering
            .iter()
            .map(|bytes| {
                decode_proto::<protobuf::PhysicalSortExprNode>(bytes, "ordering")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(LexOrdering::new(parse_physical_sort_exprs(
            &wire,
            ctx,
            schema,
            &DefaultPhysicalProtoConverter {},
        )?))
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum WireInput {
    Shuffle {
        source_stage: usize,
        partition_mapping: ShuffleMapping,
        partitioning: Vec<u8>,
    },
    Broadcast {
        source_stage: usize,
    },
}

impl WireInput {
    pub(super) fn source(&self) -> usize {
        match self {
            Self::Shuffle { source_stage, .. } | Self::Broadcast { source_stage } => {
                *source_stage
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ShuffleMapping {
    SameBucket,
    SameTask,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WirePartitioning {
    pub(super) kind: ShufflePartitioning,
    pub(super) partition_count: usize,
    proto: Vec<u8>,
}

impl WirePartitioning {
    pub(super) fn decode(
        &self,
        ctx: &PhysicalPlanDecodeContext<'_>,
        schema: &Schema,
    ) -> Result<Partitioning> {
        let partitioning = decode_partitioning(&self.proto, ctx, schema)?;
        if partitioning.partition_count() != self.partition_count
            || ShufflePartitioning::try_from(&partitioning)? != self.kind
        {
            return plan_err!("DAG write partitioning differs from its declaration");
        }
        Ok(partitioning)
    }
}

fn encode_partitioning(partitioning: &Partitioning) -> Result<Vec<u8>> {
    Ok(serialize_partitioning(
        partitioning,
        &DefaultPhysicalExtensionCodec {},
        &DefaultPhysicalProtoConverter {},
    )?
    .encode_to_vec())
}

pub(super) fn decode_partitioning(
    bytes: &[u8],
    ctx: &PhysicalPlanDecodeContext<'_>,
    schema: &Schema,
) -> Result<Partitioning> {
    let proto = decode_proto::<protobuf::Partitioning>(bytes, "partitioning")?;
    parse_protobuf_partitioning(
        Some(&proto),
        ctx,
        schema,
        &DefaultPhysicalProtoConverter {},
    )?
    .ok_or_else(|| plan_datafusion_err!("DAG partitioning is missing"))
}

pub(super) fn decode_proto<M: Message + Default>(bytes: &[u8], kind: &str) -> Result<M> {
    M::decode(bytes).map_err(|error| plan_datafusion_err!("Invalid DAG {kind}: {error}"))
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Limits {
    pub(super) workers: usize,
    pub(super) read_concurrency: usize,
    pub(super) max_attempts: u32,
    buffer_bytes: usize,
    max_put_bytes: u64,
    // Omit the default so existing job bytes and fingerprints remain stable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_segment_bytes: Option<u64>,
    compression: IpcCodec,
}

impl From<DagOptions> for Limits {
    fn from(options: DagOptions) -> Self {
        Self {
            workers: options.workers,
            read_concurrency: options.read_concurrency,
            max_attempts: options.max_attempts,
            buffer_bytes: options.write.buffer_bytes,
            max_put_bytes: options.write.max_put_bytes,
            max_segment_bytes: (options.write.max_segment_bytes
                != ShuffleWriteOptions::default().max_segment_bytes)
                .then_some(options.write.max_segment_bytes),
            compression: match options.write.compression {
                ShuffleCompression::Uncompressed => IpcCodec::Uncompressed,
                ShuffleCompression::Lz4 => IpcCodec::Lz4,
                ShuffleCompression::Zstd => IpcCodec::Zstd,
            },
        }
    }
}

impl From<Limits> for DagOptions {
    fn from(limits: Limits) -> Self {
        Self {
            workers: limits.workers,
            read_concurrency: limits.read_concurrency,
            max_attempts: limits.max_attempts,
            write: ShuffleWriteOptions {
                buffer_bytes: limits.buffer_bytes,
                max_put_bytes: limits.max_put_bytes,
                max_segment_bytes: limits
                    .max_segment_bytes
                    .unwrap_or_else(|| ShuffleWriteOptions::default().max_segment_bytes),
                compression: match limits.compression {
                    IpcCodec::Uncompressed => ShuffleCompression::Uncompressed,
                    IpcCodec::Lz4 => ShuffleCompression::Lz4,
                    IpcCodec::Zstd => ShuffleCompression::Zstd,
                },
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum IpcCodec {
    Uncompressed,
    Lz4,
    Zstd,
}
