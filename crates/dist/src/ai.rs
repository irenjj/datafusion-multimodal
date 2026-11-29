// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_ai::llm::{LlmExec, MediaPlan, TaskKind};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
    from_proto::parse_physical_expr_with_converter,
    to_proto::serialize_physical_expr_with_converter,
};
use datafusion_proto::protobuf::PhysicalExprNode;
use prost::Message;

use crate::{ExtensionOperatorPolicy, NamedPhysicalExtensionCodec};

const VERSION: u32 = 2;

/// Versioned transport for [`LlmExec`]. The worker's [`TaskContext`] must
/// provide an [`LlmProviderRegistry`](datafusion_ai::llm::LlmProviderRegistry).
/// Vision plans also require a [`MediaResolver`](datafusion_ai::MediaResolver)
/// registered in the worker's session config.
/// Plans using this codec disallow speculation.
///
/// ```
/// use std::sync::Arc;
/// use datafusion_dist::{DistExtensionRegistry, LlmExecCodec};
///
/// let mut registry = DistExtensionRegistry::default();
/// registry.register(Arc::new(LlmExecCodec::new()))?;
/// # Ok::<(), datafusion::common::DataFusionError>(())
/// ```
#[derive(Debug, Default)]
pub struct LlmExecCodec;

impl LlmExecCodec {
    /// Create a codec for [`LlmExec`].
    pub fn new() -> Self {
        Self
    }
}

#[derive(Message)]
struct LlmExecPayload {
    #[prost(message, optional, tag = "1")]
    prompt: Option<PhysicalExprNode>,
    #[prost(string, tag = "2")]
    model: String,
    #[prost(string, tag = "3")]
    options_json: String,
    #[prost(string, tag = "4")]
    output_col: String,
    #[prost(uint32, tag = "5")]
    kind: u32,
    #[prost(message, optional, tag = "6")]
    media: Option<PhysicalExprNode>,
    #[prost(message, optional, tag = "7")]
    candidate: Option<PhysicalExprNode>,
}

impl NamedPhysicalExtensionCodec for LlmExecCodec {
    fn extension_name(&self) -> &str {
        "df.llm.exec"
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        node.is::<LlmExec>().then_some(ExtensionOperatorPolicy {
            map_only: true,
            speculation_allowed: false,
        })
    }

    fn try_encode(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        converter: &dyn PhysicalProtoConverterExtension,
        root_codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        let Some(node) = node.downcast_ref::<LlmExec>() else {
            return Ok(None);
        };
        let prompt =
            serialize_physical_expr_with_converter(node.prompt(), root_codec, converter)?;
        let kind = match node.task_kind() {
            TaskKind::Chat => 0,
            TaskKind::Embed => 1,
            TaskKind::Vision => 2,
            TaskKind::Rerank => 3,
        };
        let media = node
            .media()
            .map(|plan| {
                serialize_physical_expr_with_converter(plan.expr(), root_codec, converter)
            })
            .transpose()?;
        let candidate = node
            .candidate()
            .map(|expr| {
                serialize_physical_expr_with_converter(expr, root_codec, converter)
            })
            .transpose()?;
        let payload = LlmExecPayload {
            prompt: Some(prompt),
            model: node.model().to_owned(),
            options_json: node.options_json().to_owned(),
            output_col: node.output_col().to_owned(),
            kind,
            media,
            candidate,
        };
        Ok(Some((VERSION, payload.encode_to_vec())))
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
        root_codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !matches!(version, 1 | VERSION) {
            return plan_err!("Unsupported LlmExec schema version {version}");
        }
        let [input] = inputs else {
            return plan_err!("LlmExec requires exactly one input");
        };
        let payload = LlmExecPayload::decode(payload)
            .map_err(|error| plan_datafusion_err!("Invalid LlmExec protobuf: {error}"))?;
        if version == 1
            && (payload.kind != 0
                || payload.media.is_some()
                || payload.candidate.is_some())
        {
            return plan_err!(
                "LlmExec schema version 1 only supports Chat without media or candidate expressions"
            );
        }
        let prompt = payload.prompt.ok_or_else(|| {
            plan_datafusion_err!("LlmExec payload is missing its prompt")
        })?;
        let schema = input.schema();
        let decode_ctx = PhysicalPlanDecodeContext::new(ctx, root_codec);
        let prompt =
            parse_physical_expr_with_converter(&prompt, &schema, &decode_ctx, converter)?;
        let llm = if version == 1 {
            LlmExec::try_new_from_task_context(
                Arc::clone(input),
                prompt,
                payload.model,
                &payload.options_json,
                payload.output_col,
                ctx,
            )?
        } else {
            let kind = match payload.kind {
                0 => TaskKind::Chat,
                1 => TaskKind::Embed,
                2 => TaskKind::Vision,
                3 => TaskKind::Rerank,
                kind => return plan_err!("Unsupported LlmExec task kind {kind}"),
            };
            if kind == TaskKind::Rerank
                && payload.candidate.is_some() == payload.media.is_some()
            {
                return plan_err!(
                    "Unsupported LlmExec task kind 3 payload: Rerank requires exactly one of a text candidate or media expression"
                );
            }
            if let Some(candidate) = payload.candidate {
                if kind != TaskKind::Rerank {
                    return plan_err!("Only Rerank accepts a text candidate expression");
                }
                let candidate = parse_physical_expr_with_converter(
                    &candidate,
                    &schema,
                    &decode_ctx,
                    converter,
                )?;
                LlmExec::try_new_rerank_from_task_context(
                    Arc::clone(input),
                    prompt,
                    candidate,
                    payload.model,
                    &payload.options_json,
                    payload.output_col,
                    ctx,
                )?
            } else {
                let media = match (kind, payload.media) {
                    (TaskKind::Chat, Some(_)) => {
                        return plan_err!(
                            "Only vision inference accepts media for chat completions"
                        );
                    }
                    (_, Some(media)) => {
                        Some(MediaPlan::new(parse_physical_expr_with_converter(
                            &media,
                            &schema,
                            &decode_ctx,
                            converter,
                        )?))
                    }
                    (TaskKind::Vision, None) => {
                        return plan_err!("Vision requires a media expression");
                    }
                    (_, None) => None,
                };
                LlmExec::try_new_task_from_task_context(
                    Arc::clone(input),
                    prompt,
                    media,
                    kind,
                    payload.model,
                    &payload.options_json,
                    payload.output_col,
                    ctx,
                )?
            }
        };
        if llm.options_json() != payload.options_json {
            return plan_err!("LlmExec payload requires canonical options JSON");
        }
        Ok(Arc::new(llm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::DataFusionError;
    use datafusion::execution::runtime_env::RuntimeEnv;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::prelude::SessionConfig;
    use datafusion_ai::ObjectStoreMediaResolver;
    use datafusion_ai::llm::LlmProviderRegistry;
    use datafusion_proto::physical_plan::{
        DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter,
    };

    fn input() -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![
            Field::new("query", DataType::Utf8, true),
            Field::new("candidate", DataType::Utf8, true),
        ]))))
    }

    fn worker() -> TaskContext {
        TaskContext::default().with_session_config(
            SessionConfig::new()
                .with_extension(Arc::new(LlmProviderRegistry::default()))
                .with_extension(Arc::new(ObjectStoreMediaResolver::new(
                    RuntimeEnv::default().object_store_registry,
                ))),
        )
    }

    #[test]
    fn v2_round_trips_rerank_and_multimodal_embeddings() -> Result<()> {
        let worker = worker();
        let converter = DefaultPhysicalProtoConverter {};
        let root = DefaultPhysicalExtensionCodec {};
        let codec = LlmExecCodec::new();
        let input = input();
        for (kind, is_media, options, wire_kind) in [
            (TaskKind::Rerank, false, r#"{"on_error":"envelope"}"#, 3),
            (TaskKind::Rerank, true, r#"{"candidate_type":"media"}"#, 3),
            (TaskKind::Embed, true, r#"{"dimension":2}"#, 1),
        ] {
            let query = Arc::new(Column::new("query", 0));
            let candidate = Arc::new(Column::new("candidate", 1));
            let exec = if is_media {
                LlmExec::try_new_task_from_task_context(
                    Arc::clone(&input),
                    query,
                    Some(MediaPlan::new(candidate)),
                    kind,
                    "m".into(),
                    options,
                    "value".into(),
                    &worker,
                )?
            } else {
                LlmExec::try_new_rerank_from_task_context(
                    Arc::clone(&input),
                    query,
                    candidate,
                    "m".into(),
                    options,
                    "value".into(),
                    &worker,
                )?
            };
            let schema = exec.schema();
            let plan: Arc<dyn ExecutionPlan> = Arc::new(exec);
            let (version, payload) = codec.try_encode(&plan, &converter, &root)?.unwrap();
            assert_eq!(version, 2);
            let wire = LlmExecPayload::decode(payload.as_slice()).unwrap();
            assert_eq!(wire.kind, wire_kind);
            assert_eq!(wire.media.is_some(), is_media);
            assert_eq!(wire.candidate.is_some(), !is_media);
            let decoded = codec.try_decode(
                version,
                &payload,
                std::slice::from_ref(&input),
                &worker,
                &converter,
                &root,
            )?;
            assert_eq!(decoded.schema(), schema);
            let exec = decoded.downcast_ref::<LlmExec>().unwrap();
            assert_eq!(exec.task_kind(), kind);
            assert_eq!(exec.options_json(), options);
            assert_eq!(
                codec.try_encode(&decoded, &converter, &root)?,
                Some((version, payload))
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_missing_conflicting_and_legacy_candidate_fields() -> Result<()> {
        let worker = worker();
        let converter = DefaultPhysicalProtoConverter {};
        let root = DefaultPhysicalExtensionCodec {};
        let codec = LlmExecCodec::new();
        let input = input();
        let query: Arc<dyn PhysicalExpr> = Arc::new(Column::new("query", 0));
        let candidate: Arc<dyn PhysicalExpr> = Arc::new(Column::new("candidate", 1));
        let query = serialize_physical_expr_with_converter(&query, &root, &converter)?;
        let candidate =
            serialize_physical_expr_with_converter(&candidate, &root, &converter)?;
        for (version, kind, has_media, has_candidate) in [
            (2, 3, false, false),
            (2, 3, true, true),
            (1, 0, false, true),
            (2, 0, false, true),
        ] {
            let payload = LlmExecPayload {
                prompt: Some(query.clone()),
                model: "m".into(),
                options_json: "{}".into(),
                output_col: "value".into(),
                kind,
                media: has_media.then(|| candidate.clone()),
                candidate: has_candidate.then(|| candidate.clone()),
            };
            let error = codec
                .try_decode(
                    version,
                    &payload.encode_to_vec(),
                    std::slice::from_ref(&input),
                    &worker,
                    &converter,
                    &root,
                )
                .unwrap_err();
            assert!(matches!(error, DataFusionError::Plan(_)), "{error}");
            assert!(error.to_string().contains("candidate"), "{error}");
        }
        Ok(())
    }
}
