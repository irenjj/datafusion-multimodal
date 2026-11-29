// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, AsArray, ListBuilder, StringArray, StringBuilder};
use arrow::datatypes::Float32Type;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmBatchResponse, LlmExec,
    LlmMultimodalEmbedRequest, LlmProviderRegistry, LlmRequest, LlmRerankDocument,
    LlmRerankRequest, LlmResponse, LlmUsage, MediaPlan, TaskKind,
};
use datafusion_ai::{
    CheckpointableTarget, MediaRef, MediaResolver, ResolvedMedia,
    validate_checkpoint_target,
};
use datafusion_common::{DataFusionError, Result, exec_err};
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_plan::{ExecutionPlan, test::TestMemoryExec};
use futures::{StreamExt, TryStreamExt, poll};
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;

use super::{TEST_TIMEOUT, metric, task_context};

#[derive(Debug, Default)]
struct Resolver(Mutex<Vec<String>>);

#[async_trait]
impl MediaResolver for Resolver {
    async fn resolve(&self, media: &MediaRef, _: Option<u64>) -> Result<ResolvedMedia> {
        self.0.lock().unwrap().push(media.uri.clone());
        let item = media.uri.rsplit('/').next().unwrap();
        if item == "bad" {
            return exec_err!("fixture read failed");
        }
        Ok(ResolvedMedia {
            bytes: item.as_bytes().to_vec().into(),
            mime: None,
            etag: None,
        })
    }
}

#[derive(Debug, Default)]
struct Backend {
    embeddings: Mutex<Vec<LlmMultimodalEmbedRequest>>,
    reranks: Mutex<Vec<LlmRerankRequest>>,
}

#[async_trait]
impl LlmBackend for Backend {
    fn max_batch_size_for(&self, kind: TaskKind) -> Option<usize> {
        (kind == TaskKind::Rerank).then_some(2)
    }

    async fn generate(
        &self,
        _: LlmRequest,
        _: CancellationToken,
    ) -> Result<LlmResponse, LlmBackendError> {
        panic!("unexpected completion")
    }

    async fn embed_multimodal(
        &self,
        request: LlmMultimodalEmbedRequest,
        _: CancellationToken,
    ) -> Result<LlmBatchResponse<Vec<f32>>, LlmBackendError> {
        let mut outputs: Vec<_> = request
            .inputs
            .iter()
            .map(|input| {
                Ok(vec![
                    input.text.as_ref().map_or(0.0, |text| text.len() as f32),
                    input.media.len() as f32,
                ])
            })
            .collect();
        match request.model.as_str() {
            "wrong-dimension" => outputs[0] = Ok(vec![1.0]),
            "wrong-count" => {
                outputs.pop();
            }
            _ => {}
        }
        self.embeddings.lock().unwrap().push(request);
        Ok(LlmBatchResponse {
            outputs,
            usage: None,
        })
    }

    async fn rerank(
        &self,
        request: LlmRerankRequest,
        _: CancellationToken,
    ) -> Result<LlmBatchResponse<f32>, LlmBackendError> {
        let outputs = request
            .documents
            .iter()
            .map(|doc| {
                let score = match doc {
                    LlmRerankDocument::Text(text) => {
                        (request.query.len() * 10 + text.len()) as f32
                    }
                    LlmRerankDocument::Media(images)
                        if images[0].bytes.as_ref() == b"nan" =>
                    {
                        f32::NAN
                    }
                    LlmRerankDocument::Media(images) => {
                        images.iter().map(|image| image.bytes.len() as f32).sum()
                    }
                };
                Ok(score)
            })
            .collect();
        let mut observed = self.reranks.lock().unwrap();
        let retry = request.model == "retry"
            && !observed.iter().any(|prior| prior.query == request.query);
        observed.push(request);
        if retry {
            return Err(LlmBackendError::Transient {
                status: None,
                message: "fixture transient failure".into(),
            });
        }
        Ok(LlmBatchResponse {
            outputs,
            usage: Some(LlmUsage {
                input_tokens: 3,
                output_tokens: 0,
            }),
        })
    }
}

fn input(text: &[Option<&str>], second: ArrayRef) -> Result<Arc<dyn ExecutionPlan>> {
    let batch = RecordBatch::try_from_iter([
        (
            "text",
            Arc::new(StringArray::from(text.to_vec())) as ArrayRef,
        ),
        ("second", second),
    ])?;
    let schema = batch.schema();
    Ok(TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?)
}

#[derive(Debug)]
struct BlockingBackend(mpsc::UnboundedSender<(CancellationToken, oneshot::Sender<()>)>);

impl BlockingBackend {
    async fn wait_for_reply(&self, cancel: CancellationToken) {
        let (reply, wait) = oneshot::channel();
        self.0.send((cancel, reply)).unwrap();
        wait.await.unwrap();
    }
}

#[async_trait]
impl LlmBackend for BlockingBackend {
    async fn generate(
        &self,
        _: LlmRequest,
        _: CancellationToken,
    ) -> Result<LlmResponse, LlmBackendError> {
        panic!("unexpected completion")
    }

    async fn embed_multimodal(
        &self,
        _: LlmMultimodalEmbedRequest,
        cancel: CancellationToken,
    ) -> Result<LlmBatchResponse<Vec<f32>>, LlmBackendError> {
        self.wait_for_reply(cancel).await;
        Ok(LlmBatchResponse {
            outputs: vec![Ok(vec![1.0, 2.0])],
            usage: None,
        })
    }

    async fn rerank(
        &self,
        _: LlmRerankRequest,
        cancel: CancellationToken,
    ) -> Result<LlmBatchResponse<f32>, LlmBackendError> {
        self.wait_for_reply(cancel).await;
        Ok(LlmBatchResponse {
            outputs: vec![Ok(0.5)],
            usage: None,
        })
    }
}

#[tokio::test]
async fn dropping_grouped_stream_cancels_and_releases_both_limits() -> Result<()> {
    for (kind, options) in [
        (
            TaskKind::Rerank,
            r#"{"provider":"blocking","inflight_limit":1,"candidate_type":"media"}"#,
        ),
        (
            TaskKind::Embed,
            r#"{"provider":"blocking","inflight_limit":1,"dimension":2}"#,
        ),
    ] {
        timeout(TEST_TIMEOUT, async {
            let (send, mut attempts) = mpsc::unbounded_channel();
            let registry = LlmProviderRegistry::default();
            registry.register_with_limit(
                "blocking",
                Arc::new(BlockingBackend(send)),
                1,
            )?;
            let ctx = task_context(&registry);
            let input = input(
                &[Some("q")],
                Arc::new(StringArray::from(vec!["memory://test/image"])),
            )?;
            let media = MediaPlan::new(Arc::new(Column::new("second", 1)))
                .with_resolver(Arc::new(Resolver::default()));
            let exec = LlmExec::try_new_task_with_registry(
                input,
                Arc::new(Column::new("text", 0)),
                Some(media),
                kind,
                "m".into(),
                options,
                "output".into(),
                &registry,
            )?;

            let mut stream = exec.execute(0, Arc::clone(&ctx))?;
            assert!(poll!(stream.next()).is_pending());
            let (cancel, mut reply) = attempts.recv().await.unwrap();
            assert_eq!(registry.available_permits("blocking"), Some(0));
            assert!(!cancel.is_cancelled());
            drop(stream);
            reply.closed().await;
            assert!(cancel.is_cancelled());
            assert_eq!(registry.available_permits("blocking"), Some(1));
            assert_eq!(metric(&exec, "cancelled_requests"), 1);

            // A second execution of the same operator must acquire its original slot.
            let mut stream = exec.execute(0, ctx)?;
            assert!(poll!(stream.next()).is_pending());
            let (_, reply) = attempts.recv().await.unwrap();
            reply.send(()).unwrap();
            let batches = stream.try_collect::<Vec<_>>().await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
            assert_eq!(registry.available_permits("blocking"), Some(1));
            assert_eq!(metric(&exec, "cancelled_requests"), 1);
            Ok::<_, DataFusionError>(())
        })
        .await
        .unwrap_or_else(|_| {
            panic!("{kind:?} did not cancel and release both limits in time")
        })?;
    }
    Ok(())
}

#[tokio::test]
async fn multimodal_embedding_keeps_pure_images_and_validates_row_results() -> Result<()>
{
    let backend = Arc::new(Backend::default());
    let registry = LlmProviderRegistry::default();
    registry.register("fixture", backend.clone())?;
    let resolver = Arc::new(Resolver::default());
    let mut images = ListBuilder::new(StringBuilder::new());
    images.append_value([Some("memory://test/img")]);
    images.append_null();
    images.append_value([Some("memory://test/second"), Some("memory://test/third")]);
    let input = input(&[Some("a"), None, None], Arc::new(images.finish()))?;
    for (model, expected_codes, expected_values) in [
        (
            "m",
            [None, None, None],
            [Some(vec![1.0, 1.0]), None, Some(vec![0.0, 2.0])],
        ),
        (
            "wrong-dimension",
            [Some("SCHEMA_MISMATCH"), None, None],
            [None, None, Some(vec![0.0, 2.0])],
        ),
        (
            "wrong-count",
            [Some("SCHEMA_MISMATCH"), None, Some("SCHEMA_MISMATCH")],
            [None, None, None],
        ),
    ] {
        let exec = LlmExec::try_new_task_with_registry(
            Arc::clone(&input),
            Arc::new(Column::new("text", 0)),
            Some(
                MediaPlan::new(Arc::new(Column::new("second", 1)))
                    .with_resolver(resolver.clone()),
            ),
            TaskKind::Embed,
            model.into(),
            r#"{"dimension":2,"batch_size":3,"provider":"fixture","on_error":"envelope"}"#,
            "embedding".into(),
            &registry,
        )?;
        let batches: Vec<_> = exec
            .execute(0, task_context(&registry))?
            .try_collect()
            .await?;
        let envelope = batches[0].column(2).as_struct();
        assert_eq!(
            envelope
                .column(1)
                .as_string::<i32>()
                .iter()
                .collect::<Vec<_>>(),
            expected_codes
        );
        let vectors: Vec<_> = envelope
            .column(0)
            .as_fixed_size_list()
            .iter()
            .map(|value| {
                value.map(|value| value.as_primitive::<Float32Type>().values().to_vec())
            })
            .collect();
        assert_eq!(vectors, expected_values);
        assert_eq!(metric(&exec, "llm_requests"), 1);
        assert_eq!(metric(&exec, "llm_retries"), 0);
    }
    let observed = backend.embeddings.lock().unwrap();
    assert_eq!(observed.len(), 3);
    for request in observed.iter() {
        assert_eq!(request.inputs.len(), 2);
        assert_eq!(request.inputs[0].text.as_deref(), Some("a"));
        assert_eq!(request.inputs[1].text, None);
        assert_eq!(request.inputs[1].media[0].bytes.as_ref(), b"second");
        assert_eq!(request.inputs[1].media[1].bytes.as_ref(), b"third");
    }
    assert_eq!(resolver.0.lock().unwrap().len(), 9);
    Ok(())
}

#[tokio::test]
async fn rerank_groups_interleaved_queries_with_batch_caps_and_retries() -> Result<()> {
    let backend = Arc::new(Backend::default());
    let registry = LlmProviderRegistry::default();
    registry.register_with_limit("fixture", backend.clone(), 1)?;
    let input = input(
        &[Some("A"), Some("BB"), Some("A"), Some("BB")],
        Arc::new(StringArray::from(vec!["1", "22", "333", "4444"])),
    )?;
    let exec = LlmExec::try_new_rerank_with_registry(
        input,
        Arc::new(Column::new("text", 0)),
        Arc::new(Column::new("second", 1)),
        "retry".into(),
        r#"{"batch_size":4,"provider":"fixture","max_retries":1}"#,
        "score".into(),
        &registry,
    )?;
    let output: Vec<_> = exec
        .execute(0, task_context(&registry))?
        .try_collect()
        .await?;
    let scores: Vec<_> = output
        .iter()
        .flat_map(|batch| batch.column(2).as_primitive::<Float32Type>().iter())
        .collect();
    assert_eq!(scores, [Some(11.0), Some(22.0), Some(13.0), Some(24.0)]);
    let observed = backend.reranks.lock().unwrap();
    assert_eq!(observed.len(), 4);
    for request in observed.iter() {
        let expected = if request.query == "A" {
            ["1", "333"]
        } else {
            assert_eq!(request.query, "BB");
            ["22", "4444"]
        };
        let docs: Vec<_> = request
            .documents
            .iter()
            .map(|doc| match doc {
                LlmRerankDocument::Text(text) => text.as_str(),
                _ => panic!("expected a text document"),
            })
            .collect();
        assert_eq!(docs, expected);
    }
    for (name, expected) in [
        ("llm_requests", 4),
        ("llm_requests::fixture", 4),
        ("llm_retries", 2),
        ("submitted_prompts", 4),
        ("input_tokens::fixture", 6),
    ] {
        assert_eq!(metric(&exec, name), expected, "{name}");
    }
    assert_eq!(registry.available_permits("fixture"), Some(1));
    Ok(())
}

#[tokio::test]
async fn rerank_isolates_media_and_nonfinite_score_errors() -> Result<()> {
    let backend = Arc::new(Backend::default());
    let registry = LlmProviderRegistry::default();
    registry.register("fixture", backend.clone())?;
    let resolver = Arc::new(Resolver::default());
    let input = input(
        &[Some("q"), Some("q"), Some("q"), Some("q"), None, Some("q")],
        Arc::new(StringArray::from(vec![
            Some("memory://test/first"),
            Some("memory://test/bad"),
            Some("memory://test/nan"),
            Some("memory://test/end"),
            Some("memory://test/unread"),
            None,
        ])),
    )?;
    let opts = r#"{"provider":"fixture","candidate_type":"media","batch_size":4,"on_error":"envelope"}"#;
    let media = MediaPlan::new(Arc::new(Column::new("second", 1)));
    for (kind, options) in [
        (TaskKind::Embed, r#"{"dimension":2}"#),
        (TaskKind::Rerank, opts),
    ] {
        let err = LlmExec::try_new_task_from_task_context(
            Arc::clone(&input),
            Arc::new(Column::new("text", 0)),
            Some(media.clone()),
            kind,
            "m".into(),
            options,
            "value".into(),
            &task_context(&registry),
        )
        .unwrap_err();
        assert!(
            matches!(err, DataFusionError::Plan(message) if message.contains("media resolver"))
        );
    }
    let exec = LlmExec::try_new_task_with_registry(
        input,
        Arc::new(Column::new("text", 0)),
        Some(media.with_resolver(resolver.clone())),
        TaskKind::Rerank,
        "m".into(),
        opts,
        "score".into(),
        &registry,
    )?;
    assert!(exec.ai_output_columns()[0].is_error_envelope);
    validate_checkpoint_target(&exec, exec.schema().as_ref())?;
    let output: Vec<_> = exec
        .execute(0, Arc::new(TaskContext::default()))?
        .try_collect()
        .await?;
    let envelope = output[0].column(2).as_struct();
    assert_eq!(
        envelope
            .column(0)
            .as_primitive::<Float32Type>()
            .iter()
            .collect::<Vec<_>>(),
        [Some(5.0), None, None, Some(3.0), None, None]
    );
    assert_eq!(
        envelope
            .column(1)
            .as_string::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [
            None,
            Some("PERMANENT_HTTP"),
            Some("SCHEMA_MISMATCH"),
            None,
            None,
            None
        ]
    );
    assert_eq!(
        envelope.column(3).as_boolean().iter().collect::<Vec<_>>(),
        [None, Some(false), Some(false), None, None, None]
    );
    let mut reads = resolver.0.lock().unwrap().clone();
    reads.sort();
    assert_eq!(
        reads,
        [
            "memory://test/bad",
            "memory://test/end",
            "memory://test/first",
            "memory://test/nan"
        ]
    );
    assert_eq!(metric(&exec, "failed_rows"), 2);
    assert_eq!(metric(&exec, "submitted_prompts"), 3);
    Ok(())
}
