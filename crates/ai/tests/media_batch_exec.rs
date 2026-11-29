// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(feature = "runtime")]

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryBuilder, Int32Array, ListArray, ListBuilder,
    StringArray, StructArray, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Int32Type, Schema};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmBatchResponse, LlmExec,
    LlmMultimodalEmbedRequest, LlmProviderRegistry, LlmRequest, LlmRerankDocument,
    LlmRerankRequest, LlmResponse, MediaPlan, TaskKind,
};
use datafusion_ai::{MediaRef, MediaRefType, MediaResolver, ObjectStoreMediaResolver};
use datafusion_common::{DataFusionError, Result};
use datafusion_execution::TaskContext;
use datafusion_execution::object_store::ObjectStoreRegistry;
use datafusion_execution::runtime_env::RuntimeEnv;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_plan::{ExecutionPlan, test::TestMemoryExec};
use futures::{TryStreamExt, stream::BoxStream};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult,
};
use url::Url;

#[cfg(all(unix, feature = "session"))]
#[path = "media_batch_exec/ipc.rs"]
mod ipc;

const JPEG: &[u8] = include_bytes!("fixtures/vision.jpeg");
const PNG: &[u8] = include_bytes!("llm/fixtures/downsample-96x48.png");
const ROUTE: &str = "memory://media-batch";

#[derive(Debug, Default)]
struct CountingStore {
    inner: InMemory,
    reads: Mutex<Vec<(Path, Option<Range<u64>>)>>,
    #[cfg(feature = "session")]
    gate: Option<session::ReadGate>,
}

impl CountingStore {
    fn take_reads(&self) -> Vec<(Path, Option<Range<u64>>)> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CountingStore")
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn get_opts(
        &self,
        path: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let range = match &options.range {
            Some(GetRange::Bounded(range)) => Some(range.clone()),
            None if options.head => None,
            _ => panic!("expected a bounded GET or HEAD"),
        };
        self.reads.lock().unwrap().push((path.clone(), range));
        #[cfg(feature = "session")]
        if let Some(gate) = &self.gate {
            gate.block_first_get().await;
        }
        self.inner.get_opts(path, options).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn resolver(store: &Arc<CountingStore>) -> Arc<ObjectStoreMediaResolver> {
    let runtime = RuntimeEnv::default();
    runtime.register_object_store(&ROUTE.parse().unwrap(), store.clone());
    Arc::new(ObjectStoreMediaResolver::new(runtime.object_store_registry))
}

fn reference(path: &str, range: Range<u64>) -> MediaRef {
    MediaRef {
        uri: format!("{ROUTE}/{path}"),
        byte_offset: Some(range.start),
        byte_len: Some(range.end - range.start),
        etag: None,
        mime: None,
    }
}

fn image_lists(rows: &[Vec<MediaRef>]) -> Result<ArrayRef> {
    let item = Arc::new(MediaRefType::field("item", false)?);
    let DataType::Struct(fields) = item.data_type() else {
        unreachable!()
    };
    let refs = rows.iter().flatten();
    let values = StructArray::try_new(
        fields.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(refs.clone().map(|r| &r.uri))),
            Arc::new(UInt64Array::from_iter(refs.clone().map(|r| r.byte_offset))),
            Arc::new(UInt64Array::from_iter(refs.clone().map(|r| r.byte_len))),
            Arc::new(StringArray::from_iter(
                refs.clone().map(|r| r.etag.as_deref()),
            )),
            Arc::new(StringArray::from_iter(refs.map(|r| r.mime.as_deref()))),
        ],
        None,
    )?;
    let offsets = OffsetBuffer::from_lengths(rows.iter().map(Vec::len));
    Ok(Arc::new(ListArray::try_new(
        item,
        offsets,
        Arc::new(values),
        None,
    )?))
}

fn binary_lists(rows: &[&[&[u8]]]) -> ArrayRef {
    let mut images = ListBuilder::new(BinaryBuilder::new());
    for row in rows {
        images.append_value(row.iter().copied().map(Some));
    }
    Arc::new(images.finish())
}

fn input_batch(prompts: &[&str], images: ArrayRef) -> Result<RecordBatch> {
    let ids = Int32Array::from_iter_values(0..i32::try_from(prompts.len()).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("images", images.data_type().clone(), false),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids),
            Arc::new(StringArray::from_iter_values(prompts)),
            images,
        ],
    )?)
}

#[derive(Debug, Default)]
struct RecordingBackend {
    vision: Mutex<Vec<LlmRequest>>,
    embeds: Mutex<Vec<LlmMultimodalEmbedRequest>>,
    reranks: Mutex<Vec<LlmRerankRequest>>,
}

#[async_trait]
impl LlmBackend for RecordingBackend {
    async fn generate(
        &self,
        request: LlmRequest,
        _: CancellationToken,
    ) -> Result<LlmResponse, LlmBackendError> {
        let outputs = request.prompts.iter().cloned().map(Some).collect();
        self.vision.lock().unwrap().push(request);
        Ok(LlmResponse {
            outputs,
            usage: None,
        })
    }

    async fn embed_multimodal(
        &self,
        request: LlmMultimodalEmbedRequest,
        _: CancellationToken,
    ) -> Result<LlmBatchResponse<Vec<f32>>, LlmBackendError> {
        let outputs = request
            .inputs
            .iter()
            .map(|input| {
                Ok(vec![
                    input.text.as_ref().map_or(0, String::len) as f32,
                    input.media.len() as f32,
                ])
            })
            .collect();
        self.embeds.lock().unwrap().push(request);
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
            .map(|doc| match doc {
                LlmRerankDocument::Media(images) => Ok(images.len() as f32),
                LlmRerankDocument::Text(_) => panic!("expected only media documents"),
            })
            .collect();
        self.reranks.lock().unwrap().push(request);
        Ok(LlmBatchResponse {
            outputs,
            usage: None,
        })
    }
}

fn exec(
    kind: TaskKind,
    batch: RecordBatch,
    backend: Arc<RecordingBackend>,
    resolver: Option<Arc<dyn MediaResolver>>,
    opts: &str,
) -> Result<LlmExec> {
    let registry = LlmProviderRegistry::default();
    registry.register("recording", backend)?;
    let mut media = MediaPlan::new(Arc::new(Column::new("images", 2)));
    if let Some(resolver) = resolver {
        media = media.with_resolver(resolver);
    }
    let schema = batch.schema();
    LlmExec::try_new_task_with_registry(
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?,
        Arc::new(Column::new("prompt", 1)),
        Some(media),
        kind,
        "model".into(),
        opts,
        "result".into(),
        &registry,
    )
}

async fn collect(exec: &LlmExec) -> Result<Vec<RecordBatch>> {
    exec.execute(0, Arc::new(TaskContext::default()))?
        .try_collect()
        .await
}

fn errors(batches: &[RecordBatch]) -> Vec<(i32, Option<String>)> {
    let mut errors: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            let ids = batch.column(0).as_primitive::<Int32Type>();
            let output = batch.column(3).as_struct();
            let messages = output.column(2).as_string::<i32>();
            ids.values()
                .iter()
                .copied()
                .zip(messages.iter().map(|message| message.map(str::to_owned)))
        })
        .collect();
    errors.sort_by_key(|&(id, _)| id);
    errors
}

#[tokio::test]
async fn coalescing_respects_object_path_gap_and_span() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let first = Path::from("first/asset");
    let second = Path::from("second/asset");
    let other = Path::from("first/other");
    for (path, payload) in [
        (&first, "0123456789"),
        (&second, "abcdefghij"),
        (&other, "ABCDEFGHIJ"),
    ] {
        store
            .put(path, Bytes::from_static(payload.as_bytes()).into())
            .await?;
    }
    let runtime = RuntimeEnv::default();
    runtime.register_object_store(&ROUTE.parse().unwrap(), store.clone());
    let resolver = ObjectStoreMediaResolver::new(runtime.object_store_registry)
        .with_coalesce_limits(1, 4);
    let refs = [
        reference("first/asset", 0..2),
        reference("first/%61sset", 2..4),
        reference("first/asset", 4..6),
        reference("first/asset", 8..10),
        reference("second/asset", 2..4),
        reference("first/other", 2..4),
    ];
    let resolved = resolver.resolve_batch(&refs, Some(2)).await?;
    for (media, expected) in resolved.iter().zip(["01", "23", "45", "89", "cd", "CD"]) {
        assert_eq!(media.bytes, expected);
    }
    let reads = store.take_reads();
    assert_eq!(reads.len(), 5);
    for read in [
        (first.clone(), Some(0..4)),
        (first.clone(), Some(4..6)),
        (first, Some(8..10)),
        (second, Some(2..4)),
        (other, Some(2..4)),
    ] {
        assert!(reads.contains(&read), "{reads:?}");
    }
    Ok(())
}

#[tokio::test]
async fn colliding_route_and_path_never_mix_distinct_stores() -> Result<()> {
    #[derive(Debug)]
    struct SplitRegistry {
        first: Arc<CountingStore>,
        second: Arc<CountingStore>,
    }

    impl ObjectStoreRegistry for SplitRegistry {
        fn register_store(
            &self,
            _: &Url,
            _: Arc<dyn ObjectStore>,
        ) -> Option<Arc<dyn ObjectStore>> {
            panic!("unexpected registration");
        }

        fn get_store(&self, url: &Url) -> Result<Arc<dyn ObjectStore>> {
            match url.path() {
                "/prefix/asset" => Ok(self.first.clone()),
                "/prefix/%61sset" => Ok(self.second.clone()),
                path => panic!("unexpected lookup for {path}"),
            }
        }
    }

    let first = Arc::new(CountingStore::default());
    let second = Arc::new(CountingStore::default());
    let path = Path::from("prefix/asset");
    first.put(&path, Bytes::from_static(b"aaaa").into()).await?;
    second
        .put(&path, Bytes::from_static(b"bbbb").into())
        .await?;
    let resolver = ObjectStoreMediaResolver::new(Arc::new(SplitRegistry {
        first: first.clone(),
        second: second.clone(),
    }));
    let refs = [
        reference("prefix/asset", 0..2),
        reference("prefix/%61sset", 2..4),
    ];
    let resolved = resolver.resolve_batch(&refs, Some(2)).await?;
    assert_eq!(resolved[0].bytes, "aa");
    assert_eq!(resolved[1].bytes, "bb");
    assert_eq!(
        first.take_reads(),
        [(path.clone(), None), (path.clone(), Some(0..2))]
    );
    assert_eq!(
        second.take_reads(),
        [(path.clone(), None), (path, Some(2..4))]
    );
    Ok(())
}

#[tokio::test]
async fn row_budget_prevents_reading_later_ranges() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let asset = Path::from("asset");
    let later = Path::from("unread");
    for path in [&asset, &later] {
        store
            .put(path, Bytes::from_static(b"abcdef").into())
            .await?;
    }
    let backend = Arc::new(RecordingBackend::default());
    // The second image can be rejected from its range length or from a HEAD.
    for known_length in [true, false] {
        let mut second = reference("asset", 3..6);
        if !known_length {
            second.byte_len = None;
        }
        let media = image_lists(&[
            vec![reference("asset", 0..3), second, reference("unread", 0..1)],
            vec![reference("asset", 0..1)],
        ])?;
        let query = exec(
            TaskKind::Vision,
            input_batch(&["oversize", "neighbor"], media)?,
            backend.clone(),
            Some(resolver(&store)),
            r#"{"provider":"recording","batch_size":2,"max_media_bytes":3,"max_row_media_bytes":4,"on_error":"envelope"}"#,
        )?;
        let result = collect(&query).await?;
        let errors = errors(&result);
        let detail = if known_length {
            "max_row_media_bytes"
        } else {
            "max_bytes 1"
        };
        assert!(
            errors[0].1.as_deref().unwrap().contains(detail),
            "{errors:?}"
        );
        assert_eq!(errors[1], (1, None));
        let mut expected = vec![(asset.clone(), Some(0..3))];
        if !known_length {
            expected.push((asset.clone(), None));
        }
        expected.push((asset.clone(), Some(0..1)));
        assert_eq!(store.take_reads(), expected);
        let mut requests = backend.vision.lock().unwrap();
        assert_eq!(requests.len(), 1);
        let request = requests.pop().unwrap();
        assert_eq!(request.prompts, ["neighbor"]);
        assert_eq!(request.media[0].as_ref().unwrap()[0].bytes, "a");
    }
    Ok(())
}

#[tokio::test]
async fn failing_range_does_not_poison_other_rows_in_the_request() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let path = Path::from("frames");
    store
        .put(&path, Bytes::from_static(b"abcdef").into())
        .await?;
    let mut stale = reference("frames", 1..2);
    stale.etag = Some("private-stale-etag".into());
    let input = input_batch(
        &["q"; 3],
        image_lists(&[
            vec![reference("frames", 0..1), reference("frames", 1..2)],
            vec![reference("frames", 0..1), stale],
            vec![reference("frames", 2..3), reference("frames", 3..4)],
        ])?,
    )?;
    let backend = Arc::new(RecordingBackend::default());
    let query = exec(
        TaskKind::Rerank,
        input,
        backend.clone(),
        Some(resolver(&store)),
        r#"{"provider":"recording","batch_size":3,"candidate_type":"media","on_error":"envelope"}"#,
    )?;
    let result = collect(&query).await?;
    let errors = errors(&result);
    assert_eq!(errors[0], (0, None));
    assert_eq!(errors[2], (2, None));
    let message = errors[1].1.as_deref().unwrap();
    assert!(message.contains("ETag mismatch"), "{message}");
    assert!(!message.contains("private-stale-etag"), "{message}");
    let requests = backend.reranks.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let [
        LlmRerankDocument::Media(first),
        LlmRerankDocument::Media(second),
    ] = requests[0].documents.as_slice()
    else {
        panic!("expected only the two valid documents");
    };
    for (actual, expected) in first.iter().chain(second).zip(["a", "b", "c", "d"]) {
        assert_eq!(actual.bytes, expected);
    }
    let reads = store.take_reads();
    assert_eq!(reads[0], (path.clone(), Some(0..2)));
    assert_eq!(reads.last(), Some(&(path, Some(2..4))));
    Ok(())
}

#[tokio::test]
async fn multimodal_batches_roll_over_by_bytes_or_rows_and_isolate_oversize_rows()
-> Result<()> {
    let prompts = ["é", "b", "c", "d", "e", "f", "g"];
    let input = input_batch(
        &prompts,
        binary_lists(&[
            &[b"a", b"b"],
            &[b"ccc"],
            &[b""],
            &[b""],
            &[b"12345678"],
            &[b""],
            &[b""],
        ]),
    )?;
    for kind in [TaskKind::Vision, TaskKind::Embed] {
        for (limit, expected) in [
            (
                5,
                vec![vec!["é"], vec!["b", "c"], vec!["d"], vec!["f", "g"]],
            ),
            (
                100,
                vec![vec!["é", "b"], vec!["c", "d"], vec!["e", "f"], vec!["g"]],
            ),
        ] {
            let backend = Arc::new(RecordingBackend::default());
            let opts = format!(
                r#"{{"provider":"recording","dimension":2,"batch_size":2,"inflight_limit":1,"max_batch_bytes":{limit},"on_error":"envelope"}}"#,
            );
            let query = exec(kind, input.clone(), backend.clone(), None, &opts)?;
            let result = collect(&query).await?;
            let errors = errors(&result);
            for (id, message) in &errors {
                if *id == 4 && limit == 5 {
                    assert!(message.as_deref().unwrap().contains("max_batch_bytes 5"));
                } else {
                    assert!(message.is_none(), "{errors:?}");
                }
            }
            assert_eq!(errors.len(), prompts.len());
            let sent: Vec<Vec<String>> = if kind == TaskKind::Vision {
                backend
                    .vision
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|request| request.prompts.clone())
                    .collect()
            } else {
                backend
                    .embeds
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|request| {
                        request
                            .inputs
                            .iter()
                            .map(|input| input.text.clone().unwrap())
                            .collect()
                    })
                    .collect()
            };
            assert_eq!(sent, expected, "{kind:?} cap {limit}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn byte_budget_uses_transcoded_size() -> Result<()> {
    let input = input_batch(&["p"], binary_lists(&[&[PNG]]))?;
    let backend = Arc::new(RecordingBackend::default());
    let opts = r#""provider":"recording","image_max_edge":16,"image_output_format":"jpeg","on_error":"envelope""#;
    let query = exec(
        TaskKind::Vision,
        input.clone(),
        backend.clone(),
        None,
        &format!("{{{opts}}}"),
    )?;
    assert_eq!(errors(&collect(&query).await?), [(0, None)]);
    let processed_len = {
        let request = backend.vision.lock().unwrap().pop().unwrap();
        let media = &request.media[0].as_ref().unwrap()[0];
        assert_eq!(media.mime.as_deref(), Some("image/jpeg"));
        media.bytes.len()
    };
    assert_ne!(processed_len, PNG.len());
    let limit = processed_len.min(PNG.len()) + 1;
    let query = exec(
        TaskKind::Vision,
        input,
        backend.clone(),
        None,
        &format!(r#"{{{opts},"max_batch_bytes":{limit}}}"#),
    )?;
    let result = errors(&collect(&query).await?);
    if processed_len > PNG.len() {
        assert!(result[0].1.as_deref().unwrap().contains("max_batch_bytes"));
        assert!(backend.vision.lock().unwrap().is_empty());
    } else {
        assert_eq!(result, [(0, None)]);
        assert_eq!(backend.vision.lock().unwrap().len(), 1);
    }
    Ok(())
}

#[tokio::test]
async fn transcode_expansion_stops_row_reads_at_the_output_budget() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let path = Path::from("frames");
    store.put(&path, [PNG; 3].concat().into()).await?;
    let raw = PNG.len() as u64;
    let refs = (0..3)
        .map(|i| reference("frames", i * raw..(i + 1) * raw))
        .collect::<Vec<_>>();
    let backend = Arc::new(RecordingBackend::default());
    let opts = r#""provider":"recording","image_max_edge":16,"image_output_format":"jpeg","on_error":"envelope""#;
    let query = exec(
        TaskKind::Vision,
        input_batch(&["p"], binary_lists(&[&[PNG]]))?,
        backend.clone(),
        None,
        &format!("{{{opts}}}"),
    )?;
    collect(&query).await?;
    let encoded = backend.vision.lock().unwrap().pop().unwrap().media[0]
        .as_ref()
        .unwrap()[0]
        .bytes
        .len() as u64;
    assert!(encoded > raw, "fixture must expand on JPEG encoding");
    let row_limit = encoded + raw;
    let query = exec(
        TaskKind::Vision,
        input_batch(&["p"], image_lists(&[refs])?)?,
        backend.clone(),
        Some(resolver(&store)),
        &format!(r#"{{{opts},"max_row_media_bytes":{row_limit}}}"#),
    )?;
    let failures = errors(&collect(&query).await?);
    assert!(
        failures[0]
            .1
            .as_deref()
            .unwrap()
            .contains("preprocessed media exceeds max_row_media_bytes")
    );
    assert_eq!(
        store.take_reads(),
        [(path.clone(), Some(0..raw)), (path, Some(raw..raw * 2))]
    );
    assert!(backend.vision.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn rejects_invalid_byte_caps_during_planning() -> Result<()> {
    let input = input_batch(&["p"], binary_lists(&[&[JPEG]]))?;
    let backend = Arc::new(RecordingBackend::default());
    for cap in [0, (256 << 20) + 1] {
        let opts = format!(r#"{{"provider":"recording","max_batch_bytes":{cap}}}"#);
        assert!(matches!(
            exec(TaskKind::Vision, input.clone(), backend.clone(), None, &opts),
            Err(DataFusionError::Plan(message)) if message.contains("max_batch_bytes")
        ));
    }
    for cap in [1, 256 << 20] {
        let opts = format!(r#"{{"provider":"recording","max_batch_bytes":{cap}}}"#);
        let query = exec(
            TaskKind::Vision,
            input.clone(),
            backend.clone(),
            None,
            &opts,
        )?;
        assert_eq!(query.options().max_batch_bytes, Some(cap));
    }
    Ok(())
}

#[cfg(feature = "session")]
mod session {
    use std::future::pending;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_ai::session_context_with_ai_registry;
    use datafusion_physical_plan::execute_stream;
    use futures::{StreamExt, poll};
    use tokio::sync::Semaphore;
    use tokio::time::timeout;

    use super::*;

    const DEADLINE: Duration = Duration::from_secs(10);

    #[derive(Debug)]
    pub(super) struct ReadGate {
        calls: AtomicUsize,
        started: Semaphore,
        dropped: Semaphore,
    }

    impl ReadGate {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                started: Semaphore::new(0),
                dropped: Semaphore::new(0),
            }
        }

        pub(super) async fn block_first_get(&self) {
            if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
                let _release = ReadDropped(&self.dropped);
                self.started.add_permits(1);
                pending::<()>().await;
            }
        }
    }

    struct ReadDropped<'a>(&'a Semaphore);

    impl Drop for ReadDropped<'_> {
        fn drop(&mut self) {
            self.0.add_permits(1);
        }
    }

    fn context(
        store: &Arc<CountingStore>,
        backend: Arc<RecordingBackend>,
    ) -> Result<SessionContext> {
        let registry = LlmProviderRegistry::default();
        registry.register_with_limit("recording", backend, 1)?;
        let config = SessionConfig::new()
            .with_target_partitions(1)
            .with_extension(resolver(store));
        Ok(session_context_with_ai_registry(config, registry))
    }

    async fn put_frames(
        store: &CountingStore,
        path: &str,
        frames: &[&[u8]],
    ) -> Result<Vec<MediaRef>> {
        let bytes = frames.concat();
        let etag = store.put(&Path::from(path), bytes.into()).await?.e_tag;
        let mut cursor = 0;
        Ok(frames
            .iter()
            .map(|frame| {
                let end = cursor + frame.len() as u64;
                let mut media = reference(path, cursor..end);
                media.etag.clone_from(&etag);
                media.mime = Some(
                    if frame.starts_with(b"\xff\xd8") {
                        "image/jpeg"
                    } else {
                        "image/png"
                    }
                    .into(),
                );
                cursor = end;
                media
            })
            .collect())
    }

    #[tokio::test]
    async fn sql_grid_and_multimodal_operators_read_eight_ranges_once_with_or_without_limit()
    -> Result<()> {
        let frames = [JPEG, PNG, PNG, JPEG, JPEG, PNG, JPEG, PNG];
        let store = Arc::new(CountingStore::default());
        let backend = Arc::new(RecordingBackend::default());
        let ctx = context(&store, backend.clone())?;
        let mut refs = put_frames(&store, "first/frames", &frames).await?;
        refs.reverse();
        let individual = resolver(&store);
        for reference in &refs {
            individual.resolve(reference, Some(8 << 20)).await?;
        }
        let baseline_reads = store.take_reads();
        assert_eq!(
            baseline_reads
                .iter()
                .filter(|(_, range)| range.is_some())
                .count(),
            8
        );
        let later = put_frames(&store, "unread/frames", &frames).await?;
        ctx.register_batch(
            "single_row",
            input_batch(&["first"], image_lists(&[refs.clone()])?)?,
        )?;
        ctx.register_batch(
            "t",
            input_batch(&["first", "skipped"], image_lists(&[refs, later])?)?,
        )?;
        let reversed: Vec<_> = frames.into_iter().rev().collect();
        ctx.register_batch(
            "inline_frames",
            input_batch(&["first"], binary_lists(&[&reversed]))?,
        )?;
        let expected = ctx
            .sql("SELECT image_grid(images, 2) FROM inline_frames")
            .await?
            .collect()
            .await?;
        let expected = expected[0].column(0).as_binary::<i32>().value(0);

        let span = 0..frames.iter().map(|frame| frame.len() as u64).sum();
        for (expression, is_grid) in [
            ("image_grid(images, 2)", true),
            (
                r#"vlm(prompt, images, 'model', '{"provider":"recording"}')"#,
                false,
            ),
            (
                r#"embed(prompt, images, 'model', '{"provider":"recording","dimension":2}')"#,
                false,
            ),
            (
                r#"rerank(prompt, images, 'model', '{"provider":"recording","candidate_type":"media"}')"#,
                false,
            ),
        ] {
            for from in ["single_row", "t LIMIT 1"] {
                let sql = format!("SELECT {expression} FROM {from}");
                let output = ctx.sql(&sql).await?.collect().await?;
                assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
                assert!(output[0].column(0).is_valid(0));
                assert_eq!(
                    store.take_reads(),
                    [(Path::from("first/frames"), Some(span.clone()))],
                    "{sql}"
                );
                if is_grid {
                    assert_eq!(output[0].column(0).as_binary::<i32>().value(0), expected);
                }
            }
        }
        let vision = backend.vision.lock().unwrap();
        let embeds = backend.embeds.lock().unwrap();
        let reranks = backend.reranks.lock().unwrap();
        assert_eq!((vision.len(), embeds.len(), reranks.len()), (2, 2, 2));
        for i in 0..2 {
            assert_eq!(vision[i].prompts, ["first"]);
            let LlmRerankDocument::Media(rerank) = &reranks[i].documents[0] else {
                panic!("expected a media candidate");
            };
            for media in [
                vision[i].media[0].as_deref().unwrap(),
                &embeds[i].inputs[0].media,
                rerank,
            ] {
                assert_eq!(media.len(), reversed.len());
                for (actual, expected) in media.iter().zip(&reversed) {
                    assert_eq!(actual.bytes.as_ref(), *expected);
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn cancellation_drops_a_coalesced_read_and_unlocks_the_transform() -> Result<()>
    {
        for sql in [
            r#"SELECT image_grid(images, 2, '{"inflight_limit":1}') FROM t"#,
            r#"SELECT vlm(prompt, images, 'model', '{"provider":"recording","inflight_limit":1}') FROM t"#,
        ] {
            let store = Arc::new(CountingStore {
                gate: Some(ReadGate::new()),
                ..Default::default()
            });
            let gate = store.gate.as_ref().unwrap();
            let backend = Arc::new(RecordingBackend::default());
            let ctx = context(&store, backend.clone())?;
            let refs = put_frames(&store, "frames", &[JPEG; 8]).await?;
            ctx.register_batch("t", input_batch(&["p"], image_lists(&[refs])?)?)?;
            let plan = ctx.sql(sql).await?.create_physical_plan().await?;
            let mut first = execute_stream(Arc::clone(&plan), ctx.task_ctx())?;
            timeout(DEADLINE, async {
                tokio::select! {
                    result = first.next() => panic!("unexpected output before read: {result:?}"),
                    permit = gate.started.acquire() => permit.unwrap().forget(),
                }
            }).await.expect("coalesced read must start");
            let mut second = execute_stream(plan, ctx.task_ctx())?;
            if sql.contains("image_grid") {
                assert!(poll!(second.next()).is_pending());
                assert_eq!(
                    gate.calls.load(Ordering::Relaxed),
                    1,
                    "shared permit still held"
                );
            }
            drop(first);
            timeout(DEADLINE, gate.dropped.acquire())
                .await
                .expect("in-progress read must be dropped")
                .unwrap()
                .forget();
            let output = timeout(DEADLINE, second.next())
                .await
                .expect("second execution must make progress")
                .unwrap()?;
            assert!(output.column(0).is_valid(0));
            let expected = (Path::from("frames"), Some(0..(8 * JPEG.len() as u64)));
            assert_eq!(store.take_reads(), [expected.clone(), expected]);
        }
        Ok(())
    }
}
