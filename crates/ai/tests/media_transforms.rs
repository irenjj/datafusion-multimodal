// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(feature = "session")]

use std::future::pending;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BinaryBuilder, BinaryViewArray,
    FixedSizeListArray, Int64Array, LargeBinaryArray, LargeListArray, LargeStringArray,
    ListArray, ListBuilder, StringArray, StringViewArray, StructArray, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmProviderRegistry, LlmRequest,
    LlmResponse,
};
use datafusion_ai::{
    AiErrorType, MediaRef, MediaRefType, MediaResolver, ResolvedMedia,
    session_context_with_ai_config, session_context_with_ai_registry,
};
use datafusion_common::Result;
use datafusion_physical_plan::{ExecutionPlan, collect, displayable, execute_stream};
use futures::{StreamExt, poll};
use tokio::sync::Semaphore;

const PNG: &[u8] = include_bytes!("llm/fixtures/downsample-96x48.png");
const GOOD_URI: &str = "memory://test/good";
const BAD_URI: &str = "memory://test/corrupt";
const BUSY_URI: &str = "memory://test/busy";
const DEADLINE: Duration = Duration::from_secs(10);

#[derive(Debug, Default)]
struct ProbeResolver {
    requests: Mutex<Vec<(MediaRef, Option<u64>)>>,
    wide_jpeg: Option<Bytes>,
}

#[async_trait]
impl MediaResolver for ProbeResolver {
    async fn resolve(
        &self,
        media: &MediaRef,
        max_bytes: Option<u64>,
    ) -> Result<ResolvedMedia> {
        self.requests
            .lock()
            .unwrap()
            .push((media.clone(), max_bytes));
        let bytes =
            match media.uri.as_str() {
                BAD_URI => Bytes::from_static(b"bad image"),
                BUSY_URI => return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "read timed out at https://storage.invalid/signed?sig=private-marker",
                )
                .into()),
                "memory://test/wide" => self.wide_jpeg.as_ref().unwrap().clone(),
                _ => Bytes::from_static(PNG),
            };
        Ok(ResolvedMedia {
            bytes,
            mime: None,
            etag: media.etag.clone(),
        })
    }
}

#[derive(Debug, Default)]
struct ProbeBackend(Mutex<Vec<LlmRequest>>);

#[async_trait]
impl LlmBackend for ProbeBackend {
    async fn generate(
        &self,
        request: LlmRequest,
        _cancel: CancellationToken,
    ) -> std::result::Result<LlmResponse, LlmBackendError> {
        let outputs = vec![Some("ok".into()); request.prompts.len()];
        self.0.lock().unwrap().push(request);
        Ok(LlmResponse {
            outputs,
            usage: None,
        })
    }
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(1)
}

fn with_resolver(
    config: SessionConfig,
    resolver: Arc<dyn MediaResolver>,
) -> SessionConfig {
    config.with_extension(Arc::new(resolver))
}

fn register(
    ctx: &SessionContext,
    name: &str,
    columns: Vec<(&str, ArrayRef)>,
) -> Result<()> {
    ctx.register_batch(name, RecordBatch::try_from_iter(columns)?)?;
    Ok(())
}

fn binary_results(batches: &[RecordBatch], column: usize) -> Vec<Option<&[u8]>> {
    batches
        .iter()
        .flat_map(|batch| batch.column(column).as_binary::<i32>().iter())
        .collect()
}

fn metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
    let value = plan
        .metrics()
        .and_then(|metrics| metrics.sum_by_name(name))
        .map_or(0, |value| value.as_usize());
    value
        + plan
            .children()
            .into_iter()
            .map(|child| metric(child.as_ref(), name))
            .sum::<usize>()
}

fn list_forms(
    items: ArrayRef,
    item: Arc<Field>,
) -> Result<Vec<(&'static str, ArrayRef)>> {
    let len = items.len();
    let regular = ListArray::try_new(
        Arc::clone(&item),
        OffsetBuffer::new(vec![0, i32::try_from(len).unwrap()].into()),
        Arc::clone(&items),
        None,
    )?;
    let large = LargeListArray::try_new(
        Arc::clone(&item),
        OffsetBuffer::new(vec![0, i64::try_from(len).unwrap()].into()),
        Arc::clone(&items),
        None,
    )?;
    let fixed =
        FixedSizeListArray::try_new(item, i32::try_from(len).unwrap(), items, None)?;
    Ok(vec![
        ("regular", Arc::new(regular)),
        ("large", Arc::new(large)),
        ("fixed", Arc::new(fixed)),
    ])
}

#[tokio::test]
async fn binary_views_and_list_types_are_zero_io() -> Result<()> {
    let resolver = Arc::new(ProbeResolver::default());
    let ctx = session_context_with_ai_config(with_resolver(
        config(),
        Arc::clone(&resolver) as _,
    ));
    let b = Arc::new(BinaryArray::from(vec![Some(PNG)]));
    register(
        &ctx,
        "images",
        vec![
            ("b", b.clone()),
            ("lb", Arc::new(LargeBinaryArray::from(vec![Some(PNG)]))),
            ("bv", Arc::new(BinaryViewArray::from(vec![Some(PNG)]))),
        ],
    )?;
    let batches = ctx
        .sql(
            "SELECT image_transcode(b), image_transcode(lb), image_transcode(bv), \
        image_crop(image_transcode(bv), 0, 0, 1, 1) FROM images",
        )
        .await?
        .collect()
        .await?;
    for index in 0..3 {
        assert_eq!(binary_results(&batches, index), [Some(PNG)]);
    }
    assert!(
        binary_results(&batches, 3)[0]
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    for (name, items) in [
        (
            "binary_lists",
            Arc::new(BinaryArray::from(vec![Some(PNG), Some(PNG)])) as ArrayRef,
        ),
        (
            "large_binary_lists",
            Arc::new(LargeBinaryArray::from(vec![Some(PNG), Some(PNG)])),
        ),
        (
            "view_lists",
            Arc::new(BinaryViewArray::from(vec![Some(PNG), Some(PNG)])),
        ),
    ] {
        let field = Arc::new(Field::new_list_field(items.data_type().clone(), true));
        register(&ctx, name, list_forms(items, field)?)?;
        let sql = format!(
            r#"SELECT image_grid(regular, 2, '{{"cell_max_edge":8}}'),
            image_grid(large, 2, '{{"cell_max_edge":8}}'), image_grid(fixed, 2, '{{"cell_max_edge":8}}') FROM {name}"#
        );
        let batches = ctx.sql(&sql).await?.collect().await?;
        let expected = binary_results(&batches, 0)[0].unwrap();
        assert!(expected.starts_with(b"\xff\xd8"));
        for index in [1, 2] {
            assert_eq!(binary_results(&batches, index), [Some(expected)]);
        }
    }
    assert!(resolver.requests.lock().unwrap().is_empty());
    Ok(())
}

#[tokio::test]
async fn uri_and_annotated_media_refs_resolve_with_metadata() -> Result<()> {
    let resolver = Arc::new(ProbeResolver::default());
    let ctx = session_context_with_ai_config(with_resolver(
        config(),
        Arc::clone(&resolver) as _,
    ));
    register(
        &ctx,
        "uris",
        vec![
            ("s", Arc::new(StringArray::from(vec![GOOD_URI]))),
            ("ls", Arc::new(LargeStringArray::from(vec![GOOD_URI]))),
            ("sv", Arc::new(StringViewArray::from(vec![GOOD_URI]))),
        ],
    )?;
    let buffers = ctx.sql("SELECT image_transcode(s), image_transcode(ls), image_transcode(sv) FROM uris")
        .await?.collect().await?;
    for index in 0..3 {
        assert_eq!(binary_results(&buffers, index), [Some(PNG)]);
    }
    register(
        &ctx,
        "uri_lists",
        list_forms(
            Arc::new(StringViewArray::from(vec![GOOD_URI])),
            Arc::new(Field::new_list_field(DataType::Utf8View, true)),
        )?,
    )?;
    let buffers = ctx.sql(r#"SELECT image_grid(regular, 1, '{"cell_max_edge":8}'),
        image_grid(large, 1, '{"cell_max_edge":8}'), image_grid(fixed, 1, '{"cell_max_edge":8}') FROM uri_lists"#)
        .await?.collect().await?;
    for index in 0..3 {
        assert!(
            binary_results(&buffers, index)[0]
                .unwrap()
                .starts_with(b"\xff\xd8")
        );
    }

    let field = Arc::new(MediaRefType::field("ref", true)?);
    let DataType::Struct(fields) = field.data_type() else {
        unreachable!()
    };
    let references = Arc::new(StructArray::try_new(
        fields.clone(),
        vec![
            Arc::new(StringArray::from(vec!["memory://test/range"])),
            Arc::new(UInt64Array::from(vec![Some(7)])),
            Arc::new(UInt64Array::from(vec![Some(PNG.len() as u64)])),
            Arc::new(StringArray::from(vec![Some("opaque-etag")])),
            Arc::new(StringArray::from(vec![Some("image/png")])),
        ],
        None,
    )?);
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Arc::clone(&field)])),
        vec![references.clone()],
    )?;
    ctx.register_batch("refs", batch)?;
    let buffers = ctx
        .sql("SELECT image_transcode(ref) FROM refs")
        .await?
        .collect()
        .await?;
    assert_eq!(binary_results(&buffers, 0), [Some(PNG)]);
    register(&ctx, "ref_lists", list_forms(references.clone(), field)?)?;
    let buffers = ctx.sql(r#"SELECT image_grid(regular, 1, '{"cell_max_edge":8}'),
        image_grid(large, 1, '{"cell_max_edge":8}'), image_grid(fixed, 1, '{"cell_max_edge":8}') FROM ref_lists"#)
        .await?.collect().await?;
    for index in 0..3 {
        assert!(
            binary_results(&buffers, index)[0]
                .unwrap()
                .starts_with(b"\xff\xd8")
        );
    }
    register(&ctx, "unannotated", vec![("raw", references)])?;
    assert!(
        ctx.sql("SELECT image_transcode(raw) FROM unannotated")
            .await
            .is_err()
    );
    {
        let requests = resolver.requests.lock().unwrap();
        assert_eq!(requests.len(), 10);
        assert!(
            requests[..6]
                .iter()
                .all(|(reference, _)| reference.uri == GOOD_URI)
        );
        for (reference, limit) in &requests[6..] {
            assert_eq!(reference.uri, "memory://test/range");
            assert_eq!(reference.byte_offset, Some(7));
            assert_eq!(reference.byte_len, Some(PNG.len() as u64));
            assert_eq!(reference.etag.as_deref(), Some("opaque-etag"));
            assert_eq!(reference.mime.as_deref(), Some("image/png"));
            assert_eq!(*limit, Some(32 << 20));
        }
    }

    let plain = session_context_with_ai_config(config());
    let error = plain
        .sql("SELECT image_transcode('memory://test/good')")
        .await?
        .collect()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires a media resolver extension"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn unused_limit_and_null_inputs_perform_no_media_reads_or_requests() -> Result<()> {
    let resolver = Arc::new(ProbeResolver::default());
    let backend = Arc::new(ProbeBackend::default());
    let registry = LlmProviderRegistry::empty_with_default("probe");
    registry.register("probe", Arc::clone(&backend) as _)?;
    let ctx = session_context_with_ai_registry(
        with_resolver(config(), Arc::clone(&resolver) as _),
        registry,
    );
    register(
        &ctx,
        "entries",
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2, 3]))),
            (
                "uri",
                Arc::new(StringArray::from(vec![
                    Some(GOOD_URI),
                    Some(GOOD_URI),
                    None,
                ])),
            ),
        ],
    )?;
    for (sql, expected_rows, bypassed) in [
        (
            "SELECT id FROM (SELECT id, image_transcode(uri) AS ignored FROM entries)",
            3,
            true,
        ),
        (
            "SELECT id FROM (SELECT id, vlm('p', image_transcode(uri), 'm') AS ignored FROM entries)",
            3,
            true,
        ),
        ("SELECT image_transcode(uri) FROM entries LIMIT 0", 0, false),
        (
            "SELECT vlm('p', image_transcode(uri), 'm') FROM entries LIMIT 0",
            0,
            false,
        ),
        (
            "SELECT vlm('p', image_transcode(uri), 'm') FROM entries WHERE id = 3",
            1,
            false,
        ),
        (
            "SELECT image_crop(uri, CAST(NULL AS BIGINT), 0, 1, 1) FROM entries",
            3,
            false,
        ),
    ] {
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        if bypassed {
            assert!(
                !displayable(plan.as_ref())
                    .indent(false)
                    .to_string()
                    .contains("MediaTransformExec"),
                "{sql}"
            );
        }
        let batches = collect(plan, ctx.task_ctx()).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            expected_rows,
            "{sql}"
        );
        if sql.starts_with("SELECT image_crop") || sql.contains("WHERE id") {
            assert!(
                batches
                    .iter()
                    .all(|batch| batch.column(0).null_count() == batch.num_rows()),
                "{sql}"
            );
        }
    }
    let mut lists = ListBuilder::new(BinaryBuilder::new());
    lists.append(true);
    lists.values().append_null();
    lists.values().append_null();
    lists.append(true);
    lists.append(false);
    register(
        &ctx,
        "empty_lists",
        vec![("media", Arc::new(lists.finish()))],
    )?;
    let batches = ctx
        .sql("SELECT image_grid(media, 1) FROM empty_lists")
        .await?
        .collect()
        .await?;
    assert_eq!(binary_results(&batches, 0), [None, None, None]);
    assert!(resolver.requests.lock().unwrap().is_empty());
    assert!(backend.0.lock().unwrap().is_empty());

    let batches = ctx
        .sql("SELECT image_transcode(uri) FROM entries LIMIT 1")
        .await?
        .collect()
        .await?;
    assert_eq!(binary_results(&batches, 0), [Some(PNG)]);
    assert_eq!(resolver.requests.lock().unwrap().len(), 1);
    Ok(())
}

#[derive(Debug)]
struct ParkFirstResolver {
    started: Semaphore,
    dropped: AtomicUsize,
    calls: AtomicUsize,
}

struct DropProbe<'a>(&'a AtomicUsize);

impl Drop for DropProbe<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl MediaResolver for ParkFirstResolver {
    async fn resolve(
        &self,
        _media: &MediaRef,
        _max_bytes: Option<u64>,
    ) -> Result<ResolvedMedia> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            let _probe = DropProbe(&self.dropped);
            self.started.add_permits(1);
            pending::<()>().await;
        }
        Ok(ResolvedMedia {
            bytes: Bytes::from_static(PNG),
            mime: None,
            etag: None,
        })
    }
}

#[tokio::test]
async fn dropped_stream_cancels_resolver_and_releases_shared_permit() -> Result<()> {
    let resolver = Arc::new(ParkFirstResolver {
        started: Semaphore::new(0),
        dropped: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
    });
    let ctx = session_context_with_ai_config(with_resolver(
        config(),
        Arc::clone(&resolver) as _,
    ));
    let plan = ctx
        .sql(r#"SELECT image_transcode('memory://test/good', '{"inflight_limit":1}')"#)
        .await?
        .create_physical_plan()
        .await?;
    let mut first = execute_stream(Arc::clone(&plan), ctx.task_ctx())?;
    tokio::time::timeout(DEADLINE, async {
        tokio::select! {
            result = first.next() => panic!("first stream exited before cancellation: {result:?}"),
            permit = resolver.started.acquire() => permit.unwrap().forget(),
        }
    }).await.unwrap();
    let mut second = execute_stream(plan, ctx.task_ctx())?;
    assert!(poll!(second.next()).is_pending());
    assert_eq!(resolver.calls.load(Ordering::SeqCst), 1);
    drop(first);

    let batch = tokio::time::timeout(DEADLINE, second.next())
        .await
        .unwrap()
        .unwrap()?;
    assert_eq!(binary_results(&[batch], 0), [Some(PNG)]);
    assert_eq!(resolver.calls.load(Ordering::SeqCst), 2);
    assert_eq!(resolver.dropped.load(Ordering::SeqCst), 1);
    Ok(())
}

#[tokio::test]
async fn error_modes_isolate_rows_and_classify_transient_storage_failures() -> Result<()>
{
    let resolver = Arc::new(ProbeResolver::default());
    let ctx = session_context_with_ai_config(with_resolver(config(), resolver));
    register(
        &ctx,
        "images",
        vec![(
            "uri",
            Arc::new(StringArray::from(vec![
                Some(GOOD_URI),
                Some(BAD_URI),
                Some(BUSY_URI),
                Some(GOOD_URI),
                None,
            ])),
        )],
    )?;
    for mode in ["ignore", "null", "log", "raise", "fail", "envelope"] {
        let sql = format!(
            r#"SELECT image_transcode(uri, '{{"on_error":"{mode}"}}') AS result FROM images"#
        );
        let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await;
        if matches!(mode, "raise" | "fail") {
            assert!(
                batches
                    .unwrap_err()
                    .to_string()
                    .contains("image_transcode() failed")
            );
            continue;
        }
        let batches = batches?;
        assert_eq!(metric(plan.as_ref(), "media_reads"), 4, "{mode}");
        assert_eq!(metric(plan.as_ref(), "failed_rows"), 2, "{mode}");
        assert_eq!(metric(plan.as_ref(), "transform_errors"), 1, "{mode}");
        if mode == "envelope" {
            assert_eq!(batches.len(), 1);
            let batch = &batches[0];
            assert!(
                batch
                    .schema()
                    .field(0)
                    .try_extension_type::<AiErrorType>()
                    .is_ok()
            );
            let result = batch.column(0).as_struct();
            assert_eq!(
                result
                    .column(0)
                    .as_binary::<i32>()
                    .iter()
                    .collect::<Vec<_>>(),
                [Some(PNG), None, None, Some(PNG), None]
            );
            assert_eq!(
                result
                    .column(1)
                    .as_string::<i32>()
                    .iter()
                    .collect::<Vec<_>>(),
                [
                    None,
                    Some("PERMANENT_HTTP"),
                    Some("TRANSIENT_HTTP"),
                    None,
                    None
                ]
            );
            assert_eq!(
                result.column(3).as_boolean().iter().collect::<Vec<_>>(),
                [None, Some(false), Some(true), None, None]
            );
            assert!(
                !result
                    .column(2)
                    .as_string::<i32>()
                    .value(2)
                    .contains("private-marker")
            );
        } else {
            assert_eq!(
                binary_results(&batches, 0),
                [Some(PNG), None, None, Some(PNG), None],
                "{mode}"
            );
        }
    }
    let mut grid = ListBuilder::new(BinaryBuilder::new());
    for second in [b"bad image".as_slice(), PNG] {
        grid.values().append_value(PNG);
        grid.values().append_value(second);
        grid.append(true);
    }
    register(&ctx, "grids", vec![("items", Arc::new(grid.finish()))])?;
    let batches = ctx.sql(r#"SELECT image_grid(items, 2, '{"on_error":"envelope","cell_max_edge":8}') FROM grids"#)
        .await?.collect().await?;
    let result = batches[0].column(0).as_struct();
    assert!(result.column(0).is_null(0));
    assert_eq!(
        result.column(1).as_string::<i32>().value(0),
        "PERMANENT_HTTP"
    );
    assert!(result.column(0).is_valid(1));
    Ok(())
}

#[tokio::test]
async fn crop_scalar_cast_errors_are_row_local_and_payload_options_fold() -> Result<()> {
    let ctx = session_context_with_ai_config(config());
    register(
        &ctx,
        "coordinates",
        vec![
            ("media", Arc::new(BinaryArray::from(vec![Some(PNG); 3]))),
            ("width", Arc::new(UInt64Array::from(vec![8, u64::MAX, 4]))),
        ],
    )?;
    let batches = ctx
        .sql(
            r#"SELECT image_crop(media, 0, 0, width, 4,
        concat('{"on_error":"', 'envelope"}')) AS result FROM coordinates"#,
        )
        .await?
        .collect()
        .await?;
    let result = batches[0].column(0).as_struct();
    assert_eq!(
        result
            .column(1)
            .as_string::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [None, Some("PERMANENT_HTTP"), None]
    );
    assert!(result.column(0).is_valid(0) && result.column(0).is_valid(2));
    let batches = ctx
        .sql(
            r#"SELECT image_crop(media, 0.25, 0.25, 0.5, 0.5,
        '{"coord_mode":"normalized","output_format":"png"}') FROM coordinates LIMIT 1"#,
        )
        .await?
        .collect()
        .await?;
    let png = binary_results(&batches, 0)[0].unwrap();
    assert_eq!(&png[16..24], &[0, 0, 0, 48, 0, 0, 0, 24]);
    Ok(())
}

#[tokio::test]
async fn vision_consumes_binary_without_resolver_and_sniffs_mp4() -> Result<()> {
    const MP4: &[u8] = b"\0\0\0\x18ftypisom\0\0\0\0isommp42";
    let backend = Arc::new(ProbeBackend::default());
    let registry = LlmProviderRegistry::empty_with_default("probe");
    registry.register("probe", Arc::clone(&backend) as _)?;
    let ctx = session_context_with_ai_registry(config(), registry);
    register(
        &ctx,
        "media",
        vec![
            ("b", Arc::new(BinaryArray::from(vec![Some(PNG)]))),
            ("lb", Arc::new(LargeBinaryArray::from(vec![Some(PNG)]))),
            ("bv", Arc::new(BinaryViewArray::from(vec![Some(MP4)]))),
        ],
    )?;
    register(
        &ctx,
        "lists",
        list_forms(
            Arc::new(BinaryViewArray::from(vec![Some(PNG), Some(MP4)])),
            Arc::new(Field::new_list_field(DataType::BinaryView, true)),
        )?,
    )?;
    ctx.sql("SELECT vlm('b', b, 'm'), vlm('lb', lb, 'm'), vlm('bv', bv, 'm') FROM media")
        .await?
        .collect()
        .await?;
    ctx.sql("SELECT vlm('list', fixed, 'm') FROM lists")
        .await?
        .collect()
        .await?;
    {
        let captured = backend.0.lock().unwrap();
        let requests = captured
            .iter()
            .flat_map(|request| request.prompts.iter().zip(&request.media))
            .map(|(prompt, media)| (prompt.as_str(), media.as_ref().unwrap()))
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(requests.len(), 4);
        for prompt in ["b", "lb", "list"] {
            assert_eq!(requests[prompt][0].mime.as_deref(), Some("image/png"));
            assert_eq!(requests[prompt][0].bytes.as_ref(), PNG);
        }
        for (prompt, index) in [("bv", 0), ("list", 1)] {
            assert_eq!(requests[prompt][index].mime.as_deref(), Some("video/mp4"));
            assert_eq!(requests[prompt][index].bytes.as_ref(), MP4);
        }
    }
    let error = ctx
        .sql("SELECT vlm('remote', 'memory://test/good', 'm')")
        .await?
        .collect()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires a media resolver extension"),
        "{error}"
    );
    Ok(())
}

#[cfg(feature = "http")]
#[path = "fixtures/mp4.rs"]
mod mp4_fixture;

#[cfg(feature = "http")]
mod loopback {
    use super::*;
    use arrow::array::StringBuilder;
    use datafusion::functions::encoding::expr_fn::decode;
    use datafusion::logical_expr::lit;
    use datafusion_ai::ObjectStoreMediaResolver;
    use datafusion_ai::llm::{OpenAiHttpBackend, OpenAiHttpConfig};
    use datafusion_execution::runtime_env::RuntimeEnv;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use serde_json::{Value, json};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use super::mp4_fixture::{FixtureTrack, fixture};

    const KEY: &str = "loopback-image-transform";
    const CHAT: &str = "/v1/chat/completions";
    const CHAT_REPLY: &str = r#"{"choices":[{"message":{"content":"media received"}}]}"#;

    fn http_session(
        listener: &TcpListener,
        config: SessionConfig,
    ) -> Result<SessionContext> {
        let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
            base_url: format!("http://{}/v1", listener.local_addr()?),
            api_key: Some(KEY.into()),
            api_key_env: None,
            ca_cert_pem: None,
        })?;
        let registry = LlmProviderRegistry::empty_with_default("http");
        registry.register("http", Arc::new(backend))?;
        Ok(session_context_with_ai_registry(config, registry))
    }

    async fn read_request(
        listener: &TcpListener,
        endpoint: &str,
        response: &str,
    ) -> Result<Value> {
        let (socket, _) = listener.accept().await?;
        let mut reader = BufReader::new(socket);
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        assert_eq!(line.trim_end(), format!("POST {endpoint} HTTP/1.1"));
        let mut content_length = None;
        let mut authenticated = false;
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).await?, 0);
            if line == "\r\n" {
                break;
            }
            let (header, value) = line.split_once(':').unwrap();
            if header.eq_ignore_ascii_case("content-length") {
                content_length = Some(value.trim().parse().unwrap());
            }
            if header.eq_ignore_ascii_case("authorization") {
                authenticated = value.trim() == format!("Bearer {KEY}");
            }
        }
        assert!(authenticated);
        let mut body = vec![0; content_length.unwrap()];
        reader.read_exact(&mut body).await?;
        let request: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(request["model"], "model");
        let mut socket = reader.into_inner();
        socket.write_all(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
            response.len()
        ).as_bytes()).await?;
        Ok(request)
    }

    async fn decode_media(
        ctx: &SessionContext,
        blocks: &Value,
        prompt: &str,
        kind: &str,
        mime: &str,
    ) -> Result<Vec<u8>> {
        let content = blocks.as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0], json!({"type": "text", "text": prompt}));
        let url = content[1][kind]["url"].as_str().unwrap();
        assert_eq!(content[1], json!({"type": kind, (kind): {"url": url}}));
        let encoded = url.strip_prefix(&format!("data:{mime};base64,")).unwrap();
        let decoded = ctx
            .read_empty()?
            .select(vec![decode(lit(encoded), lit("base64"))])?
            .collect()
            .await?;
        Ok(binary_results(&decoded, 0)[0].unwrap().to_vec())
    }

    async fn read_image(
        ctx: &SessionContext,
        listener: &TcpListener,
        prompt: &str,
    ) -> Result<(u16, u16)> {
        let request = read_request(listener, CHAT, CHAT_REPLY).await?;
        let jpeg = decode_media(
            ctx,
            &request["messages"][0]["content"],
            prompt,
            "image_url",
            "image/jpeg",
        )
        .await?;
        assert!(jpeg.starts_with(b"\xff\xd8") && jpeg.ends_with(b"\xff\xd9"));
        let mut decoder = jpeg_decoder::Decoder::new(jpeg.as_slice());
        decoder.decode().unwrap();
        let info = decoder.info().unwrap();
        Ok((info.width, info.height))
    }

    async fn check_request(
        ctx: &SessionContext,
        listener: &TcpListener,
        sql: &str,
        prompt: &str,
        size: (u16, u16),
    ) -> Result<()> {
        let query = async { ctx.sql(sql).await?.collect().await };
        let (batches, dimensions) = tokio::time::timeout(DEADLINE, async {
            tokio::try_join!(query, read_image(ctx, listener, prompt))
        })
        .await
        .unwrap()?;
        assert_eq!(dimensions, size);
        assert_eq!(
            batches[0].column(0).as_string::<i32>().value(0),
            "media received"
        );
        Ok(())
    }

    #[tokio::test]
    async fn vlm_over_http_receives_cropped_jpeg() -> Result<()> {
        let mut jpeg = Vec::new();
        jpeg_encoder::Encoder::new(&mut jpeg, 85)
            .encode(
                &[27, 130, 89].repeat(640 * 320),
                640,
                320,
                jpeg_encoder::ColorType::Rgb,
            )
            .unwrap();
        let resolver = Arc::new(ProbeResolver {
            wide_jpeg: Some(jpeg.into()),
            ..ProbeResolver::default()
        });
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let ctx = http_session(
            &listener,
            with_resolver(config(), Arc::clone(&resolver) as _),
        )?;
        let mut columns: Vec<(&str, ArrayRef)> = vec![(
            "cam",
            Arc::new(StringArray::from(vec!["memory://test/wide"])),
        )];
        for (name, coordinate) in [("x", 40), ("y", 30), ("w", 512), ("h", 256)] {
            columns.push((name, Arc::new(Int64Array::from(vec![coordinate]))));
        }
        register(&ctx, "frames", columns)?;
        check_request(
            &ctx,
            &listener,
            r#"SELECT vlm('判断红绿灯状态', image_crop(cam, x, y, w, h,
                '{"max_edge":256,"output_format":"jpeg"}'), 'model') FROM frames"#,
            "判断红绿灯状态",
            (256, 128),
        )
        .await?;
        assert_eq!(resolver.requests.lock().unwrap().len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn vlm_over_http_receives_grid_jpeg_without_resolver() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let ctx = http_session(&listener, config())?;
        let mut grid = ListBuilder::new(BinaryBuilder::new());
        for _ in 0..6 {
            grid.values().append_value(PNG);
        }
        grid.append(true);
        register(&ctx, "frames", vec![("cams", Arc::new(grid.finish()))])?;
        check_request(
            &ctx,
            &listener,
            r#"SELECT vlm('环视风险分析', image_grid(cams, 3, '{"cell_max_edge":256}'), 'model') FROM frames"#,
            "环视风险分析",
            (768, 512),
        ).await
    }

    async fn object_store_config(name: &str, bytes: Bytes) -> Result<SessionConfig> {
        let runtime = RuntimeEnv::default();
        let store = Arc::new(InMemory::new());
        store.put(&Path::from(name), bytes.into()).await?;
        runtime.register_object_store(&"memory://test".parse().unwrap(), store);
        let resolver = ObjectStoreMediaResolver::new(runtime.object_store_registry);
        Ok(config().with_extension(Arc::new(resolver)))
    }

    fn register_reference(
        ctx: &SessionContext,
        table: &str,
        media: MediaRef,
    ) -> Result<()> {
        let field = MediaRefType::field("media", false)?;
        let DataType::Struct(fields) = field.data_type() else {
            unreachable!()
        };
        let reference = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(StringArray::from(vec![media.uri])),
                Arc::new(UInt64Array::from(vec![media.byte_offset])),
                Arc::new(UInt64Array::from(vec![media.byte_len])),
                Arc::new(StringArray::from(vec![media.etag])),
                Arc::new(StringArray::from(vec![media.mime])),
            ],
            None,
        )?;
        ctx.register_batch(
            table,
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![field])),
                vec![Arc::new(reference)],
            )?,
        )?;
        Ok(())
    }

    fn box_body<'a>(mut bytes: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
        while !bytes.is_empty() {
            let size = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
            assert!((8..=bytes.len()).contains(&size));
            if &bytes[4..8] == kind {
                return &bytes[8..size];
            }
            bytes = &bytes[size..];
        }
        panic!("missing MP4 box {kind:?}")
    }

    fn clip_source(track: &FixtureTrack) -> Vec<u8> {
        let mut bytes = fixture(&[track, &FixtureTrack::audio()], true, &[]);
        // The container's original brand survives remuxing. The transform
        // still declares video/mp4, even where sniffing would infer QuickTime.
        bytes[8..12].copy_from_slice(b"qt  ");
        bytes
    }

    fn assert_sync_start(bytes: &[u8], track: &FixtureTrack) {
        assert_eq!(&box_body(bytes, b"ftyp")[..4], b"qt  ");
        let moov = box_body(bytes, b"moov");
        let trak = box_body(moov, b"trak");
        let stbl = box_body(box_body(box_body(trak, b"mdia"), b"minf"), b"stbl");
        let sync = box_body(stbl, b"stss");
        assert_eq!(&sync[8..12], &1u32.to_be_bytes());
        let mdat = box_body(bytes, b"mdat");
        assert!(mdat.starts_with(&track.samples[0]));
        assert_eq!(mdat[4] & 0x1f, 5);
    }

    #[tokio::test]
    async fn vlm_clips_object_store_mp4_and_isolates_a_missing_uri() -> Result<()> {
        let track = FixtureTrack::h264(false);
        let source = clip_source(&track);
        let byte_len = source.len() as u64;
        let config = object_store_config("clip.mp4", source.into()).await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let ctx = http_session(&listener, config)?;
        let good = "memory://test/clip.mp4";
        register(
            &ctx,
            "t",
            vec![
                ("id", Arc::new(Int64Array::from(vec![0, 1, 2]))),
                (
                    "uri",
                    Arc::new(StringArray::from(vec![
                        good,
                        "memory://test/missing",
                        good,
                    ])),
                ),
            ],
        )?;
        let clip = r#"mp4_clip(uri, 1000, 4000, '{"on_error":"envelope"}')"#;
        let query = async {
            ctx.sql(&format!(
                "SELECT vlm('描述目标', {clip}, 'model') AS answer FROM t ORDER BY id"
            ))
            .await?
            .collect()
            .await
        };
        let serve = async {
            for _ in 0..2 {
                let request = read_request(&listener, CHAT, CHAT_REPLY).await?;
                let bytes = decode_media(
                    &ctx,
                    &request["messages"][0]["content"],
                    "描述目标",
                    "video_url",
                    "video/mp4",
                )
                .await?;
                assert_sync_start(&bytes, &track);
            }
            Ok(())
        };
        let (batches, ()) =
            tokio::time::timeout(DEADLINE, async { tokio::try_join!(query, serve) })
                .await
                .unwrap()?;
        assert_eq!(
            batches
                .iter()
                .flat_map(|batch| batch.column(0).as_string::<i32>().iter())
                .collect::<Vec<_>>(),
            [Some("media received"), None, Some("media received")]
        );
        let batches = ctx
            .sql(&format!("SELECT {clip} AS clip FROM t ORDER BY id"))
            .await?
            .collect()
            .await?;
        batches[0]
            .schema()
            .field(0)
            .try_extension_type::<AiErrorType>()?;
        assert_eq!(
            batches
                .iter()
                .flat_map(|batch| {
                    batch
                        .column(0)
                        .as_struct()
                        .column(1)
                        .as_string::<i32>()
                        .iter()
                })
                .collect::<Vec<_>>(),
            [None, Some("PERMANENT_HTTP"), None]
        );
        register_reference(
            &ctx,
            "clip_ref",
            MediaRef {
                uri: good.into(),
                byte_offset: Some(0),
                byte_len: Some(byte_len),
                etag: None,
                mime: None,
            },
        )?;
        let by_reference = ctx
            .sql("SELECT mp4_clip(media, 1000, 4000) FROM clip_ref")
            .await?
            .collect()
            .await?;
        let first = batches[0]
            .column(0)
            .as_struct()
            .column(0)
            .as_binary::<i32>();
        assert_eq!(binary_results(&by_reference, 0), [Some(first.value(0))]);
        Ok(())
    }

    #[tokio::test]
    async fn embed_sends_binary_mp4_clip_as_video_without_a_resolver() -> Result<()> {
        let track = FixtureTrack::h264(false);
        let bytes = clip_source(&track);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let ctx = http_session(&listener, config())?;
        register(
            &ctx,
            "t",
            vec![
                (
                    "media",
                    Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())])),
                ),
                ("end_ms", Arc::new(Int64Array::from(vec![4000]))),
            ],
        )?;
        let query = async {
            ctx.sql(r#"SELECT embed('video', mp4_clip(media, 1000, end_ms), 'model', '{"dimension":2}') FROM t"#)
                .await?.collect().await
        };
        let serve = async {
            let request = read_request(
                &listener,
                "/v1/embeddings",
                r#"{"data":[{"index":0,"embedding":[1,2]}]}"#,
            )
            .await?;
            let bytes = decode_media(
                &ctx,
                &request["input"][0],
                "video",
                "video_url",
                "video/mp4",
            )
            .await?;
            assert_sync_start(&bytes, &track);
            Ok(())
        };
        let (batches, ()) =
            tokio::time::timeout(DEADLINE, async { tokio::try_join!(query, serve) })
                .await
                .unwrap()?;
        let values = batches[0].column(0).as_fixed_size_list().value(0);
        assert_eq!(
            values
                .as_primitive::<arrow::datatypes::Float32Type>()
                .values()
                .as_ref(),
            &[1.0, 2.0]
        );
        Ok(())
    }

    #[tokio::test]
    async fn vlm_crops_an_object_store_uri_to_bounded_jpeg() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let config = object_store_config("source.png", Bytes::from_static(PNG)).await?;
        let ctx = http_session(&listener, config)?;
        check_request(
            &ctx,
            &listener,
            r#"SELECT vlm('crop', image_crop('memory://test/source.png', 0, 0, 96, 48,
                '{"max_edge":32,"output_format":"jpeg"}'), 'model')"#,
            "crop",
            (32, 16),
        )
        .await
    }

    #[tokio::test]
    async fn vlm_builds_a_grid_from_a_list_of_object_store_uris() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let config = object_store_config("source.png", Bytes::from_static(PNG)).await?;
        let ctx = http_session(&listener, config)?;
        let mut images = ListBuilder::new(StringBuilder::new());
        images.append_value([Some("memory://test/source.png"); 5]);
        register(&ctx, "t", vec![("images", Arc::new(images.finish()))])?;
        check_request(
            &ctx,
            &listener,
            r#"SELECT vlm('grid', image_grid(images, 3, '{"cell_max_edge":64,"gap_px":2}'), 'model') FROM t"#,
            "grid",
            (196, 130),
        )
        .await
    }

    #[tokio::test]
    async fn vlm_transcodes_and_crops_an_mp4_keyframe_by_media_ref() -> Result<()> {
        let track = FixtureTrack::mjpeg();
        let bytes = fixture(&[&track], true, &[]);
        let ftyp_size = u32::from_be_bytes(bytes[..4].try_into().unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let config = object_store_config("mjpeg.mp4", bytes.into()).await?;
        let ctx = http_session(&listener, config)?;
        // The session build does not include the nested-expression planner
        // for SQL List indexing. Bind the first JPEG sample's byte range.
        register_reference(
            &ctx,
            "t",
            MediaRef {
                uri: "memory://test/mjpeg.mp4".into(),
                byte_offset: Some(u64::from(ftyp_size) + 8),
                byte_len: Some(track.samples[0].len() as u64),
                etag: None,
                mime: Some("image/jpeg".into()),
            },
        )?;
        check_request(
            &ctx,
            &listener,
            r#"SELECT vlm('keyframe', image_crop(
                image_transcode(media, '{"output_format":"jpeg"}'),
                0, 0, 12, 8, '{"max_edge":6}'), 'model') FROM t"#,
            "keyframe",
            (6, 4),
        )
        .await
    }
}
