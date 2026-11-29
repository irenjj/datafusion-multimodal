// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, Int32Array, StringArray, StructArray, UInt64Array,
    new_empty_array, new_null_array,
};
use datafusion::arrow::datatypes::{DataType, Field, Float32Type, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_ai::llm::{LlmExec, TaskKind};
#[cfg(feature = "http")]
use datafusion_ai::llm_provider_registry;
use datafusion_ai::{
    AiErrorType, MediaRef, MediaRefType, MediaResolver, ResolvedMedia,
    session_context_with_ai_config,
};

use super::harness;

#[derive(Debug, Default)]
struct CountingResolver(AtomicUsize);

#[async_trait]
impl MediaResolver for CountingResolver {
    async fn resolve(&self, _: &MediaRef, _: Option<u64>) -> Result<ResolvedMedia> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(ResolvedMedia {
            bytes: b"image".as_slice().into(),
            mime: Some("image/png".into()),
            etag: None,
        })
    }
}

fn context() -> (SessionContext, Arc<CountingResolver>) {
    let resolver = Arc::new(CountingResolver::default());
    let ctx = session_context_with_ai_config(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_extension(Arc::new(resolver.clone() as Arc<dyn MediaResolver>)),
    );
    (ctx, resolver)
}

#[tokio::test]
async fn rerank_rejects_h264_media_before_resolving() -> Result<()> {
    let (ctx, resolver) = context();
    let candidate = MediaRefType::field("candidate", false)?;
    let DataType::Struct(fields) = candidate.data_type() else {
        unreachable!("df.media_ref storage must be a struct");
    };
    let media = StructArray::new(
        fields.clone(),
        vec![
            Arc::new(StringArray::from(vec!["memory://test/clip.mp4"])),
            Arc::new(UInt64Array::from(vec![32])),
            Arc::new(UInt64Array::from(vec![5])),
            new_null_array(&DataType::Utf8, 1),
            Arc::new(StringArray::from(vec!["video/h264"])),
        ],
        None,
    );
    ctx.register_batch(
        "t",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![candidate])),
            vec![Arc::new(media)],
        )?,
    )?;
    let (plan, batches) = harness::run(
        &ctx,
        r#"SELECT rerank('q', candidate, 'm', '{"candidate_type":"media","on_error":"envelope",
            "image_max_edge":64,"image_output_format":"jpeg"}') AS score FROM t"#,
    )
    .await?;
    plan.schema().field(0).try_extension_type::<AiErrorType>()?;
    assert_eq!(batches[0].num_rows(), 1);
    let envelope = batches[0].column(0).as_struct();
    assert!(envelope.column(0).is_null(0));
    assert!(envelope.column(1).is_valid(0));
    assert!(
        envelope
            .column(2)
            .as_string::<i32>()
            .value(0)
            .contains("video samples require decoding")
    );
    assert_eq!(
        envelope.column(3).as_boolean().iter().next(),
        Some(Some(false))
    );
    assert_eq!(resolver.0.load(Ordering::Relaxed), 0);
    assert_eq!(harness::metric(plan.as_ref(), "llm_requests"), 0);
    Ok(())
}

#[tokio::test]
async fn embed_and_rerank_plan_for_supported_candidate_and_media_types() -> Result<()> {
    let (ctx, resolver) = context();
    for item in [
        Field::new("candidate", DataType::Utf8, true),
        Field::new("candidate", DataType::LargeUtf8, true),
        Field::new("candidate", DataType::Utf8View, true),
        MediaRefType::field("candidate", true)?,
    ] {
        let item = Arc::new(item);
        for field in [
            Arc::clone(&item),
            Arc::new(Field::new(
                "candidate",
                DataType::List(Arc::clone(&item)),
                true,
            )),
            Arc::new(Field::new(
                "candidate",
                DataType::LargeList(Arc::clone(&item)),
                true,
            )),
            Arc::new(Field::new(
                "candidate",
                DataType::FixedSizeList(Arc::clone(&item), 1),
                true,
            )),
        ] {
            ctx.deregister_table("t")?;
            ctx.register_batch(
                "t",
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Arc::clone(&field)])),
                    vec![new_empty_array(field.data_type())],
                )?,
            )?;
            let plan = ctx
                .sql(r#"SELECT embed(NULL, candidate, 'm', '{"dimension":2,"image_max_edge":16}') FROM t"#)
                .await?
                .create_physical_plan()
                .await?;
            assert!(
                harness::exec_nodes(plan.as_ref())[0]
                    .downcast_ref::<LlmExec>()
                    .unwrap()
                    .media()
                    .is_some()
            );

            let is_ref = matches!(item.data_type(), DataType::Struct(_));
            for options in [
                "{}",
                r#"{"candidate_type":"text"}"#,
                r#"{"candidate_type":"media"}"#,
            ] {
                let sql =
                    format!("SELECT rerank('q', candidate, 'm', '{options}') FROM t");
                let force_media = options.contains("\"media\"");
                if !is_ref && !force_media && field.data_type().is_list() {
                    harness::assert_plan_error(&ctx, &sql, &["candidate"]).await;
                    continue;
                }
                let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
                assert_eq!(plan.schema().field(0).data_type(), &DataType::Float32);
                assert!(plan.schema().field(0).is_nullable());
                let exec = harness::exec_nodes(plan.as_ref())[0]
                    .downcast_ref::<LlmExec>()
                    .unwrap();
                assert_eq!(exec.task_kind(), TaskKind::Rerank);
                assert_eq!(exec.media().is_some(), is_ref || force_media);
                assert_eq!(exec.candidate().is_some(), !is_ref && !force_media);
            }
        }
    }
    let envelope = ctx
        .sql(r#"SELECT rerank('q', 'doc', 'm', '{"on_error":"envelope"}') AS score"#)
        .await?;
    assert_eq!(
        envelope.schema().field(0).as_ref(),
        &AiErrorType::new(DataType::Float32).field("score", false)?
    );
    assert_eq!(resolver.0.load(Ordering::Relaxed), 0);
    Ok(())
}

#[tokio::test]
async fn embed_and_rerank_reject_invalid_signatures_and_options() -> Result<()> {
    let (ctx, _) = context();
    let legacy = ctx
        .sql(r#"SELECT embed('q', 'm', '{"dimension":2}')"#)
        .await?;
    assert_eq!(
        legacy.schema().field(0).data_type(),
        &DataType::FixedSizeList(
            Arc::new(Field::new_list_field(DataType::Float32, false)),
            2
        )
    );
    ctx.sql(r#"SELECT embed('q', 'memory://asset', 'm', '{"dimension":2}')"#)
        .await?;
    for (sql, expected) in [
        ("SELECT embed('q', 'm')", "embed"),
        ("SELECT embed('q', 'm', '{}', 'x', '{}')", "embed"),
        ("SELECT embed('q', 'memory://asset', 'm')", "options_json"),
        ("SELECT rerank('q', 'doc', 'm')", "rerank"),
        ("SELECT rerank('q', 'doc', 'm', '{}', '{}')", "rerank"),
        ("SELECT rerank('q', 42, 'm', '{}')", "candidate"),
        (
            r#"SELECT rerank('q', 42, 'm', '{"candidate_type":"media"}')"#,
            "media",
        ),
        (
            r#"SELECT rerank('q', 'doc', 'm', '{"candidate_type":"other"}')"#,
            "candidate_type",
        ),
        (
            r#"SELECT rerank('q', 'doc', 'm', '{"candidate_type":null}')"#,
            "candidate_type",
        ),
        (
            r#"SELECT llm('q', 'm', '{"candidate_type":"media"}')"#,
            "candidate_type",
        ),
        (
            r#"SELECT vlm('q', 'uri', 'm', '{"candidate_type":"media"}')"#,
            "candidate_type",
        ),
        (
            r#"SELECT embed('q', 'm', '{"dimension":2,"candidate_type":"media"}')"#,
            "candidate_type",
        ),
        (
            r#"SELECT rerank('q', 'doc', 'm', '{"image_max_edge":16}')"#,
            "image_max_edge",
        ),
    ] {
        harness::assert_plan_error(&ctx, sql, &[expected]).await;
    }
    for (field, value) in [
        ("response_schema", "null"),
        ("schema_mode", "\"strict\""),
        ("schema_retries", "0"),
        ("dimension", "2"),
        ("send_dimensions", "false"),
    ] {
        let sql = format!("SELECT rerank('q', 'doc', 'm', '{{\"{field}\":{value}}}')");
        harness::assert_plan_error(&ctx, &sql, &[field]).await;
    }
    Ok(())
}

#[tokio::test]
async fn unused_limited_and_null_embedding_and_rerank_inputs_never_resolve_media()
-> Result<()> {
    let (ctx, resolver) = context();
    harness::register_text(&ctx, "t", &[Some("memory://test/asset")])?;
    let embed = r#"embed(text, text, 'm', '{"dimension":2}')"#;
    let rerank = r#"rerank(text, text, 'm', '{"candidate_type":"media"}')"#;
    for (sql, expected) in [
        (
            format!("SELECT id FROM (SELECT id, {embed}, {rerank} FROM t)"),
            1,
        ),
        (format!("SELECT {embed}, {rerank} FROM t LIMIT 0"), 0),
        (
            r#"SELECT embed(NULL, NULL, 'm', '{"dimension":2}'),
            rerank(NULL, text, 'm', '{"candidate_type":"media"}'),
            rerank(text, NULL, 'm', '{"candidate_type":"media"}') FROM t"#
                .into(),
            1,
        ),
    ] {
        let (plan, batches) = harness::run(&ctx, &sql).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            expected,
            "{sql}"
        );
        assert_eq!(harness::metric(plan.as_ref(), "llm_requests"), 0, "{sql}");
        assert_eq!(resolver.0.load(Ordering::Relaxed), 0, "{sql}");
        if sql.contains("NULL") {
            assert!(batches[0].columns().iter().all(|value| value.is_null(0)));
        }
    }
    Ok(())
}

#[tokio::test]
async fn partial_limit_pushdown_reads_and_submits_only_one_grouped_row() -> Result<()> {
    for sql in [
        r#"SELECT rerank('q', images, 'm', '{"candidate_type":"media"}') FROM t LIMIT 1"#,
        r#"SELECT embed('q', images, 'm', '{"dimension":2}') FROM t LIMIT 1"#,
    ] {
        let (ctx, resolver) = context();
        ctx.register_batch(
            "t",
            RecordBatch::try_from_iter([(
                "images",
                Arc::new(StringArray::from(vec![
                    "memory://test/a",
                    "memory://test/b",
                    "memory://test/c",
                ])) as ArrayRef,
            )])?,
        )?;
        let (plan, batches) = harness::run(&ctx, sql).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1,
            "{sql}"
        );
        assert_eq!(resolver.0.load(Ordering::Relaxed), 1, "{sql}");
        assert_eq!(harness::metric(plan.as_ref(), "llm_requests"), 1, "{sql}");
    }
    Ok(())
}

#[tokio::test]
async fn rerank_deduplicates_both_expressions_and_keeps_candidate_columns() -> Result<()>
{
    let (ctx, _) = context();
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([
            ("unused", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef),
            ("first", Arc::new(StringArray::from(vec!["q a", "b"]))),
            ("second", Arc::new(StringArray::from(vec!["a", "q b"]))),
        ])?,
    )?;
    let (plan, batches) = harness::run(
        &ctx,
        r#"SELECT
        rerank('q', first, 'm', '{}') AS r1, rerank('q', first, 'm', '{}') AS r2,
        rerank('q', second, 'm', '{}'), rerank('other', first, 'm', '{}') FROM t"#,
    )
    .await?;
    assert_eq!(harness::exec_nodes(plan.as_ref()).len(), 3);
    assert_eq!(harness::metric(plan.as_ref(), "llm_requests"), 3);
    assert_eq!(harness::metric(plan.as_ref(), "llm_requests::default"), 3);
    assert_eq!(harness::metric(plan.as_ref(), "llm_retries"), 0);
    assert_eq!(harness::metric(plan.as_ref(), "submitted_prompts"), 6);
    let columns: Vec<Vec<_>> = (0..4)
        .map(|index| {
            batches
                .iter()
                .flat_map(|batch| {
                    batch.column(index).as_primitive::<Float32Type>().iter()
                })
                .collect()
        })
        .collect();
    assert_eq!(
        columns,
        [
            vec![Some(1.0), Some(0.0)],
            vec![Some(1.0), Some(0.0)],
            vec![Some(0.0), Some(1.0)],
            vec![Some(0.0), Some(0.0)]
        ]
    );
    Ok(())
}

#[cfg(feature = "http")]
#[tokio::test]
async fn parquet_sql_reranks_and_embeds_images_over_http() -> Result<()> {
    use std::fs::File;
    use std::time::Duration;

    use datafusion::prelude::ParquetReadOptions;
    use datafusion_ai::llm::{OpenAiHttpBackend, OpenAiHttpConfig};
    use parquet::arrow::ArrowWriter;
    use serde_json::json;
    use tokio::net::TcpListener;

    let (ctx, resolver) = context();
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("t.parquet");
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec![
                Some("first"),
                Some("best"),
                None,
                None,
            ])),
        ),
        (
            "img",
            Arc::new(StringArray::from(vec![
                Some("memory://test/a"),
                None,
                Some("memory://test/b"),
                None,
            ])),
        ),
    ])?;
    let mut writer = ArrowWriter::try_new(File::create(&path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default())
        .await?;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let key = "parquet-rerank-embed-test-key";
    llm_provider_registry(&ctx.state()).unwrap().register(
        "http",
        Arc::new(OpenAiHttpBackend::try_new(OpenAiHttpConfig {
            base_url: format!("http://{}/v1", listener.local_addr()?),
            api_key: Some(key.into()),
            api_key_env: None,
            ca_cert_pem: None,
        })?),
    )?;
    let serve = async {
        let (endpoint, body, socket) = super::read_http_request(&listener, key).await;
        assert_eq!(endpoint, "/v1/rerank");
        assert_eq!(
            body,
            json!({"model":"m", "query":"q", "documents":["first","best"]})
        );
        super::write_http_response(socket, r#"{"results":[{"index":1,"relevance_score":0.75},{"index":0,"relevance_score":0.25}]}"#).await;
        let (endpoint, body, socket) = super::read_http_request(&listener, key).await;
        assert_eq!(endpoint, "/v1/embeddings");
        assert_eq!(
            body,
            json!({"model":"m", "input":[
                {"text":"first","image":"data:image/png;base64,aW1hZ2U="},
                {"text":"best"}, {"image":"data:image/png;base64,aW1hZ2U="}
            ]})
        );
        super::write_http_response(socket, r#"{"data":[{"index":2,"embedding":[3,4]},{"index":0,"embedding":[1,2]},{"index":1,"embedding":[2,3]}]}"#).await;
    };
    let query = async {
        let (_, scores) = harness::run(&ctx, r#"SELECT rerank('q', text, 'm', '{"provider":"http"}') FROM t ORDER BY 1 DESC NULLS LAST LIMIT 1"#).await?;
        let (_, embeddings) = harness::run(&ctx, r#"SELECT embed(text, img, 'm', '{"dimension":2,"provider":"http"}') FROM t ORDER BY id"#).await?;
        Ok::<_, datafusion::common::DataFusionError>((scores, embeddings))
    };
    let (query, ()) = tokio::time::timeout(Duration::from_secs(8), async {
        tokio::join!(query, serve)
    })
    .await
    .unwrap();
    let (scores, embeddings) = query?;
    assert_eq!(
        scores[0].column(0).as_primitive::<Float32Type>().values(),
        &[0.75]
    );
    let values: Vec<_> = embeddings
        .iter()
        .flat_map(|batch| {
            batch.column(0).as_fixed_size_list().iter().map(|value| {
                value.map(|value| value.as_primitive::<Float32Type>().values().to_vec())
            })
        })
        .collect();
    assert_eq!(
        values,
        [
            Some(vec![1.0, 2.0]),
            Some(vec![2.0, 3.0]),
            Some(vec![3.0, 4.0]),
            None
        ]
    );
    assert_eq!(resolver.0.load(Ordering::Relaxed), 2);
    Ok(())
}
