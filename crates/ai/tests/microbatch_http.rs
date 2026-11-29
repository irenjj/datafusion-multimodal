// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(feature = "http", feature = "session"))]

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BinaryBuilder, Int32Array, ListBuilder,
    StringArray,
};
use arrow::compute::concat_batches;
use arrow::datatypes::Float32Type;
use arrow::record_batch::RecordBatch;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_ai::llm::{LlmProviderRegistry, OpenAiHttpBackend, OpenAiHttpConfig};
use datafusion_ai::session_context_with_ai_registry;
use datafusion_common::{DataFusionError, Result};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

async fn read_request(listener: &TcpListener) -> (String, Vec<u8>, TcpStream) {
    let (socket, _) = listener.accept().await.unwrap();
    let mut reader = BufReader::new(socket);
    let mut request_line = String::new();
    reader.read_line(&mut request_line).await.unwrap();
    let mut length = None;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let (key, value) = line.split_once(':').unwrap();
        if key.eq_ignore_ascii_case("content-length") {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut body = vec![0; length.unwrap()];
    reader.read_exact(&mut body).await.unwrap();
    (request_line.trim_end().into(), body, reader.into_inner())
}

async fn loopback() -> Result<(SessionContext, TcpListener)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
        base_url: format!("http://{}/v1", listener.local_addr()?),
        api_key: Some("loopback-test".into()),
        api_key_env: None,
        ca_cert_pem: None,
    })?;
    let registry = LlmProviderRegistry::default();
    registry.register("http", Arc::new(backend))?;
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = session_context_with_ai_registry(config, registry);
    Ok((ctx, listener))
}

async fn round_trip(
    ctx: &SessionContext,
    sql: &str,
    listener: &TcpListener,
    count: usize,
    mut reply: impl FnMut(usize, &str, &[u8]) -> String,
) -> Result<RecordBatch> {
    let run = async {
        let df = ctx.sql(sql).await?;
        let schema = Arc::new(df.schema().as_arrow().clone());
        let batches = df.collect().await?;
        Ok::<_, DataFusionError>(concat_batches(&schema, &batches)?)
    };
    let serve = async {
        for request in 0..count {
            let (line, body, mut socket) = read_request(listener).await;
            let body = reply(request, &line, &body);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len(),
            );
            socket.write_all(response.as_bytes()).await?;
        }
        Ok::<_, DataFusionError>(())
    };
    let (output, ()) = timeout(Duration::from_secs(10), async {
        tokio::try_join!(run, serve)
    })
    .await
    .expect("SQL must issue the expected number of loopback HTTP requests")?;
    Ok(output)
}

fn rank_table(ctx: &SessionContext, queries: &[&str], docs: &[&str]) -> Result<()> {
    let ids = Int32Array::from_iter_values(0..i32::try_from(queries.len()).unwrap());
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([
            ("id", Arc::new(ids) as ArrayRef),
            ("query", Arc::new(StringArray::from_iter_values(queries))),
            ("doc", Arc::new(StringArray::from_iter_values(docs))),
        ])?,
    )?;
    Ok(())
}

#[tokio::test]
async fn rerank_http_groups_shared_queries_and_respects_the_byte_cap() -> Result<()> {
    let (ctx, listener) = loopback().await?;
    rank_table(
        &ctx,
        &["é", "x", "é", "é", "é", "x"],
        &["ab", "g", "cd", "z", "12345", "h"],
    )?;
    let expected: [(&str, &[&str], &[u32]); 3] = [
        ("é", &["ab", "cd"], &[1, 2]),
        ("é", &["z"], &[3]),
        ("x", &["g", "h"], &[5, 6]),
    ];
    let output = round_trip(
        &ctx,
        r#"SELECT rerank(query, doc, 'r', '{"provider":"http","batch_size":4,
            "max_batch_bytes":6,"inflight_limit":1,"on_error":"envelope"}')
            FROM t ORDER BY id"#,
        &listener,
        expected.len(),
        |i, line, body| {
            let (query, docs, scores) = expected[i];
            assert_eq!(line, "POST /v1/rerank HTTP/1.1");
            assert_eq!(
                serde_json::from_slice::<Value>(body).unwrap(),
                json!({"query":query,"model":"r","documents":docs})
            );
            let results: Vec<_> = scores
                .iter()
                .enumerate()
                .rev()
                .map(|(index, score)| json!({"index":index,"relevance_score":score}))
                .collect();
            json!({"results":results}).to_string()
        },
    )
    .await?;
    let envelope = output.column(0).as_struct();
    assert_eq!(
        envelope
            .column(0)
            .as_primitive::<Float32Type>()
            .iter()
            .collect::<Vec<_>>(),
        [Some(1.0), Some(5.0), Some(2.0), Some(3.0), None, Some(6.0)]
    );
    let messages = envelope.column(2).as_string::<i32>();
    assert!(messages.value(4).contains("max_batch_bytes 6"));
    assert_eq!(messages.null_count(), 5);
    Ok(())
}

#[tokio::test]
async fn rerank_http_bad_indices_and_scores_cannot_misalign_rows() -> Result<()> {
    let (ctx, listener) = loopback().await?;
    let cases = [
        ("missing-index", r#"{"relevance_score":2}"#, false),
        ("duplicate", r#"{"index":0,"relevance_score":2}"#, false),
        ("out-of-range", r#"{"index":2,"relevance_score":2}"#, false),
        ("too-few", "", false),
        (
            "too-many",
            r#"{"index":1,"relevance_score":2},{"index":2,"relevance_score":3}"#,
            false,
        ),
        ("nan", r#"{"index":1,"relevance_score":NaN}"#, false),
        ("inf", r#"{"index":1,"relevance_score":Infinity}"#, false),
        ("overflow", r#"{"index":1,"relevance_score":3.5e38}"#, true),
    ];
    let queries: Vec<_> = cases
        .iter()
        .flat_map(|(query, _, _)| [*query; 2])
        .chain(["valid"; 2])
        .collect();
    let docs = ["first", "second"].repeat(cases.len() + 1);
    rank_table(&ctx, &queries, &docs)?;
    let output = round_trip(
        &ctx,
        r#"SELECT rerank(query, doc, 'r', '{"provider":"http","batch_size":2,
            "inflight_limit":1,"on_error":"envelope","max_retries":0}')
            FROM t ORDER BY id"#,
        &listener,
        cases.len() + 1,
        |i, line, body| {
            assert_eq!(line, "POST /v1/rerank HTTP/1.1");
            let request: Value = serde_json::from_slice(body).unwrap();
            assert_eq!(request["documents"], json!(["first", "second"]));
            if let Some((query, entry, _)) = cases.get(i) {
                assert_eq!(request["query"], *query);
                let prefix = r#"{"results":[{"index":0,"relevance_score":1}"#;
                if entry.is_empty() {
                    format!("{prefix}]}}")
                } else {
                    format!("{prefix},{entry}]}}")
                }
            } else {
                assert_eq!(request["query"], "valid");
                r#"{"results":[{"index":1,"relevance_score":12},{"index":0,"relevance_score":11}]}"#.into()
            }
        },
    ).await?;
    let envelope = output.column(0).as_struct();
    let scores = envelope.column(0).as_primitive::<Float32Type>();
    let codes = envelope.column(1).as_string::<i32>();
    let messages = envelope.column(2).as_string::<i32>();
    for (index, (query, _, row_local)) in cases.into_iter().enumerate() {
        let first = 2 * index;
        if row_local {
            assert_eq!(scores.value(first), 1.0);
            assert!(codes.is_null(first));
            assert!(messages.value(first + 1).contains("finite number"));
        } else {
            assert!(scores.is_null(first), "{query}");
            assert_eq!(codes.value(first), "SCHEMA_MISMATCH", "{query}");
        }
        assert!(scores.is_null(first + 1), "{query}");
        assert_eq!(codes.value(first + 1), "SCHEMA_MISMATCH", "{query}");
        assert!(!messages.value(first + 1).is_empty(), "{query}");
    }
    assert_eq!(&scores.values()[cases.len() * 2..], &[11.0, 12.0]);
    assert!(codes.is_null(cases.len() * 2) && codes.is_null(cases.len() * 2 + 1));
    Ok(())
}

#[tokio::test]
async fn vlm_and_embed_keep_their_raw_http_body() -> Result<()> {
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
    const JPEG: &[u8] = b"\xff\xd8\xff\xd9";
    let (ctx, listener) = loopback().await?;
    let mut frames = ListBuilder::new(BinaryBuilder::new());
    frames.append_value([Some(PNG), Some(JPEG)]);
    ctx.register_batch(
        "vision",
        RecordBatch::try_from_iter([("frames", Arc::new(frames.finish()) as ArrayRef)])?,
    )?;
    ctx.register_batch(
        "embedding",
        RecordBatch::try_from_iter([
            (
                "prompt",
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ),
            ("image", Arc::new(BinaryArray::from(vec![Some(PNG), None]))),
        ])?,
    )?;
    for (suffix, use_max_batch_bytes) in [("", false), (r#","max_batch_bytes":14"#, true)]
    {
        for (sql, endpoint, expected, response, rows) in [
            (
                format!(
                    r#"SELECT vlm('é', frames, 'm', '{{"provider":"http","system_message":"system"{suffix}}}') FROM vision"#
                ),
                "POST /v1/chat/completions HTTP/1.1",
                concat!(
                    r#"{"messages":[{"content":"system","role":"system"},{"content":[{"text":"é","type":"text"},"#,
                    r#"{"image_url":{"url":"data:image/png;base64,iVBORw0KGgo="},"type":"image_url"},"#,
                    r#"{"image_url":{"url":"data:image/jpeg;base64,/9j/2Q=="},"type":"image_url"}],"role":"user"}],"model":"m","n":1,"stream":false}"#,
                ),
                r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                1,
            ),
            (
                format!(
                    r#"SELECT embed(prompt, image, 'm', '{{"provider":"http","dimension":2,"send_dimensions":true{suffix}}}') FROM embedding"#
                ),
                "POST /v1/embeddings HTTP/1.1",
                r#"{"dimensions":2,"input":[{"image":"data:image/png;base64,iVBORw0KGgo=","text":"a"},{"text":"b"}],"model":"m"}"#,
                r#"{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}]}"#,
                2,
            ),
        ] {
            let output = round_trip(&ctx, &sql, &listener, 1, |_, line, body| {
                assert_eq!(line, endpoint);
                assert_eq!(
                    body,
                    expected.as_bytes(),
                    "cap present: {use_max_batch_bytes}"
                );
                response.into()
            })
            .await?;
            assert_eq!(output.num_rows(), rows);
            assert_eq!(output.column(0).null_count(), 0);
        }
    }
    Ok(())
}
