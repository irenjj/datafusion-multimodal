// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(feature = "http")]

use std::time::Duration;

use bytes::Bytes;
use datafusion_ai::ResolvedMedia;
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmEmbedInput, LlmMultimodalEmbedRequest, LlmOptions,
    OpenAiHttpBackend, OpenAiHttpConfig,
};
use datafusion_common::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::time::timeout;

const VIDEO: &[u8] = b"\x00\x01\xfe";
const IMAGE: &[u8] = b"image";
const VIDEO_URL: &str = "data:video/mp4;base64,AAH+";
const IMAGE_URL: &str = "data:image/png;base64,aW1hZ2U=";
const DEADLINE: Duration = Duration::from_secs(8);

fn media(bytes: &'static [u8], mime: &str) -> ResolvedMedia {
    ResolvedMedia {
        bytes: Bytes::from_static(bytes),
        mime: Some(mime.into()),
        etag: None,
    }
}

async fn bind() -> Result<(TcpListener, OpenAiHttpBackend)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
        base_url: format!("http://{}/v1", listener.local_addr()?),
        api_key: None,
        api_key_env: None,
        ca_cert_pem: None,
    })?;
    Ok((listener, backend))
}

async fn serve(
    listener: &TcpListener,
    request_line: &str,
    expected: Value,
    response: &str,
) {
    let (socket, _) = listener.accept().await.unwrap();
    let mut socket = BufReader::new(socket);
    let mut line = String::new();
    socket.read_line(&mut line).await.unwrap();
    assert_eq!(line.trim_end(), request_line);
    let mut length = None;
    loop {
        line.clear();
        assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut raw_body = vec![0; length.unwrap()];
    socket.read_exact(&mut raw_body).await.unwrap();
    assert_eq!(raw_body, serde_json::to_vec(&expected).unwrap());
    let reply = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
        response.len(),
    );
    socket.get_mut().write_all(reply.as_bytes()).await.unwrap();
}

fn text_block(text: &str) -> Value {
    json!({"type":"text", "text":text})
}

fn video_block() -> Value {
    json!({"type":"video_url", "video_url":{"url":VIDEO_URL}})
}

fn image_block() -> Value {
    json!({"type":"image_url", "image_url":{"url":IMAGE_URL}})
}

#[tokio::test]
async fn multimodal_embedding_posts_ordered_video_blocks_and_legacy_image_bytes()
-> Result<()> {
    let (listener, backend) = bind().await?;
    let request = LlmMultimodalEmbedRequest {
        inputs: vec![
            LlmEmbedInput {
                text: Some("mixed".into()),
                media: vec![
                    media(IMAGE, "image/png"),
                    media(VIDEO, "video/mp4"),
                    media(IMAGE, "image/png"),
                ],
            },
            LlmEmbedInput {
                text: Some("legacy".into()),
                media: vec![media(IMAGE, "image/png")],
            },
        ],
        model: "m".into(),
        options: LlmOptions {
            dimension: Some(2),
            ..Default::default()
        }
        .into(),
    };
    let expected = json!({
        "model":"m",
        "input":[
            [text_block("mixed"), image_block(), video_block(), image_block()],
            {"text":"legacy","image":IMAGE_URL},
        ],
    });
    let (result, ()) = timeout(DEADLINE, async {
        tokio::join!(
            backend.embed_multimodal(request, CancellationToken::new()),
            serve(
                &listener,
                "POST /v1/embeddings HTTP/1.1",
                expected,
                r#"{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}]}"#,
            ),
        )
    }).await.unwrap();
    let result = result.unwrap();
    assert_eq!(result.outputs[0].as_ref().unwrap(), &[1.0, 2.0]);
    assert_eq!(result.outputs[1].as_ref().unwrap(), &[3.0, 4.0]);
    Ok(())
}

#[cfg(feature = "session")]
#[tokio::test]
async fn vlm_sql_posts_mp4_as_video_and_keeps_the_image_request_byte_for_byte()
-> Result<()> {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, AsArray, ListBuilder, StringArray, StringBuilder};
    use arrow::record_batch::RecordBatch;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_ai::llm::LlmProviderRegistry;
    use datafusion_ai::{ObjectStoreMediaResolver, SessionStateBuilderAiExt};
    use datafusion_execution::runtime_env::RuntimeEnv;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{Attribute, ObjectStore, PutOptions};

    let (listener, backend) = bind().await?;
    let runtime = Arc::new(RuntimeEnv::default());
    let store = Arc::new(InMemory::new());
    for (name, content, mime) in [
        ("clip.mp4", VIDEO, "video/mp4"),
        ("image.png", IMAGE, "image/png"),
    ] {
        let mut options = PutOptions::default();
        options
            .attributes
            .insert(Attribute::ContentType, mime.into());
        store
            .put_opts(
                &Path::from(name),
                Bytes::from_static(content).into(),
                options,
            )
            .await?;
    }
    runtime.register_object_store(&"memory://fixtures".parse().unwrap(), store);
    let resolver = Arc::new(ObjectStoreMediaResolver::new(Arc::clone(
        &runtime.object_store_registry,
    )));
    let registry = LlmProviderRegistry::empty_with_default("http");
    registry.register("http", Arc::new(backend))?;
    let ctx = SessionContext::new_with_state(
        SessionStateBuilder::new_with_default_features()
            .with_runtime_env(runtime)
            .with_config(SessionConfig::new().with_extension(resolver))
            .with_ai_registry(registry)
            .build(),
    );
    let mut list = ListBuilder::new(StringBuilder::new());
    for uri in ["memory://fixtures/image.png", "memory://fixtures/clip.mp4"] {
        list.values().append_value(uri);
    }
    list.append(true);
    ctx.register_batch(
        "media",
        RecordBatch::try_from_iter([
            ("items", Arc::new(list.finish()) as ArrayRef),
            (
                "image",
                Arc::new(StringArray::from(vec!["memory://fixtures/image.png"]))
                    as ArrayRef,
            ),
        ])?,
    )?;

    for (sql_media, blocks) in [
        ("items", vec![text_block("p"), image_block(), video_block()]),
        ("image", vec![text_block("p"), image_block()]),
    ] {
        let expected = json!({
            "messages":[{"role":"user", "content":blocks}],
            "model":"m","stream":false,"n":1
        });
        let query = async {
            ctx.sql(&format!(
                "SELECT vlm('p', {sql_media}, 'm', '{{}}') FROM media"
            ))
            .await?
            .collect()
            .await
        };
        let (batches, ()) = timeout(DEADLINE, async {
            tokio::try_join!(query, async {
                serve(
                    &listener,
                    "POST /v1/chat/completions HTTP/1.1",
                    expected,
                    r#"{"choices":[{"message":{"content":"done"}}]}"#,
                )
                .await;
                Ok(())
            },)
        })
        .await
        .unwrap()?;
        assert_eq!(batches[0].column(0).as_string::<i32>().value(0), "done");
    }
    Ok(())
}
