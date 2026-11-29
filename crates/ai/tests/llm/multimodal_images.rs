// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::File;
use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, Int32Array, StringArray};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::Float32Type;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::functions::encoding::expr_fn::decode;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext, lit};
use datafusion_ai::llm::{OpenAiHttpBackend, OpenAiHttpConfig};
use datafusion_ai::{AiErrorType, ObjectStoreMediaResolver, llm_provider_registry};
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use super::harness;

fn baseline_jpeg_dimensions(jpeg: &[u8]) -> (u32, u32) {
    assert!(jpeg.ends_with(b"\xff\xd9"), "JPEG is missing EOI");
    let mut segments = jpeg.strip_prefix(b"\xff\xd8").expect("JPEG is missing SOI");
    loop {
        assert_eq!(segments[0], 0xff);
        let marker = segments[1];
        assert_ne!(marker, 0xda, "JPEG scan starts without a baseline SOF");
        let size = usize::from(u16::from_be_bytes([segments[2], segments[3]]));
        if marker == 0xc0 {
            let frame = &segments[4..2 + size];
            assert_eq!(frame[0], 8, "baseline samples must have 8-bit precision");
            let height = u16::from_be_bytes([frame[1], frame[2]]);
            let width = u16::from_be_bytes([frame[3], frame[4]]);
            return (u32::from(width), u32::from(height));
        }
        segments = &segments[2 + size..];
    }
}

async fn assert_resized_jpeg(
    ctx: &SessionContext,
    url: &Value,
    source: (u32, u32),
) -> Result<()> {
    let encoded = url
        .as_str()
        .and_then(|uri| uri.strip_prefix("data:image/jpeg;base64,"))
        .expect("expected a JPEG data URI");
    let decoded = ctx
        .read_empty()?
        .select(vec![decode(lit(encoded), lit("base64"))])?
        .collect()
        .await?;
    let bytes = decoded[0].column(0).as_binary::<i32>().value(0);
    let (width, height) = baseline_jpeg_dimensions(bytes);
    assert!(width > 0 && height > 0);
    let edge = width.max(height);
    assert_eq!(edge, 64);
    let (source_width, source_height) = source;
    let source_edge = source_width.max(source_height);
    assert!((width * source_edge).abs_diff(source_width * edge) <= source_edge);
    assert!((height * source_edge).abs_diff(source_height * edge) <= source_edge);
    Ok(())
}

#[tokio::test]
async fn parquet_sql_transcodes_images_for_embed_rerank_and_vlm() -> Result<()> {
    const JPEG: &[u8] = include_bytes!("fixtures/resize-81x120.jpeg");
    const PNG: &[u8] = include_bytes!("fixtures/downsample-96x48.png");
    let sources = [baseline_jpeg_dimensions(JPEG), (96, 48)];
    assert_eq!(sources[0], (81, 120));

    let directory = tempfile::tempdir()?;
    let save_image = |name, bytes| -> Result<ListingTableUrl> {
        let path = directory.path().join(name);
        std::fs::write(&path, bytes)?;
        ListingTableUrl::parse(path.to_str().unwrap())
    };
    let jpeg = save_image("source.jpeg", JPEG)?;
    let png = save_image("source.png", PNG)?;
    let captions = ["jpeg caption", "png caption", "bad uri", "text only"];
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("caption", Arc::new(StringArray::from(captions.to_vec()))),
        (
            "image",
            Arc::new(StringArray::from(vec![
                Some(jpeg.as_str()),
                Some(png.as_str()),
                Some("not a URI"),
                None,
            ])),
        ),
    ])?;
    let path = directory.path().join("t.parquet");
    let mut writer = ArrowWriter::try_new(File::create(&path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let key = "multimodal-image-test-key";
    let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
        base_url: format!("http://{}/v1", listener.local_addr()?),
        api_key: Some(key.into()),
        api_key_env: None,
        ca_cert_pem: None,
    })?;
    let runtime = Arc::new(RuntimeEnv::default());
    let resolver =
        ObjectStoreMediaResolver::new(Arc::clone(&runtime.object_store_registry));
    let ctx = harness::test_context_with_runtime(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_extension(Arc::new(resolver)),
        runtime,
    );
    llm_provider_registry(&ctx.state())
        .unwrap()
        .register("http", Arc::new(backend))?;
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default())
        .await?;

    let serve = async {
        let mut requests = [0; 3];
        let mut vision_rows = [0; 2];
        for _ in 0..4 {
            let (endpoint, body, socket) = super::read_http_request(&listener, key).await;
            let response = match endpoint.as_str() {
                "/v1/embeddings" => {
                    requests[0] += 1;
                    assert_eq!(body["model"], "e");
                    let inputs = body["input"].as_array().unwrap();
                    assert_eq!(inputs.len(), 3);
                    for (row, input) in inputs[..2].iter().enumerate() {
                        assert_eq!(input.as_object().unwrap().len(), 2);
                        assert_eq!(input["text"], captions[row]);
                        assert_resized_jpeg(&ctx, &input["image"], sources[row]).await?;
                    }
                    assert_eq!(inputs[2], json!({"text": captions[3]}));
                    json!({"data":[
                        {"index":0,"embedding":[1,2]},
                        {"index":1,"embedding":[3,4]},
                        {"index":2,"embedding":[5,6]}
                    ]})
                }
                "/v1/rerank" => {
                    requests[1] += 1;
                    assert_eq!(body["model"], "r");
                    assert_eq!(body["query"], "rank the images");
                    let documents = body["documents"].as_array().unwrap();
                    assert_eq!(documents.len(), 2);
                    for (doc, source) in documents.iter().zip(sources) {
                        assert_eq!(doc.as_object().unwrap().len(), 1);
                        assert_resized_jpeg(&ctx, &doc["image"], source).await?;
                    }
                    json!({"results":[
                        {"index":1,"relevance_score":0.75},
                        {"index":0,"relevance_score":0.25}
                    ]})
                }
                "/v1/chat/completions" => {
                    requests[2] += 1;
                    assert_eq!(body["model"], "v");
                    let messages = body["messages"].as_array().unwrap();
                    assert_eq!(messages.len(), 1);
                    assert_eq!(messages[0]["role"], "user");
                    let content = messages[0]["content"].as_array().unwrap();
                    assert_eq!(content.len(), 2);
                    assert_eq!(content[0]["type"], "text");
                    assert_eq!(content[1]["type"], "image_url");
                    let prompt = content[0]["text"].as_str().unwrap();
                    let row = captions[..2]
                        .iter()
                        .position(|caption| *caption == prompt)
                        .expect("unexpected vision request");
                    vision_rows[row] += 1;
                    assert_resized_jpeg(
                        &ctx,
                        &content[1]["image_url"]["url"],
                        sources[row],
                    )
                    .await?;
                    json!({"choices":[{"message":{"content": format!("{prompt} answer")}}]})
                }
                _ => panic!("unexpected inference endpoint {endpoint}"),
            };
            super::write_http_response(socket, &response.to_string()).await;
        }
        assert_eq!(requests, [1, 1, 2]);
        assert_eq!(vision_rows, [1, 1]);
        Ok(requests.into_iter().sum::<usize>())
    };
    let run = harness::run(
        &ctx,
        r#"SELECT
            embed(caption, image, 'e', '{"provider":"http","dimension":2,"on_error":"envelope",
                "image_max_edge":64,"image_output_format":"jpeg"}') AS vec,
            rerank('rank the images', image, 'r', '{"provider":"http","candidate_type":"media",
                "on_error":"envelope","image_max_edge":64,"image_output_format":"jpeg"}') AS score,
            vlm(caption, image, 'v', '{"provider":"http","on_error":"envelope",
                "image_max_edge":64,"image_output_format":"jpeg"}') AS answer
        FROM t ORDER BY id"#,
    );
    let ((plan, batches), received) =
        tokio::time::timeout(Duration::from_secs(10), async {
            tokio::try_join!(run, serve)
        })
        .await
        .expect("SQL query and loopback server must finish")?;
    assert_eq!(harness::metric(plan.as_ref(), "llm_requests"), received);
    let output = concat_batches(&plan.schema(), &batches)?;
    assert_eq!(output.num_rows(), batch.num_rows());
    for (index, name) in ["vec", "score", "answer"].into_iter().enumerate() {
        let schema = output.schema();
        let field = schema.field(index);
        assert_eq!(field.name(), name);
        field.try_extension_type::<AiErrorType>()?;
        let envelope = output.column(index).as_struct();
        assert!(envelope.column(0).is_null(2));
        let codes = envelope.column(1).as_string::<i32>();
        let messages = envelope.column(2).as_string::<i32>();
        assert_eq!(codes.value(2), "PERMANENT_HTTP");
        assert!(messages.value(2).contains("invalid object store media URI"));
        for row in [0, 1, 3] {
            assert!(
                codes.is_null(row) && messages.is_null(row),
                "{name} row {row} has an unexpected error: {:?}",
                messages.iter().nth(row).flatten()
            );
        }
        assert_eq!(
            envelope.column(3).as_boolean().iter().collect::<Vec<_>>(),
            [None, None, Some(false), None]
        );
    }
    let values = output.column(0).as_struct().column(0).as_fixed_size_list();
    assert_eq!(values.value_length(), 2);
    let vectors: Vec<_> = values
        .iter()
        .map(|value| {
            value.map(|value| value.as_primitive::<Float32Type>().values().to_vec())
        })
        .collect();
    assert_eq!(
        vectors,
        [
            Some(vec![1., 2.]),
            Some(vec![3., 4.]),
            None,
            Some(vec![5., 6.])
        ]
    );
    let scores = output
        .column(1)
        .as_struct()
        .column(0)
        .as_primitive::<Float32Type>();
    assert_eq!(
        scores.iter().collect::<Vec<_>>(),
        [Some(0.25), Some(0.75), None, None]
    );
    let answers = output.column(2).as_struct().column(0).as_string::<i32>();
    assert_eq!(
        answers.iter().collect::<Vec<_>>(),
        [
            Some("jpeg caption answer"),
            Some("png caption answer"),
            None,
            None
        ]
    );
    Ok(())
}
