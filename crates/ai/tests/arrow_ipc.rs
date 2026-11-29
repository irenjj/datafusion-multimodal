// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(unix, feature = "session"))]

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryBuilder, ListBuilder, StringArray, StringBuilder,
    UInt32Array,
};
use arrow::datatypes::{Float32Type, UInt32Type};
use arrow::record_batch::RecordBatch;
use datafusion_ai::ObjectStoreMediaResolver;
use datafusion_common::Result;
use datafusion_physical_plan::execute_stream;
use futures::{StreamExt, poll};
use url::Url;

#[path = "fixtures/arrow_ipc.rs"]
mod fixture;

use fixture::{Sidecar, query, wait_for};

#[tokio::test]
async fn sql_sends_ordered_binary_media_and_handles_all_four_tasks() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (context, _) = sidecar.session()?;
    let resolver = ObjectStoreMediaResolver::new(Arc::clone(
        &context.runtime_env().object_store_registry,
    ));
    context
        .state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(resolver));
    let mut media = ListBuilder::new(BinaryBuilder::new());
    let mut locations = ListBuilder::new(StringBuilder::new());
    for (name, bytes) in [
        ("first.jpg", b"\xff\xd8\xff\x00\xff\xd9".as_slice()),
        ("second.jpg", b"\xff\xd8\xff\x01\xff\xd9".as_slice()),
        ("clip.mp4", b"\0\0\0\x18ftypisom\0\0\0\0isommp42".as_slice()),
    ] {
        media.values().append_value(bytes);
        let path = sidecar.directory.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        locations
            .values()
            .append_value(Url::from_file_path(path).unwrap());
    }
    media.append(true);
    locations.append(true);
    context.register_batch(
        "media_inputs",
        RecordBatch::try_from_iter([
            ("parts", Arc::new(media.finish()) as ArrayRef),
            ("locations", Arc::new(locations.finish())),
        ])?,
    )?;

    let vision = query(
        &context,
        r#"SELECT vlm('{"label":"image and video"}', parts, 'echo',
          '{"provider":"ipc","system_message":"Describe the inputs.","response_schema":
            {"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}}')
          FROM media_inputs"#,
    ).await?;
    let label = vision.column(0).as_struct().column(0).as_string::<i32>();
    assert_eq!(label.value(0), "image and video");

    let text = query(
        &context,
        r#"SELECT
        llm('hello', 'echo', '{"provider":"ipc"}'),
        embed('hello', 'echo', '{"provider":"ipc","dimension":1024}'),
        rerank('needle', 'needle found', 'echo', '{"provider":"ipc"}')
    "#,
    )
    .await?;
    assert_eq!(text.column(0).as_string::<i32>().value(0), "hello");
    let embedding = text.column(1).as_fixed_size_list();
    assert_eq!(embedding.value_length(), 1024);
    assert_eq!(
        embedding.value(0).as_primitive::<Float32Type>().values(),
        &[1.0; 1024]
    );
    assert_eq!(text.column(2).as_primitive::<Float32Type>().value(0), 1.0);

    let multimodal = query(&context, r#"SELECT
        embed(NULL, parts, 'media-embed', '{"provider":"ipc","dimension":4}'),
        rerank('needle', locations, 'media-rerank', '{"provider":"ipc","candidate_type":"media"}')
        FROM media_inputs
    "#).await?;
    assert_eq!(
        multimodal
            .column(0)
            .as_fixed_size_list()
            .value(0)
            .as_primitive::<Float32Type>()
            .values(),
        &[1.0; 4]
    );
    assert_eq!(
        multimodal.column(1).as_primitive::<Float32Type>().value(0),
        0.0
    );
    Ok(())
}

#[tokio::test]
async fn sql_preserves_row_error_envelopes_within_a_python_batch() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (context, _) = sidecar.session()?;
    context.register_batch(
        "documents",
        RecordBatch::try_from_iter([
            ("id", Arc::new(UInt32Array::from(vec![0, 1])) as ArrayRef),
            (
                "candidate",
                Arc::new(StringArray::from(vec!["needle found", "bad document"])),
            ),
        ])?,
    )?;
    let result = query(
        &context,
        r#"SELECT id,
        rerank('needle', candidate, 'row-errors',
          '{"provider":"ipc","batch_size":2,"on_error":"envelope","max_retries":0}')
        FROM documents ORDER BY id
    "#,
    )
    .await?;
    assert_eq!(
        result.column(0).as_primitive::<UInt32Type>().values(),
        &[0, 1]
    );
    let envelope = result.column(1).as_struct();
    let values = envelope.column(0).as_primitive::<Float32Type>();
    assert_eq!(values.value(0), 1.0);
    assert!(values.is_null(1));
    let code = envelope.column(1).as_string::<i32>();
    assert!(code.is_null(0));
    assert_eq!(code.value(1), "PERMANENT_HTTP");
    let message = envelope.column(2).as_string::<i32>();
    assert!(message.is_null(0));
    assert_eq!(message.value(1), "document rejected");
    let retryable = envelope.column(3).as_boolean();
    assert!(retryable.is_null(0));
    assert!(!retryable.value(1));
    Ok(())
}

#[tokio::test]
async fn dropping_sql_stream_closes_python_socket_and_returns_permits() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (context, registry) = sidecar.session()?;
    let plan = context
        .sql(r#"SELECT llm('waiting', 'cancel', '{"provider":"ipc","inflight_limit":1,"max_retries":0}')"#)
        .await?
        .create_physical_plan()
        .await?;
    let mut stream = execute_stream(Arc::clone(&plan), context.task_ctx())?;
    assert!(poll!(stream.next()).is_pending());
    wait_for(|| sidecar.directory.path().join("started").exists()).await;
    assert_eq!(registry.available_permits("ipc"), Some(0));

    drop(stream);
    wait_for(|| sidecar.directory.path().join("cancelled").exists()).await;
    wait_for(|| registry.available_permits("ipc") == Some(1)).await;

    // Running the same plan checks its operator permit as well as the registry's.
    let mut again = execute_stream(plan, context.task_ctx())?;
    let batch = tokio::time::timeout(Duration::from_secs(5), again.next())
        .await
        .expect("operator permit was not returned")
        .expect("re-running plan should return one batch")?;
    assert_eq!(batch.column(0).as_string::<i32>().value(0), "waiting");
    Ok(())
}
