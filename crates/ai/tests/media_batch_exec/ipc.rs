// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs;
use std::sync::Arc;

use arrow::datatypes::Float32Type;
use datafusion_ai::AiErrorType;

use super::{
    AsArray, CountingStore, DataType, Int32Type, JPEG, ObjectStoreExt, PNG, Path, Result,
    binary_lists, image_lists, input_batch, reference, resolver,
};

#[path = "../fixtures/mp4.rs"]
#[expect(dead_code, reason = "This suite uses only the MJPEG track fixture")]
mod mp4;
#[path = "../fixtures/arrow_ipc.rs"]
mod sidecar;

use sidecar::{Sidecar, query};

#[tokio::test]
async fn ipc_vlm_reads_eight_mp4_jpeg_ranges_in_one_get() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (ctx, _) = sidecar.session()?;
    let store = Arc::new(CountingStore::default());
    ctx.state_ref()
        .write()
        .config_mut()
        .set_extension(resolver(&store));

    let mut track = mp4::FixtureTrack::mjpeg();
    track
        .samples
        .extend([track.samples[2].clone(), track.samples[4].clone()]);
    let mp4 = mp4::fixture(&[&track], true, &[]);
    let start = u64::from(u32::from_be_bytes(mp4[..4].try_into().unwrap())) + 8;
    let path = Path::from("frames.mp4");
    let etag = store.put(&path, mp4.into()).await?.e_tag;
    let mut offset = start;
    let mut refs = Vec::new();
    for sample in &track.samples {
        let end = offset + sample.len() as u64;
        let mut media = reference("frames.mp4", offset..end);
        media.etag.clone_from(&etag);
        media.mime = Some("image/jpeg".into());
        refs.push(media);
        offset = end;
    }
    // The store reads in offset order. The sidecar must see descriptor order.
    refs.reverse();
    let input = input_batch(&["frames"], image_lists(&[refs])?)?;
    let input_rows = input.num_rows();
    ctx.register_batch("frames", input)?;
    let result = query(
        &ctx,
        r#"SELECT vlm(prompt, images, 'coalesced-vision', '{"provider":"ipc","max_retries":0}') FROM frames"#,
    )
    .await?;

    assert_eq!(result.num_rows(), input_rows);
    assert_eq!(result.column(0).as_string::<i32>().value(0), "frames");
    assert_eq!(store.take_reads(), [(path, Some(start..offset))]);
    for (index, sample) in track.samples.iter().rev().enumerate() {
        let actual =
            fs::read(sidecar.directory.path().join(format!("frame-{index}.jpg")))?;
        assert_eq!(&actual, sample, "JPEG at media index {index}");
    }
    eprintln!("coalesced IPC vision used 1 GET and sent 8 original JPEGs in one row");
    Ok(())
}

#[tokio::test]
async fn ipc_vlm_seals_batches_by_bytes_and_isolates_oversize_row() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (ctx, _) = sidecar.session()?;
    let prompts = ["é", "b", "c", "x", "d", "e"];
    // Two single-JPEG rows with ASCII prompts fit exactly. A pair with "é"
    // exceeds the budget by one UTF-8 byte, and three JPEGs exceed it alone.
    let limit = 2 * JPEG.len() + 2;
    ctx.register_batch(
        "inputs",
        input_batch(
            &prompts,
            binary_lists(&[
                &[JPEG],
                &[JPEG],
                &[JPEG],
                &[JPEG, JPEG, JPEG],
                &[JPEG],
                &[JPEG],
            ]),
        )?,
    )?;
    let sql = format!(
        r#"SELECT id, vlm(prompt, images, 'byte-budget',
          '{{"provider":"ipc","batch_size":4,"inflight_limit":1,"max_batch_bytes":{limit},"on_error":"envelope","max_retries":0}}')
          FROM inputs ORDER BY id"#
    );
    let result = query(&ctx, &sql).await?;

    assert_eq!(result.num_rows(), prompts.len());
    assert_eq!(
        result.column(0).as_primitive::<Int32Type>().values(),
        &[0, 1, 2, 3, 4, 5]
    );
    assert_eq!(
        result
            .schema()
            .field(1)
            .try_extension_type::<AiErrorType>()?,
        AiErrorType::new(DataType::Utf8)
    );
    let envelope = result.column(1).as_struct();
    let values = envelope.column(0).as_string::<i32>();
    let codes = envelope.column(1).as_string::<i32>();
    let messages = envelope.column(2).as_string::<i32>();
    let retryable = envelope.column(3).as_boolean();
    assert!(values.iter().eq([
        Some("é"),
        Some("b"),
        Some("c"),
        None,
        Some("d"),
        Some("e")
    ]));
    assert!(
        codes
            .iter()
            .eq([None, None, None, Some("PERMANENT_HTTP"), None, None])
    );
    assert!(
        messages
            .value(3)
            .contains(&format!("max_batch_bytes {limit}"))
    );
    assert!(
        retryable
            .iter()
            .eq([None, None, None, Some(false), None, None])
    );

    let receipts = fs::read_to_string(sidecar.directory.path().join("batches.jsonl"))?;
    let batches: Vec<Vec<String>> = receipts
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(batches, [vec!["é"], vec!["b", "c"], vec!["d", "e"]]);
    eprintln!("IPC vision used {batches:?} with a {limit}-byte cap and one rejected row");
    Ok(())
}

#[tokio::test]
async fn ipc_media_rerank_keeps_retryable_error_with_its_row() -> Result<()> {
    let Some(sidecar) = Sidecar::start().await else {
        return Ok(());
    };
    let (ctx, _) = sidecar.session()?;
    let store = Arc::new(CountingStore::default());
    ctx.state_ref()
        .write()
        .config_mut()
        .set_extension(resolver(&store));
    store
        .put(&Path::from("documents"), [JPEG, PNG].concat().into())
        .await?;
    let boundary = JPEG.len() as u64;
    let jpeg = reference("documents", 0..boundary);
    let png = reference("documents", boundary..boundary + PNG.len() as u64);
    ctx.register_batch(
        "documents",
        input_batch(
            &["needle"; 3],
            image_lists(&[vec![jpeg.clone()], vec![png.clone()], vec![jpeg, png]])?,
        )?,
    )?;
    let result = query(
        &ctx,
        r#"SELECT id, rerank(prompt, images, 'media-row-errors',
          '{"provider":"ipc","candidate_type":"media","batch_size":3,"on_error":"envelope","max_retries":0}')
          FROM documents ORDER BY id"#,
    )
    .await?;

    assert_eq!(
        result.column(0).as_primitive::<Int32Type>().values(),
        &[0, 1, 2]
    );
    assert_eq!(
        result
            .schema()
            .field(1)
            .try_extension_type::<AiErrorType>()?,
        AiErrorType::new(DataType::Float32)
    );
    let envelope = result.column(1).as_struct();
    assert!(envelope.column(0).as_primitive::<Float32Type>().iter().eq([
        Some(0.25),
        None,
        Some(0.75)
    ]));
    assert!(envelope.column(1).as_string::<i32>().iter().eq([
        None,
        Some("TRANSIENT_HTTP"),
        None
    ]));
    assert!(envelope.column(2).as_string::<i32>().iter().eq([
        None,
        Some("document unavailable"),
        None
    ]));
    assert!(
        envelope
            .column(3)
            .as_boolean()
            .iter()
            .eq([None, Some(true), None])
    );
    eprintln!(
        "IPC rerank returned one retryable row error and two scores in input order"
    );
    Ok(())
}
