// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;
use crate::mp4::keyframe_ranges;

#[path = "../../../tests/fixtures/mp4.rs"]
mod fixture_builder;

use fixture_builder::{FixtureTrack, atom, fixture, visual_entry, words};

fn body<'a>(atoms: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    let mut rest = atoms;
    while !rest.is_empty() {
        let (atom, next) = Atom::take(rest).unwrap();
        if atom.kind == kind {
            return atom.body;
        }
        rest = next;
    }
    panic!("missing MP4 box {kind:?}")
}

fn sample_table(track: &[u8]) -> &[u8] {
    body(body(body(track, b"mdia"), b"minf"), b"stbl")
}

fn root_tracks(output: &[u8]) -> Vec<&[u8]> {
    let mut boxes = Boxes::new(Container::Movie, body(output, b"moov"));
    let mut tracks = Vec::new();
    while let Some(atom) = boxes.next().unwrap() {
        if atom.kind == b"trak" {
            tracks.push(atom.body);
        }
    }
    tracks
}

fn check_output(
    output: &[u8],
    description: &[u8],
    payload: &[Vec<u8>],
    delta: u32,
    movie_duration: u64,
) {
    let (ftyp, after_ftyp) = Atom::take(output).unwrap();
    let (moov, after_moov) = Atom::take(after_ftyp).unwrap();
    let (mdat, rest) = Atom::take(after_moov).unwrap();
    assert_eq!(
        [ftyp.kind, moov.kind, mdat.kind],
        [b"ftyp", b"moov", b"mdat"]
    );
    assert!(rest.is_empty());
    assert_eq!(ftyp.body, b"isom\0\0\x02\0isomiso2avc1mp41");
    let [trak] = root_tracks(output).try_into().unwrap();
    let stbl = sample_table(trak);
    assert_eq!(
        body(stbl, b"stsd"),
        [words(&[0, 1]), description.to_vec()].concat()
    );
    let [timing] = table::<8>(body(stbl, b"stts")).unwrap().try_into().unwrap();
    assert_eq!(timing, words(&[payload.len() as u32, delta]).as_slice());
    let [layout] = table::<12>(body(stbl, b"stsc"))
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!(layout, words(&[1, payload.len() as u32, 1]).as_slice());
    let stsz = body(stbl, b"stsz");
    assert_eq!(word(&stsz[8..]).unwrap() as usize, payload.len());
    for (i, sample) in payload.iter().enumerate() {
        assert_eq!(word(&stsz[12 + 4 * i..]).unwrap() as usize, sample.len());
    }
    let [offset] = table::<4>(body(stbl, b"stco")).unwrap().try_into().unwrap();
    let offset = u32::from_be_bytes(offset) as usize;
    assert_eq!(offset, output.len() - mdat.body.len());
    assert_eq!(&output[offset..], payload.concat());
    for (header, offset, duration) in [
        (body(moov.body, b"mvhd"), 16, movie_duration),
        (body(trak, b"tkhd"), 20, movie_duration),
        (
            body(body(trak, b"mdia"), b"mdhd"),
            16,
            u64::from(delta) * payload.len() as u64,
        ),
    ] {
        let actual = if header[0] == 1 {
            u64::from_be_bytes(header[offset + 8..offset + 16].try_into().unwrap())
        } else {
            u64::from(word(&header[offset..]).unwrap())
        };
        assert_eq!(actual, duration);
    }
}

#[test]
fn mjpeg_head_and_tail_cover_half_open_time_windows() -> Result<()> {
    let track = FixtureTrack::mjpeg();
    for tail in [false, true] {
        let source = fixture(&[&track], tail, &[]);
        for (start, end, range) in [
            (0, 6000, 0..6),
            (1000, 2000, 1..2),
            (1100, 4001, 1..5),
            (5999, 6000, 5..6),
        ] {
            let output = clip(&source, start, end, &ClipOptions::default())?;
            check_output(
                &output,
                &track.description,
                &track.samples[range.clone()],
                track.delta,
                range.len() as u64 * 1000,
            );
            let (mime, samples) = keyframe_ranges(&output, 16)?;
            assert_eq!(mime, "image/jpeg");
            for range in samples {
                let bytes = &output[range.start as usize..range.end as usize];
                assert_eq!(
                    jpeg_decoder::Decoder::new(bytes).decode().unwrap().len(),
                    16 * 16
                );
            }
        }
        expect_failure(
            &source,
            5000,
            6001,
            &ClipOptions::default(),
            "end_ms exceeds",
        );
        expect_failure(
            &source,
            2000,
            2000,
            &ClipOptions::default(),
            "start_ms must",
        );
    }
    Ok(())
}

#[test]
fn h264_rolls_back_to_sync_and_preserves_decode_and_composition_order() -> Result<()> {
    for (tail, signed) in [(false, false), (true, false), (true, true)] {
        let track = FixtureTrack::h264(signed);
        let source = fixture(&[&track], tail, &[]);
        // The requested B-frame needs the P-frame at PTS 5s as a reference.
        // Keep it in decode order and trim it from playback with the edit.
        let output = clip(&source, 4100, 4900, &ClipOptions::default())?;
        check_output(
            &output,
            &track.description,
            &track.samples[3..6],
            track.delta,
            2000,
        );
        let [trak] = root_tracks(&output).try_into().unwrap();
        let stbl = sample_table(trak);
        assert_eq!(table::<4>(body(stbl, b"stss"))?, &[1u32.to_be_bytes()]);
        let (version, ctts) = track.ctts.unwrap();
        let mut expected = words(&[u32::from(version) << 24, 3]);
        for offset in &ctts[3..] {
            expected.extend_from_slice(&words(&[1, offset.cast_unsigned()]));
        }
        assert_eq!(body(stbl, b"ctts"), expected);
        let edit = body(body(trak, b"edts"), b"elst");
        assert_eq!(u64::from_be_bytes(edit[8..16].try_into().unwrap()), 2000);
        assert_eq!(
            i64::from_be_bytes(edit[16..24].try_into().unwrap()),
            if signed { 0 } else { 2000 }
        );
        expect_failure(&output, 0, 2001, &ClipOptions::default(), "end_ms exceeds");
        assert_eq!(clip(&output, 0, 2000, &ClipOptions::default())?, output);
    }
    Ok(())
}

#[test]
fn preserves_sample_description_indices_when_merging_chunks() -> Result<()> {
    let mut video = FixtureTrack::mjpeg();
    video.second_description =
        Some(visual_entry(b"jpeg", &atom(b"pasp", &words(&[2, 1]))));
    let source = fixture(&[&video], true, &[]);
    let output = clip(&source, 1000, 4000, &ClipOptions::default())?;
    let [original] = root_tracks(&source).try_into().unwrap();
    let [rebuilt] = root_tracks(&output).try_into().unwrap();
    let table = sample_table(rebuilt);
    assert_eq!(body(table, b"stsd"), body(sample_table(original), b"stsd"));
    assert_eq!(body(table, b"stsc"), words(&[0, 2, 1, 1, 1, 2, 2, 2]));
    let offsets = body(table, b"stco");
    let start = word(&offsets[8..])? as usize;
    let second = word(&offsets[12..])? as usize;
    assert_eq!(&output[start..second], video.samples[1]);
    assert_eq!(&output[second..], video.samples[2..4].concat());
    Ok(())
}

#[test]
fn audio_is_opt_in_and_preserves_leading_delay_and_whole_packets() -> Result<()> {
    let video = FixtureTrack::mjpeg();
    let audio = FixtureTrack::audio();
    let source = fixture(&[&video, &audio], true, &[]);
    let video_only = clip(&source, 1200, 2400, &ClipOptions::default())?;
    assert_eq!(root_tracks(&video_only).len(), 1);
    let options = ClipOptions {
        keep_audio: true,
        ..ClipOptions::default()
    };
    let output = clip(&source, 1200, 2400, &options)?;
    let [_, audio_track] = root_tracks(&output).try_into().unwrap();
    let stbl = sample_table(audio_track);
    let [offset] = table::<4>(body(stbl, b"stco"))?.try_into().unwrap();
    let start = u32::from_be_bytes(offset) as usize;
    assert_eq!(&output[start..], audio.samples[..4].concat());
    assert_eq!(
        table::<8>(body(stbl, b"stts"))?[0],
        *b"\0\0\0\x04\0\0\x0f\xa0"
    );
    let edit = body(body(audio_track, b"edts"), b"elst");
    assert_eq!(word(&edit[4..])?, 2);
    assert_eq!(u64::from_be_bytes(edit[8..16].try_into().unwrap()), 350);
    assert_eq!(i64::from_be_bytes(edit[16..24].try_into().unwrap()), -1);
    assert_eq!(u64::from_be_bytes(edit[28..36].try_into().unwrap()), 1650);
    let trimmed = clip(&source, 3100, 3900, &options)?;
    let [_, audio_track] = root_tracks(&trimmed).try_into().unwrap();
    let edit = body(body(audio_track, b"edts"), b"elst");
    assert_eq!(word(&edit[4..])?, 1);
    assert_eq!(i64::from_be_bytes(edit[16..24].try_into().unwrap()), 1200);
    Ok(())
}

fn expect_failure(
    file: &[u8],
    start: u64,
    end: u64,
    options: &ClipOptions,
    message: &str,
) {
    let error = clip(file, start, end, options).unwrap_err().to_string();
    assert!(error.contains(message), "{error}");
}

fn patch<const N: usize>(
    input: &[u8],
    kind: &[u8; 4],
    offset: usize,
    bytes: [u8; N],
) -> Vec<u8> {
    let body = input.windows(4).position(|tag| tag == kind).unwrap() + 4;
    let start = body + offset;
    let mut result = input.to_vec();
    result[start..start + N].copy_from_slice(&bytes);
    result
}

#[test]
fn returns_errors_for_malformed_boxes_tables_and_limits() {
    let mut predictive = FixtureTrack::h264(false);
    let source = fixture(&[&predictive], true, &[]);
    let defaults = ClipOptions::default();
    expect_failure(
        &source[..source.len() - 1],
        0,
        1000,
        &defaults,
        "box size exceeds",
    );
    expect_failure(
        &patch(&source, b"stsc", 20, 1u32.to_be_bytes()),
        0,
        1000,
        &defaults,
        "first_chunk must increase",
    );
    expect_failure(
        &patch(&source, b"co64", 8, u64::MAX.to_be_bytes()),
        0,
        1000,
        &defaults,
        "overflows u64",
    );
    expect_failure(
        &patch(&source, b"co64", 8, 1u64.to_be_bytes()),
        0,
        1000,
        &defaults,
        "outside its mdat",
    );
    expect_failure(
        &patch(&source, b"elst", 16, 0u32.to_be_bytes()),
        0,
        1000,
        &defaults,
        "normal playback rate",
    );
    expect_failure(
        &source,
        0,
        1000,
        &ClipOptions {
            max_samples: usize::MAX,
            ..ClipOptions::default()
        },
        "max_samples",
    );
    expect_failure(
        &source,
        0,
        1000,
        &ClipOptions {
            max_samples: 1,
            ..ClipOptions::default()
        },
        "sample count exceeds",
    );
    expect_failure(
        &source,
        0,
        1000,
        &ClipOptions {
            max_clip_bytes: 512,
            ..ClipOptions::default()
        },
        "max_clip_bytes",
    );
    expect_failure(&source, 0, u64::MAX, &defaults, "end_ms exceeds");
    predictive.sync = Some(Vec::new());
    expect_failure(
        &fixture(&[&predictive], false, &[]),
        0,
        1000,
        &defaults,
        "no sync sample",
    );
    predictive.sync = None;
    expect_failure(
        &fixture(&[&predictive], false, &[]),
        1000,
        2000,
        &defaults,
        "requires a sync sample table",
    );
    for end in 0..source.len() {
        assert!(clip(&source[..end], 0, 1000, &defaults).is_err());
    }
}

#[test]
fn probes_complete_moov_in_head_or_tail_using_top_level_boundaries() -> Result<()> {
    let track = FixtureTrack::mjpeg();
    let source = fixture(&[&track], false, &[]);
    let offset = body(&source, b"ftyp").len() + 8;
    let len = body(&source, b"moov").len() + 8;
    assert_eq!(
        probe_moov(&source[..offset + len], &[], source.len() as u64)?,
        MoovLocation::Head {
            offset: offset as u64,
            len: len as u64
        }
    );
    assert!(probe_moov(&source[..offset + len - 1], &[], source.len() as u64).is_err());
    let source = fixture(&[&track], true, &source[offset..offset + len]);
    let len = body(&source, b"moov").len() + 8;
    let offset = source.len() - len;
    let head_len = body(&source, b"ftyp").len() + 16;
    assert_eq!(
        probe_moov(
            &source[..head_len],
            &source[offset - 48..],
            source.len() as u64
        )?,
        MoovLocation::Tail {
            offset: offset as u64,
            len: len as u64
        }
    );
    assert!(
        probe_moov(
            &source[..head_len],
            &source[offset + 1..],
            source.len() as u64
        )
        .unwrap_err()
        .to_string()
        .contains("complete top-level moov")
    );
    let mut to_eof = source; // Make the entire suffix part of mdat.
    to_eof[head_len - 8..head_len - 4].fill(0);
    assert!(
        probe_moov(&to_eof[..head_len], &to_eof[offset..], to_eof.len() as u64).is_err()
    );
    Ok(())
}

#[cfg(feature = "session")]
mod sql {
    use std::sync::Arc;

    use arrow::array::{
        Array, AsArray, BinaryArray, BinaryViewArray, Int64Array, LargeBinaryArray,
        StringArray, StructArray, UInt64Array,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    use super::*;
    use crate::{AiErrorType, MediaRefType, session_context_with_ai};

    #[tokio::test]
    async fn registered_mp4_clip_remuxes_all_binary_types_and_passes_nulls() -> Result<()>
    {
        let ctx = session_context_with_ai();
        let track = FixtureTrack::mjpeg();
        let input = fixture(&[&track], true, &[]);
        let samples = [Some(input.as_slice()), None];
        ctx.register_batch(
            "t",
            RecordBatch::try_from_iter([
                (
                    "bytes_col",
                    Arc::new(BinaryArray::from(samples.to_vec())) as _,
                ),
                (
                    "large_bytes",
                    Arc::new(LargeBinaryArray::from(samples.to_vec())) as _,
                ),
                (
                    "view_bytes",
                    Arc::new(BinaryViewArray::from(samples.to_vec())) as _,
                ),
                (
                    "start_ms",
                    Arc::new(Int64Array::from(vec![1000, 2000])) as _,
                ),
                ("end_ms", Arc::new(Int64Array::from(vec![4000, 5000])) as _),
            ])?,
        )?;
        let batches = ctx.sql("SELECT mp4_clip(bytes_col, start_ms, end_ms), mp4_clip(large_bytes, 1000, 4000), mp4_clip(view_bytes, 1000, 4000, NULL) FROM t")
            .await?.collect().await?;
        assert_eq!(batches.len(), 1);
        for column in batches[0].columns() {
            assert_eq!(column.data_type(), &DataType::Binary);
            let bytes = column.as_binary::<i32>();
            assert!(bytes.is_null(1));
            check_output(
                bytes.value(0),
                &track.description,
                &track.samples[1..4],
                track.delta,
                3000,
            );
        }
        let limited = ctx
            .sql(r#"SELECT mp4_clip(bytes_col, 1000, 4000, '{"max_samples":65537,"on_error":"envelope"}') FROM t"#)
            .await?.collect().await?;
        let envelope = limited[0].column(0).as_struct();
        assert!(envelope.column(0).is_null(0));
        assert!(
            envelope
                .column(2)
                .as_string::<i32>()
                .value(0)
                .contains("max_samples")
        );
        assert!(!envelope.column(3).as_boolean().value(0));
        assert!(envelope.column(1).is_null(1));
        Ok(())
    }

    #[tokio::test]
    async fn registered_mp4_clip_reports_uri_errors_and_honors_on_error() -> Result<()> {
        let ctx = session_context_with_ai();
        let uri = Arc::new(StringArray::from(vec!["memory://test/asset"]));
        let media = MediaRefType::field("media", false)?;
        let DataType::Struct(fields) = media.data_type() else {
            unreachable!()
        };
        let reference = StructArray::try_new(
            fields.clone(),
            vec![
                uri.clone(),
                Arc::new(UInt64Array::new_null(1)),
                Arc::new(UInt64Array::new_null(1)),
                Arc::new(StringArray::new_null(1)),
                Arc::new(StringArray::new_null(1)),
            ],
            None,
        )?;
        ctx.register_batch(
            "uris",
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("uri", DataType::Utf8, false),
                    media,
                ])),
                vec![uri, Arc::new(reference)],
            )?,
        )?;
        for col in ["uri", "media"] {
            let error = ctx
                .sql(&format!("SELECT mp4_clip({col}, 1000, 4000) FROM uris"))
                .await?
                .collect()
                .await
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("requires a media resolver extension"),
                "{error}"
            );
        }
        let batches = ctx
            .sql(
                r#"SELECT mp4_clip(uri, 1000, 4000, '{"on_error":"ignore"}'),
            mp4_clip(media, 1000, 4000, '{"on_error":"log"}'),
            mp4_clip(uri, 1000, 4000, '{"on_error":"envelope"}') AS failure FROM uris"#,
            )
            .await?
            .collect()
            .await?;
        let batch = &batches[0];
        for i in 0..2 {
            assert_eq!(batch.column(i).data_type(), &DataType::Binary);
            assert!(batch.column(i).is_null(0));
        }
        assert!(
            batch
                .schema()
                .field(2)
                .try_extension_type::<AiErrorType>()
                .is_ok()
        );
        let envelope = batch.column(2).as_struct();
        assert!(envelope.column(0).is_null(0));
        assert_eq!(
            envelope.column(1).as_string::<i32>().value(0),
            "PERMANENT_HTTP"
        );
        assert!(
            envelope
                .column(2)
                .as_string::<i32>()
                .value(0)
                .contains("requires a media resolver extension")
        );
        assert!(!envelope.column(3).as_boolean().value(0));
        Ok(())
    }
}
