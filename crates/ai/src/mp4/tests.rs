// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    BinaryArray, BinaryViewArray, LargeBinaryArray, StringViewArray, UInt64Array,
};
use arrow::datatypes::Field;

use super::*;

fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut atom = u32::try_from(8 + body.len())
        .unwrap()
        .to_be_bytes()
        .to_vec();
    atom.extend(kind);
    atom.extend(body);
    atom
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|value| value.to_be_bytes()).collect()
}

fn table(kind: &[u8; 4], count: u32, values: &[u32]) -> Vec<u8> {
    atom(kind, &[&words(&[0, count])[..], &words(values)].concat())
}

fn description(codec: &[u8; 4]) -> Vec<u8> {
    atom(b"stsd", &[&words(&[0, 1])[..], &atom(codec, &[])].concat())
}

fn track(handler: &[u8; 4], tables: &[u8]) -> Vec<u8> {
    let hdlr = atom(b"hdlr", &[&[0; 8][..], handler, &[0; 12]].concat());
    let minf = atom(b"minf", &atom(b"stbl", tables));
    atom(b"trak", &atom(b"mdia", &[hdlr, minf].concat()))
}

fn movie(video: &[u8]) -> Vec<u8> {
    atom(
        b"moov",
        &[track(b"soun", &[]), track(b"vide", video)].concat(),
    )
}

fn fixtures(codec: &[u8; 4], sync: Option<&[u32]>) -> Vec<u8> {
    let mut tables = [
        description(codec),
        table(b"stsc", 2, &[1, 2, 1, 3, 1, 1]),
        atom(b"stsz", &words(&[0, 0, 5, 3, 5, 7, 11, 13])),
        table(b"stco", 3, &[100, 200, 300]),
    ]
    .concat();
    if let Some(sync) = sync {
        tables.extend(table(b"stss", sync.len() as u32, sync));
    }
    movie(&tables)
}

#[test]
fn reads_jpeg_and_h264_chunk_ranges_and_uses_first_video_track() -> Result<()> {
    let first = fixtures(b"mjpg", Some(&[1, 3, 5]));
    let expected = [100..103, 200..207, 300..313];
    for codec in [b"mjpg", b"jpeg", b"MJPG"] {
        let bytes = fixtures(codec, Some(&[1, 3, 5]));
        let (mime, ranges) = keyframe_ranges(&bytes, 16)?;
        assert_eq!(mime, "image/jpeg");
        assert_eq!(ranges, expected);
    }

    let bytes = fixtures(b"avc1", None);
    let (mime, ranges) = keyframe_ranges(&bytes, 16)?;
    assert_eq!(mime, "video/h264");
    assert_eq!(ranges, [100..103, 103..108, 200..207, 207..218, 300..313]);

    let mut top_level = atom(b"ftyp", b"isom");
    top_level.extend(atom(b"mdat", &[0; 12]));
    let mut tracks = first[8..].to_vec();
    tracks.extend_from_slice(&bytes[8..]);
    top_level.extend(atom(b"moov", &tracks));
    assert_eq!(
        keyframe_ranges(&top_level, 16)?,
        ("image/jpeg", expected.to_vec())
    );
    Ok(())
}

#[test]
fn reads_co64_largesize_and_moov_fragments() -> Result<()> {
    let offsets = [u64::from(u32::MAX) + 20, u64::MAX - 7];
    let co64 = atom(
        b"co64",
        &[
            &words(&[0, 2])[..],
            &offsets
                .into_iter()
                .flat_map(u64::to_be_bytes)
                .collect::<Vec<_>>(),
        ]
        .concat(),
    );
    let movie = movie(
        &[
            description(b"hev1"),
            table(b"stsc", 1, &[1, 2, 1]),
            atom(b"stsz", &words(&[0, 3, 4])),
            co64,
        ]
        .concat(),
    );
    let mut large = words(&[1]);
    large.extend(b"moov");
    large.extend(((movie.len() + 8) as u64).to_be_bytes());
    large.extend_from_slice(&movie[8..]);

    let expected = offsets
        .into_iter()
        .flat_map(|offset| [offset..offset + 3, offset + 3..offset + 6])
        .collect::<Vec<_>>();
    let expected = ("video/hevc", expected);
    assert_eq!(keyframe_ranges(&large, 16)?, expected);
    let mut tail = b"unaligned tail of media bytes".to_vec();
    tail.extend(&large);
    assert_eq!(keyframe_ranges(&tail, 16)?, expected);
    tail.extend(atom(b"free", &[]));
    assert_eq!(keyframe_ranges(&tail, 16)?, expected);

    let mut prefix = atom(b"ftyp", b"isom");
    prefix.extend(&movie);
    prefix.extend(1000u32.to_be_bytes());
    prefix.extend(b"mdat");
    assert_eq!(keyframe_ranges(&prefix, 16)?, expected);

    large = movie;
    large[..4].fill(0);
    assert_eq!(keyframe_ranges(&large, 16)?, expected);
    Ok(())
}

#[test]
fn samples_synchronization_entries_uniformly_and_in_order() -> Result<()> {
    let bytes = fixtures(b"mp4v", Some(&[1, 2, 3, 5]));
    let all = [100..103, 103..108, 200..207, 300..313];
    for max in [4, 5] {
        assert_eq!(
            keyframe_ranges(&bytes, max)?,
            ("application/octet-stream", all.to_vec())
        );
    }
    assert_eq!(keyframe_ranges(&bytes, 3)?.1, all[..3]);
    assert_eq!(
        keyframe_ranges(&bytes, 2)?.1,
        [all[0].clone(), all[2].clone()]
    );
    Ok(())
}

#[test]
fn empty_tracks_and_sync_tables_produce_empty_ranges() -> Result<()> {
    let no_video = atom(b"moov", &track(b"soun", &[]));
    assert!(keyframe_ranges(&no_video, 16)?.1.is_empty());
    let empty_sync = fixtures(b"jpeg", Some(&[]));
    assert!(keyframe_ranges(&empty_sync, 16)?.1.is_empty());
    let empty_samples = movie(
        &[
            description(b"jpeg"),
            table(b"stsc", 0, &[]),
            atom(b"stsz", &words(&[0, 0, 0])),
            table(b"stco", 0, &[]),
        ]
        .concat(),
    );
    assert!(keyframe_ranges(&empty_samples, 16)?.1.is_empty());
    Ok(())
}

#[test]
fn rejects_corrupt_sizes_and_excessive_nesting() {
    let mut bytes = fixtures(b"jpeg", None);
    for end in 0..bytes.len() {
        assert!(keyframe_ranges(&bytes[..end], 16).is_err());
    }
    for size in [7, (bytes.len() + 1) as u32, 1] {
        bytes[..4].copy_from_slice(&size.to_be_bytes());
        assert!(keyframe_ranges(&bytes, 16).is_err());
    }
    let mut nested = atom(b"trak", &[]);
    for _ in 0..12 {
        nested = atom(b"trak", &nested);
    }
    assert!(keyframe_ranges(&movie(&nested), 16).is_err());
    let too_many = atom(b"moov", &atom(b"free", &[]).repeat(MAX_BOXES + 1));
    assert!(keyframe_ranges(&too_many, 16).is_err());

    let mut bytes = fixtures(b"jpeg", None);
    let tag = bytes.windows(4).position(|tag| tag == b"stsc").unwrap();
    bytes[tag - 4..tag].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(keyframe_ranges(&bytes, 16).is_err());
}

#[test]
fn validates_all_table_entries_and_sample_ranges() {
    let invalid_tables = [
        table(b"stsc", 2, &[1, 1, 1, 1, 1, 1]),
        table(b"stsc", 1, &[2, 1, 1]),
        table(b"stsc", 1, &[1, 0, 1]),
        table(b"stsc", 1, &[1, 1, 2]),
        table(b"stsc", 2, &[1, 1, 1, 3, 1, 1]),
        table(b"stsc", u32::MAX, &[1, 1, 1]),
        table(b"stss", 2, &[2, 2]),
        table(b"stss", 1, &[3]),
        table(b"stz2", 0, &[]),
    ];
    for bad in invalid_tables {
        let stsc = if &bad[4..8] == b"stsc" {
            bad.clone()
        } else {
            table(b"stsc", 1, &[1, 1, 1])
        };
        let other = if &bad[4..8] == b"stsc" { vec![] } else { bad };
        let bytes = movie(
            &[
                description(b"jpeg"),
                stsc,
                other,
                atom(b"stsz", &words(&[0, 2, 2])),
                table(b"stco", 2, &[100, 200]),
            ]
            .concat(),
        );
        assert!(keyframe_ranges(&bytes, 16).is_err(), "{bytes:?}");
    }

    for count in [2, u32::MAX] {
        let bytes = movie(
            &[
                description(b"jpeg"),
                table(b"stsc", 1, &[1, 2, 1]),
                atom(b"stsz", &words(&[0, 1, count])),
                atom(
                    b"co64",
                    &[&words(&[0, 1])[..], &(u64::MAX - 1).to_be_bytes()].concat(),
                ),
            ]
            .concat(),
        );
        // At most one sample is returned. The second sample can still overflow the range.
        assert!(keyframe_ranges(&bytes, 1).is_err());
    }
}

#[test]
fn udf_supports_all_binary_types_broadcasts_and_checks_max_frames() -> Result<()> {
    let sample = fixtures(b"mjpg", None);
    let udf = mp4_keyframe_refs_udf();
    let invoke = |bytes: ColumnarValue, limits: Option<ColumnarValue>| {
        let uri = StringViewArray::from(vec![
            Some("memory://video"),
            None,
            Some("memory://other"),
        ]);
        let mut args = vec![ColumnarValue::Array(Arc::new(uri)), bytes];
        args.extend(limits);
        let fields = args
            .iter()
            .map(|arg| Arc::new(Field::new("arg", arg.data_type(), true)))
            .collect();
        udf.invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields: fields,
            number_rows: 3,
            return_field: Arc::new(Field::new("result", list_type()?, true)),
            config_options: Arc::default(),
        })
    };
    for bytes in [
        Arc::new(BinaryArray::from(vec![
            Some(sample.as_slice()),
            Some(&[]),
            None,
        ])) as ArrayRef,
        Arc::new(LargeBinaryArray::from(vec![
            Some(sample.as_slice()),
            Some(&[]),
            None,
        ])),
        Arc::new(BinaryViewArray::from(vec![
            Some(sample.as_slice()),
            Some(&[]),
            None,
        ])),
    ] {
        let output = invoke(bytes.into(), None)?.into_array(3)?;
        let output = output.as_list::<i32>();
        assert_eq!(output.value_length(0), 5);
        assert!(output.is_null(1) && output.is_null(2));
        let DataType::List(item) = output.data_type() else {
            unreachable!()
        };
        item.try_extension_type::<MediaRefType>()?;
    }
    let bytes = ColumnarValue::Scalar(ScalarValue::Binary(Some(sample)));
    let max = UInt64Array::from(vec![Some(2), Some(0), Some(3)]);
    let output = invoke(bytes.clone(), Some(ColumnarValue::Array(Arc::new(max))))?
        .into_array(3)?;
    let output = output.as_list::<i32>();
    assert_eq!(output.value_length(0), 2);
    assert_eq!(output.value_length(2), 3);

    for max in [0, 1025, u64::MAX] {
        let err = invoke(bytes.clone(), Some(ScalarValue::UInt64(Some(max)).into()))
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("max_frames must be between 1 and 1024")
        );
    }
    Ok(())
}
