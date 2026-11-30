// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int8Array, Int32Array, StringArray,
};
use datafusion::arrow::compute::cast;
use lance_table_runtime::{InsertBuilder, WriteMode, WriteParams};

use super::*;

const DIMENSION: i32 = 1152;

struct Frame<'a> {
    pk: &'a str,
    month: &'a str,
    second: i64,
    camera: i8,
    timestamp: i64,
    endpoints: (f32, f32),
}

impl Frame<'_> {
    fn new(pk: &str, second: i64, endpoints: (f32, f32)) -> Frame<'_> {
        Frame {
            pk,
            month: "202611",
            second,
            camera: 1,
            timestamp: second * 100,
            endpoints,
        }
    }
}

async fn write_frames(path: &Path, frames: &[Frame<'_>], mode: WriteMode) -> Result<()> {
    let flattened: Vec<_> = frames
        .iter()
        .flat_map(|frame| query_vector(frame.endpoints.0, frame.endpoints.1))
        .collect();
    let embeddings = cast(&Float32Array::from(flattened), &DataType::Float16)?;
    let embeddings = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float16, true)),
        DIMENSION,
        embeddings,
        None,
    )?;
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "pk",
            Arc::new(StringArray::from_iter_values(frames.iter().map(|f| f.pk))),
        ),
        ("embeddings", Arc::new(embeddings)),
        ("trip_id", Arc::new(Int64Array::from(vec![7; frames.len()]))),
        (
            "trip_ts_sec",
            Arc::new(Int64Array::from_iter_values(
                frames.iter().map(|f| f.second),
            )),
        ),
        (
            "month",
            Arc::new(StringArray::from_iter_values(
                frames.iter().map(|f| f.month),
            )),
        ),
        (
            "timestamp",
            Arc::new(Int64Array::from_iter_values(
                frames.iter().map(|f| f.timestamp),
            )),
        ),
        (
            "timestamp_us",
            Arc::new(Int64Array::from(vec![42; frames.len()])),
        ),
        (
            "camera_type",
            Arc::new(Int8Array::from_iter_values(frames.iter().map(|f| f.camera))),
        ),
        (
            "year_month",
            Arc::new(Int32Array::from(vec![202611; frames.len()])),
        ),
        ("bag_id", Arc::new(Int64Array::from(vec![43; frames.len()]))),
        (
            "bag_name",
            Arc::new(StringArray::from(vec!["source-name"; frames.len()])),
        ),
        (
            "bag_prefix",
            Arc::new(StringArray::from(vec!["source-prefix"; frames.len()])),
        ),
    ];
    let batch = RecordBatch::try_from_iter(columns)?;
    InsertBuilder::new(path.to_str().unwrap())
        .with_params(&WriteParams {
            mode,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![batch])
        .await?;
    Ok(())
}

fn write_candidates(path: &Path) -> Result<()> {
    fs::create_dir(path)?;
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("trip_id", Arc::new(Int64Array::from(vec![7, 7, 9]))),
        (
            "month",
            Arc::new(StringArray::from(vec!["202611", "202611", "202612"])),
        ),
        (
            "start_trip_ts_sec",
            Arc::new(Int64Array::from(vec![10, 15, 77])),
        ),
        (
            "end_trip_ts_sec",
            Arc::new(Int64Array::from(vec![20, 30, 77])),
        ),
    ];
    let batch = RecordBatch::try_from_iter(columns)?;
    let mut writer = ArrowWriter::try_new(
        File::create(path.join("first.parquet"))?,
        batch.schema(),
        None,
    )?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn query_vector(first: f32, last: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSION as usize];
    vector[0] = first;
    vector[DIMENSION as usize - 1] = last;
    vector
}

fn search(request: &Value) -> Result<Output> {
    let mut child = worker()
        .arg("semantic-search")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(request)?)?;
    Ok(child.wait_with_output()?)
}

#[tokio::test]
async fn candidate_search_prefilters_float16_frames_and_pins_all_eight_lanes()
-> Result<()> {
    let dir = tempdir()?;
    let dataset = dir.path().join("frames.lance");
    let candidate = dir.path().join("candidate intervals");
    write_candidates(&candidate)?;
    write_frames(
        &dataset,
        &[
            Frame::new("z", 10, (0.5, 0.5)),
            Frame::new("a", 11, (0.5, 0.5)),
            Frame {
                timestamp: 95,
                ..Frame::new("a", 19, (0.5, 0.5))
            },
            Frame {
                camera: 2,
                ..Frame::new("b", 20, (0.0, 1.0))
            },
            Frame::new("outside-closer", 31, (1.0, 1.0)),
            Frame {
                month: "202612",
                ..Frame::new("wrong-month-closer", 10, (1.0, 1.0))
            },
            Frame::new("outside-invalid", 0, (f32::NAN, 0.0)),
            Frame {
                month: "202610",
                ..Frame::new("unplanned-month", 10, (1.0, 1.0))
            },
        ],
        WriteMode::Create,
    )
    .await?;
    write_frames(
        &dataset,
        &[Frame::new("new-winner", 17, (0.75, 0.75))],
        WriteMode::Append,
    )
    .await?;
    let half_dot_distance = 0.300048828125;
    let first = json!({"vector":query_vector(0.6, 0.8), "top_k":1, "camera_types":[1],
                       "max_distance":half_dot_distance});
    let second = json!({"vector":query_vector(0.0, 1.0), "top_k":1, "camera_types":[2],
                        "max_distance":0.0});
    let queries: Vec<_> = (0..8)
        .map(|lane| {
            if lane % 2 == 0 {
                first.clone()
            } else {
                second.clone()
            }
        })
        .collect();
    let mut request = json!({
        "protocol": "df-lance-candidate-search-v1",
        "dataset": dataset,
        "lance_version": 1,
        "candidate_parquet_uri": candidate,
        "candidate_row_count": 3,
        "queries": queries,
    });
    let pinned: Value = serde_json::from_slice(&successful(search(&request)?))?;
    assert_eq!(pinned["lance_version"], 1);
    assert!(
        pinned["lance_manifest_path"]
            .as_str()
            .unwrap()
            .ends_with(".manifest")
    );
    assert_eq!(pinned["expanded_pair_count"], 28);
    assert_eq!(pinned["distinct_key_count"], 22);
    assert_eq!(pinned["matched_frame_count"], 4);
    assert_eq!(pinned["metadata_rows_scanned"], 7);
    assert_eq!(pinned["vector_rows_read"], 4);
    assert_eq!(pinned["candidate_object_count"], 1);
    assert_eq!(
        pinned["candidate_manifest_sha256"].as_str().unwrap().len(),
        64
    );
    for (index, lane) in pinned["lanes"].as_array().unwrap().iter().enumerate() {
        assert_eq!(lane.as_array().unwrap().len(), 1);
        if index % 2 == 0 {
            assert_eq!(lane[0]["pk"], "a");
            assert_eq!(lane[0]["frame_anchor_timestamp"], 95);
            assert_eq!(lane[0]["distance"], half_dot_distance);
        } else {
            assert_eq!(lane[0]["pk"], "b");
            assert_eq!(lane[0]["distance"], 0.0);
        }
        assert_eq!(lane[0]["bag_id"], 43);
        assert_eq!(lane[0]["bag_prefix"], "source-prefix");
        assert_eq!(lane[0]["timestamp_us"], 42);
    }
    request["lance_version"] = Value::Null;
    let latest: Value = serde_json::from_slice(&successful(search(&request)?))?;
    assert_eq!(latest["lance_version"], 2);
    assert_eq!(latest["lanes"][0][0]["pk"], "new-winner");
    assert_eq!(latest["lanes"][1], pinned["lanes"][1]);
    for (field, value) in [
        ("lance_version", json!(999)),
        ("candidate_row_count", json!(2)),
        ("max_metadata_rows", json!(2)),
        ("queries", json!([first.clone(), {"vector":[1], "top_k":1}])),
    ] {
        let mut invalid = request.clone();
        invalid[field] = value;
        let output = search(&invalid)?;
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
    Ok(())
}
