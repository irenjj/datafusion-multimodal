// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::{Array, AsArray, FixedSizeListArray, Float32Array};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::datatypes::{Float32Type, Int32Type};
use datafusion_lake::backfill::BackfillPlan;
use datafusion_lake::{
    LakeSearchCatalog, LakeTableOptions, LanceReadOnlyTable, RequiredIndexSpec,
    vector_search_function,
};

use super::bindings::index_command;
use super::*;
use crate::serve::Daemon;

fn write_unit(job: &Path, fragment: u64, attempt: u32) -> Command {
    let mut command = worker();
    command
        .args(["write-lance-backfill-unit", "--job"])
        .arg(job)
        .args([
            "--fragment-id",
            &fragment.to_string(),
            "--attempt-id",
            &attempt.to_string(),
        ]);
    command
}

fn receipt(job: &Path, fragment: u64, attempt: u32) -> Result<Value> {
    Ok(serde_json::from_slice(&successful(
        write_unit(job, fragment, attempt).output()?,
    ))?)
}

fn finalize(job: &Path, receipts: &[Value]) -> Result<Output> {
    let file = tempfile::NamedTempFile::new()?;
    serde_json::to_writer(file.as_file(), receipts)?;
    Ok(worker()
        .args(["finalize-lance-backfill", "--job"])
        .arg(job)
        .arg("--receipts")
        .arg(file.path())
        .output()?)
}

fn fragments(job: &Value) -> Vec<u64> {
    job["units"]
        .as_array()
        .unwrap()
        .iter()
        .map(|unit| unit["fragment_id"].as_u64().unwrap())
        .collect()
}

fn write_parallel_units(job_path: &Path, job: &Value) -> Result<Vec<Value>> {
    let children = fragments(job)
        .into_iter()
        .map(|fragment| {
            Ok(write_unit(job_path, fragment, 0)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?)
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(children.len(), 2);
    let outputs = children
        .into_iter()
        .map(std::process::Child::wait_with_output)
        .collect::<std::io::Result<Vec<_>>>()?;
    outputs
        .into_iter()
        .map(|output| Ok(serde_json::from_slice(&successful(output))?))
        .collect()
}

pub(super) fn copy_directory(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_directory(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

async fn compare_backfills(keyed: bool) -> Result<()> {
    let dir = tempdir()?;
    let sequential = dir.path().join("sequential.lance");
    let parallel = dir.path().join("parallel.lance");
    let external = dir.path().join("external.blob");
    let baseline = fixture_with_deletions(&sequential, &external).await?;
    copy_directory(&sequential, &parallel)?;
    let mut originals = vec![external];
    for dataset in [&sequential, &parallel] {
        list_files(&dataset.join("data"), &mut originals)?;
        list_files(&dataset.join("_deletions"), &mut originals)?;
    }
    let before = originals
        .iter()
        .map(|p| state(p))
        .collect::<Result<Vec<_>>>()?;

    let seq_stage = dir.path().join("seq-stage");
    let par_stage = dir.path().join("par-stage");
    for (dataset, stage) in [(&sequential, &seq_stage), (&parallel, &par_stage)] {
        if keyed {
            publish_lance_winners(
                dataset,
                stage,
                "SELECT id AS row_key, id * 7 AS score FROM source",
                Some("row_key"),
                |rows| {
                    if rows.num_rows() == 2 {
                        let keys = rows
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap();
                        assert_eq!(keys.values().as_ref(), &[42, 7]);
                    }
                    let reverse =
                        UInt64Array::from_iter_values((0..rows.num_rows() as u64).rev());
                    Ok(take_record_batch(&rows, &reverse)?)
                },
            )
            .await?;
            let rows = query_stage(stage, "SELECT row_key FROM data")?;
            let left = rows.iter().position(|row| row["row_key"] == 7).unwrap();
            let right = rows.iter().position(|row| row["row_key"] == 42).unwrap();
            assert!(left < right);
        } else {
            run_local(dataset, stage, "SELECT id * 7 AS score FROM source", &[])?;
        }
    }
    let sequential_response: Value =
        serde_json::from_slice(&successful(backfill(&sequential, &seq_stage)?))?;
    assert_eq!(
        sequential_response,
        json!({"dataset_version": baseline + 1})
    );

    let job_path = dir.path().join("backfill.json");
    let job = prepare_backfill_job(&parallel, &par_stage, &job_path)?;
    let receipts = write_parallel_units(&job_path, &job)?;
    assert_eq!(
        lance::Dataset::open(parallel.to_str().unwrap())
            .await?
            .version_id(),
        baseline
    );
    let published: Value =
        serde_json::from_slice(&successful(finalize(&job_path, &receipts)?))?;
    assert_eq!(published, sequential_response);

    for (path, expected) in originals.iter().zip(before) {
        assert_eq!(state(path)?, expected, "{}", path.display());
    }
    for (i, dataset) in [&sequential, &parallel].into_iter().enumerate() {
        let verified = dir.path().join(format!("verified-{i}"));
        run_local(dataset, &verified, "SELECT id, score FROM source", &[])?;
        let rows = query_stage(&verified, "SELECT id, score FROM data ORDER BY id")?;
        assert_eq!(
            rows,
            VISIBLE_IDS.map(|id| json!({"id": id, "score": id * 7}))
        );
    }
    Ok(())
}

#[tokio::test]
async fn parallel_position_backfill_matches_sequential_with_deletions() -> Result<()> {
    compare_backfills(false).await
}

#[tokio::test]
async fn parallel_key_backfill_matches_sequential_after_reordering() -> Result<()> {
    compare_backfills(true).await
}

const NULL_VECTOR_ID: i32 = 7;

fn vector(id: i32, width: i32) -> Vec<f32> {
    (0..width).map(|offset| (id + offset) as f32).collect()
}

async fn nullable_vector_fixture(path: &Path, width: i32) -> Result<u64> {
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let values =
        Float32Array::from_iter_values(IDS.into_iter().flat_map(|id| vector(id, width)));
    let validity = NullBuffer::from(IDS.map(|id| id != NULL_VECTOR_ID).to_vec());
    let vectors =
        FixedSizeListArray::try_new(item, width, Arc::new(values), Some(validity))?;
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("source_vector", vectors.data_type().clone(), true),
        ])),
        vec![Arc::new(Int32Array::from(IDS.to_vec())), Arc::new(vectors)],
    )?;
    InsertBuilder::new(path.to_str().unwrap())
        .with_params(&WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        })
        .execute(vec![batch])
        .await?;
    add_fixture_deletions(path).await
}

async fn assert_nullable_vector_backfill(width: i32, keyed: bool) -> Result<()> {
    let dir = tempdir()?;
    let dataset = dir.path().join("source.lance");
    let uri = dataset.to_str().unwrap();
    let baseline = nullable_vector_fixture(&dataset, width).await?;
    let mut originals = Vec::new();
    list_files(&dataset.join("data"), &mut originals)?;
    list_files(&dataset.join("_deletions"), &mut originals)?;
    assert_eq!(originals.len(), 4);
    let before = originals
        .iter()
        .map(|p| state(p))
        .collect::<Result<Vec<_>>>()?;

    let stage = dir.path().join("stage");
    let projection = format!(
        "arrow_cast(source_vector, 'FixedSizeList({width} x non-null Float32)') AS embedding"
    );
    if keyed {
        publish_lance_winners(
            &dataset,
            &stage,
            &format!("SELECT id AS row_key, {projection} FROM source"),
            Some("row_key"),
            |rows| {
                let reverse =
                    UInt64Array::from_iter_values((0..rows.num_rows() as u64).rev());
                Ok(take_record_batch(&rows, &reverse)?)
            },
        )
        .await?;
    } else {
        run_local(
            &dataset,
            &stage,
            &format!("SELECT {projection} FROM source"),
            &[],
        )?;
    }
    let job_path = dir.path().join("backfill.json");
    let job = prepare_backfill_job(&dataset, &stage, &job_path)?;
    let order = if keyed {
        json!({"key": {"source": "id", "output": "row_key"}})
    } else {
        json!("position")
    };
    assert_eq!(job["order"], order);
    // The planned schema comes from the committed Parquet winners. Lance's
    // read schema represents fixed-size list children as nullable.
    let plan: BackfillPlan = serde_json::from_value(job["plan"].clone())?;
    let field = plan.new_columns().field_with_name("embedding")?;
    assert!(field.is_nullable());
    assert_eq!(
        field.data_type(),
        &DataType::new_fixed_size_list(DataType::Float32, width, false)
    );
    let receipts = write_parallel_units(&job_path, &job)?;
    assert_eq!(lance::Dataset::open(uri).await?.version_id(), baseline);
    let published: Value =
        serde_json::from_slice(&successful(finalize(&job_path, &receipts)?))?;
    assert_eq!(published, json!({"dataset_version": baseline + 1}));

    let updated = lance::Dataset::open(uri).await?;
    assert_eq!(updated.version_id(), baseline + 1);
    assert_eq!(updated.count_deleted_rows().await?, 2);
    let rows = updated
        .scan()
        .project(&["id", "embedding"])?
        .try_into_batch()
        .await?;
    let ids = rows["id"].as_primitive::<Int32Type>();
    let mut visible = ids.values().to_vec();
    visible.sort_unstable();
    assert_eq!(visible, VISIBLE_IDS);
    let schema = rows.schema();
    let field = schema.field_with_name("embedding")?;
    assert!(field.is_nullable());
    let vectors = rows["embedding"].as_fixed_size_list();
    assert_eq!(vectors.value_length(), width);
    assert_eq!(vectors.null_count(), 1);
    for (row, id) in ids.values().iter().copied().enumerate() {
        assert_eq!(vectors.is_null(row), id == NULL_VECTOR_ID, "id {id}");
        if id != NULL_VECTOR_ID {
            let value = vectors.value(row);
            let value = value.as_primitive::<Float32Type>();
            assert_eq!(value.null_count(), 0, "id {id}");
            assert_eq!(value.values().as_ref(), vector(id, width), "id {id}");
        }
    }

    let index: Value = serde_json::from_slice(&successful(
        index_command(&dataset, "embedding", "vector").output()?,
    ))?;
    assert_eq!(
        index,
        json!({"dataset_version": baseline + 2, "index_name": "embedding_ivf_flat"})
    );
    let table = LanceReadOnlyTable::open(
        uri,
        None,
        &LakeTableOptions {
            required_indices: vec![RequiredIndexSpec::Vector {
                column: "embedding".into(),
                dimension: u32::try_from(width)?,
            }],
        },
    )
    .await?;
    assert_eq!(table.dataset_version(), baseline + 2);
    let catalog = Arc::new(LakeSearchCatalog::default());
    catalog.register("items", table.into())?;
    let ctx = SessionContext::new();
    ctx.register_udtf("vector_search", vector_search_function(catalog));
    let query = serde_json::to_string(&vector(9, width))?;
    let hits = ctx
        .sql(&format!(
            "SELECT id FROM vector_search('items','embedding','{query}',3)"
        ))
        .await?
        .collect()
        .await?;
    let hits: Vec<_> = hits
        .iter()
        .flat_map(|batch| {
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(hits, [9, 42]);
    for (path, expected) in originals.iter().zip(before) {
        assert_eq!(state(path)?, expected, "{}", path.display());
    }
    println!(
        "DV vector backfill: width={width} order={order} fragments=2 versions={baseline}->{}/{} visible={visible:?} null={NULL_VECTOR_ID} hits={hits:?} original_files={}",
        baseline + 1,
        baseline + 2,
        originals.len(),
    );
    Ok(())
}

#[tokio::test]
async fn nullable_vector_backfill_position() -> Result<()> {
    assert_nullable_vector_backfill(8, false).await
}

#[tokio::test]
async fn nullable_vector_backfill_key() -> Result<()> {
    assert_nullable_vector_backfill(8, true).await
}

#[tokio::test]
async fn nullable_vector_backfill_1024_dimensions() -> Result<()> {
    assert_nullable_vector_backfill(1024, true).await
}

#[tokio::test]
async fn retries_and_orphans_cannot_publish_without_a_complete_job_receipt_set()
-> Result<()> {
    let dir = tempdir()?;
    let dataset = dir.path().join("source.lance");
    let baseline = fixture_with_deletions(&dataset, &dir.path().join("blob")).await?;
    let stage = dir.path().join("stage");
    run_local(&dataset, &stage, "SELECT id * 7 AS score FROM source", &[])?;
    let job_path = dir.path().join("backfill.json");
    let job = prepare_backfill_job(&dataset, &stage, &job_path)?;
    let ids = fragments(&job);
    let first = ids[0];
    let second = ids[1];
    let winner = Path::new("/")
        .join(job["stage_root"].as_str().unwrap())
        .join(job["winners"][0]["data_rel_path"].as_str().unwrap());
    let data = fs::read(&winner)?;
    fs::write(&winner, b"injected failed attempt")?;
    assert_failure(&write_unit(&job_path, first, 0).output()?, "checksum");
    fs::write(winner, data)?;
    // Simulate losing a successful response after the immutable file was written.
    let orphan = receipt(&job_path, first, 1)?;
    let orphan_uri = Url::parse(orphan["artifact_uri"].as_str().unwrap())?;
    assert!(orphan_uri.to_file_path().unwrap().is_file());
    assert!(!write_unit(&job_path, first, 1).output()?.status.success());
    let first = receipt(&job_path, first, 2)?;
    let second = receipt(&job_path, second, 0)?;
    assert_ne!(orphan["attempt_id"], first["attempt_id"]);
    assert_ne!(orphan["artifact_uri"], first["artifact_uri"]);

    let other_path = dir.path().join("foreign.json");
    let other = prepare_backfill_job(&dataset, &stage, &other_path)?;
    assert_eq!(
        other["plan"]["plan_fingerprint"],
        job["plan"]["plan_fingerprint"]
    );
    let foreign = receipt(&other_path, ids[0], 2)?;
    assert_failure(
        &finalize(&job_path, std::slice::from_ref(&first))?,
        "Expected 2",
    );
    assert_failure(
        &finalize(&job_path, &[first.clone(), second.clone(), orphan])?,
        "Expected 2",
    );
    assert_failure(
        &finalize(&job_path, &[first.clone(), first.clone()])?,
        "Duplicate backfill receipt",
    );
    assert_failure(
        &finalize(&job_path, &[foreign, second.clone()])?,
        "does not belong",
    );
    let mut foreign = second.clone();
    foreign["plan_fingerprint"] = json!("0".repeat(64));
    assert_failure(
        &finalize(&job_path, &[first.clone(), foreign])?,
        "does not belong",
    );
    let mut unknown = second.clone();
    unknown["work_unit"]["fragment_id"] = json!(999);
    assert_failure(
        &finalize(&job_path, &[first.clone(), unknown])?,
        "work unit does not match",
    );
    let mut invalid_job = job.clone();
    invalid_job["unknown"] = json!(true);
    let invalid_path = dir.path().join("invalid.json");
    fs::write(&invalid_path, serde_json::to_vec(&invalid_job)?)?;
    assert_failure(
        &write_unit(&invalid_path, ids[0], 0).output()?,
        "unknown field",
    );
    invalid_job = job;
    invalid_job["winners"][0]["data_bytes"] = json!(1);
    fs::write(&invalid_path, serde_json::to_vec(&invalid_job)?)?;
    assert_failure(
        &write_unit(&invalid_path, ids[0], 0).output()?,
        "fingerprint",
    );
    assert_eq!(
        lance::Dataset::open(dataset.to_str().unwrap())
            .await?
            .version_id(),
        baseline
    );

    let receipts = [first, second];
    let published: Value =
        serde_json::from_slice(&successful(finalize(&job_path, &receipts)?))?;
    assert_eq!(published["dataset_version"], baseline + 1);
    assert_failure(&finalize(&job_path, &receipts)?, "baseline");
    assert_eq!(
        lance::Dataset::open(dataset.to_str().unwrap())
            .await?
            .version_id(),
        baseline + 1
    );
    assert!(orphan_uri.to_file_path().unwrap().is_file());
    Ok(())
}

#[tokio::test]
async fn serve_backfill_commands_coexist_with_a_loaded_stage() -> Result<()> {
    let dir = tempdir()?;
    let dataset = dir.path().join("source.lance");
    let baseline = fixture_with_deletions(&dataset, &dir.path().join("blob")).await?;
    let stage = dir.path().join("stage");
    let mut daemon = Daemon::start()?;
    let stage_job = daemon.success(&json!({"command":"plan","options":{
        "sql":"SELECT id * 7 AS score FROM source", "output_root":stage,
        "lance_tables":[format!("source={}", dataset.display())],
    }}))?;
    let count = stage_job["pending_splits"].as_array().unwrap().len();
    daemon.success(&json!({"command":"load_job","job_id":"stage","job":stage_job}))?;
    for split_id in 0..count {
        let receipt = daemon.success(&json!({
            "command":"run_split","job_id":"stage","split_id":split_id,"attempt_id":0,
        }))?;
        daemon.success(
            &json!({"command":"commit_split","job_id":"stage","receipt":receipt}),
        )?;
    }
    let finalize_stage = json!({"command":"finalize_stage","job_id":"stage"});
    let manifest = daemon.success(&finalize_stage)?;
    let backfill = daemon.success(&json!({
        "command":"prepare_lance_backfill","dataset":dataset,"stage_output_root":stage,
    }))?;
    daemon.success(
        &json!({"command":"load_lance_backfill_job","job_id":"backfill","job":backfill}),
    )?;
    let ids = fragments(&backfill);
    let first = daemon.success(&json!({
        "command":"write_lance_backfill_unit","job_id":"backfill","fragment_id":ids[0],"attempt_id":0,
    }))?;
    let second = daemon.success(&json!({
        "command":"write_lance_backfill_unit","job":backfill,"fragment_id":ids[1],"attempt_id":0,
    }))?;
    assert_eq!(daemon.success(&finalize_stage)?, manifest);
    assert_eq!(
        daemon.success(&json!({
            "command":"finalize_lance_backfill","job":backfill,"receipts":[first,second],
        }))?,
        json!({"dataset_version":baseline + 1})
    );
    assert_eq!(
        daemon.success(&json!({"command":"ping"}))?["protocol"],
        "df-worker-serve-v1"
    );
    assert_eq!(daemon.success(&json!({"command":"shutdown"}))?, Value::Null);
    daemon.finish(false)
}
