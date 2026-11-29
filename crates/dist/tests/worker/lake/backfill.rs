// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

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
    let children = fragments(&job)
        .into_iter()
        .map(|fragment| {
            Ok(write_unit(&job_path, fragment, 0)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?)
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(children.len(), 2);
    let receipts = children
        .into_iter()
        .map(|child| {
            Ok(serde_json::from_slice(&successful(
                child.wait_with_output()?,
            ))?)
        })
        .collect::<Result<Vec<_>>>()?;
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
