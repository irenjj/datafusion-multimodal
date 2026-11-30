// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use tempfile::tempdir;

use super::{Result, input_files, query_stage, successful, worker};

fn plan(input: &Path, root: &Path, job: &Path, sql: &str) -> Command {
    let mut command = worker();
    command
        .args(["plan-dag", "--workers", "4", "--sql", sql, "--table"])
        .arg(format!("t={}", input.display()))
        .arg("--output-root")
        .arg(root)
        .arg("--out")
        .arg(job);
    command
}

fn command(name: &str, job: &Path) -> Command {
    let mut command = worker();
    command.arg(name).arg("--job").arg(job);
    command
}

fn task(job: &Path, stage: u64, task: u64, attempt: u32) -> Command {
    let mut command = command("run-dag-task", job);
    command.args([
        "--stage-id",
        &stage.to_string(),
        "--task-id",
        &task.to_string(),
        "--attempt-id",
        &attempt.to_string(),
    ]);
    command
}

fn finalize(job: &Path, stage: u64) -> Command {
    let mut command = command("finalize-dag", job);
    command.args(["--stage-id", &stage.to_string()]);
    command
}

fn commit(job: &Path, receipt: &[u8]) -> Result<()> {
    let mut child = command("commit-dag-task", job)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(receipt)?;
    successful(child.wait_with_output()?);
    Ok(())
}

fn expect_failure(command: &mut Command, diagnostic: &str) -> Result<()> {
    let result = command.output()?;
    assert!(!result.status.success(), "{result:?}");
    let error = String::from_utf8(result.stderr)?;
    assert!(error.contains(diagnostic), "{error}");
    Ok(())
}

pub(super) fn execute_job(job: &Path, spec: &Value) -> Result<Value> {
    successful(command("start-dag", job).output()?);
    let mut published = Value::Null;
    for stage in spec["dag"]["stages"].as_array().unwrap() {
        let stage_id = stage["stage_id"].as_u64().unwrap();
        for task_id in 0..stage["task_count"].as_u64().unwrap() {
            let receipt = successful(task(job, stage_id, task_id, 0).output()?);
            commit(job, &receipt)?;
        }
        published =
            serde_json::from_slice(&successful(finalize(job, stage_id).output()?))?;
    }
    Ok(published)
}

#[cfg(all(feature = "ai", feature = "lake"))]
#[test]
fn dag_llm_preserves_direct_lance_scan_assignments() -> Result<()> {
    let dir = tempdir()?;
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lance");
    let root = dir.path().join("output");
    let job = dir.path().join("dag.json");
    let sql = "SELECT llm(CAST(id AS VARCHAR), 'mock', '{}') AS result FROM t";
    successful(
        worker()
            .args(["plan-dag", "--workers", "4", "--sql", sql, "--lance-table"])
            .arg(format!("t={}", input.display()))
            .arg("--output-root")
            .arg(&root)
            .arg("--out")
            .arg(&job)
            .output()?,
    );
    let spec: Value = serde_json::from_slice(&fs::read(&job)?)?;
    assert!(spec["dag"]["stages"][0]["task_count"].as_u64().unwrap() > 1);
    let result = execute_job(&job, &spec)?;
    assert_eq!(result["manifest"]["dlq_rows"], 0);
    assert_eq!(
        query_stage(
            &root,
            "SELECT COUNT(*) AS n, COUNT(result) AS accepted FROM data"
        )?,
        [json!({"n": 7, "accepted": 7})]
    );
    Ok(())
}

#[test]
fn spark_overlap_round_trips_through_dag_and_semi_join_keeps_its_scope() -> Result<()> {
    let dir = tempdir()?;
    let input = dir.path().join("input");
    input_files(&input)?;
    let root = dir.path().join("output");
    let job = dir.path().join("dag.json");
    let invalid = "SELECT l.id FROM t l LEFT SEMI JOIN t r ON l.id = r.id WHERE r.id = 7";
    expect_failure(
        plan(&input, &root, &job, invalid).args(["--input-dialect", "spark"]),
        "r.id",
    )?;
    let explicit = "SELECT l.id, arrays_overlap(array(l.id, NULL), array(7)) AS hit
                    FROM t l LEFT SEMI JOIN t r ON l.id = r.id AND r.id > 0 ORDER BY l.id";
    successful(
        plan(&input, &root, &job, explicit)
            .args(["--input-dialect", "spark"])
            .output()?,
    );
    let document = serde_json::from_slice(&fs::read(&job)?)?;
    let result = execute_job(&job, &document)?;
    assert_eq!(result["manifest"]["output_rows"], 2);
    assert_eq!(
        query_stage(&root, "SELECT * FROM data ORDER BY id")?,
        [
            json!({"id": 7, "hit": true}),
            json!({"id": 11, "hit": null}),
        ]
    );
    Ok(())
}

#[test]
fn dag_job_is_deterministic_strict_and_replays_in_new_processes() -> Result<()> {
    let dir = tempdir()?;
    let input = dir.path().join("input");
    input_files(&input)?;
    let root = dir.path().join("output");
    let job = dir.path().join("dag.json");
    let replay = dir.path().join("replay.json");
    let sql = "SELECT id % 5 AS k, SUM(id) AS n FROM t GROUP BY id % 5 ORDER BY k";
    successful(plan(&input, &root, &job, sql).output()?);
    successful(plan(&input, &root, &replay, sql).output()?);
    let bytes = fs::read(&job)?;
    assert_eq!(fs::read(&replay)?, bytes);
    let document: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(document["schema"], "df-dag-job-v1");
    assert!(
        document["dag"]["options"]
            .get("max_segment_bytes")
            .is_none()
    );
    let stages = document["dag"]["stages"].as_array().unwrap();
    assert!(stages.len() >= 3);
    assert_eq!(document["dag"]["root_stage"], stages.len() - 1);
    assert!(!root.exists(), "planning has no publication side effects");

    for (field, value, diagnostic) in [
        (
            "schema",
            json!("df-dag-job-v999"),
            "Unsupported DAG job schema",
        ),
        ("unknown", json!(0), "unknown field"),
    ] {
        let mut invalid = document.clone();
        invalid[field] = value;
        fs::write(&replay, serde_json::to_vec(&invalid)?)?;
        expect_failure(&mut command("start-dag", &replay), diagnostic)?;
    }
    let mut invalid = document.clone();
    invalid["dag"]["stages"][0]["unknown"] = json!(true);
    fs::write(&replay, serde_json::to_vec(&invalid)?)?;
    expect_failure(&mut command("start-dag", &replay), "unknown field")?;

    fs::write(&replay, bytes)?;
    let outcome = execute_job(&replay, &document)?;
    assert_eq!(outcome["manifest"]["output_rows"], 2);
    expect_failure(&mut command("start-dag", &replay), "already used")?;
    let rows = successful(
        worker()
            .args(["query-stage", "--output-root"])
            .arg(&root)
            .args(["--sql", "SELECT k, n FROM data ORDER BY k"])
            .output()?,
    );
    assert_eq!(
        String::from_utf8(rows)?,
        "{\"k\":1,\"n\":11}\n{\"k\":2,\"n\":7}\n"
    );
    Ok(())
}

#[test]
fn dag_serve_rejects_unpublished_dependencies_and_reuses_one_process() -> Result<()> {
    use super::serve::Daemon;

    let dir = tempdir()?;
    let input = dir.path().join("input");
    input_files(&input)?;
    let output = dir.path().join("output");
    let job = dir.path().join("dag.json");
    successful(
        plan(
            &input,
            &output,
            &job,
            "SELECT id % 2 AS k, COUNT(*) AS n FROM t GROUP BY id % 2 ORDER BY k",
        )
        .output()?,
    );
    let spec: Value = serde_json::from_slice(&fs::read(&job)?)?;
    let root = spec["dag"]["root_stage"].as_u64().unwrap();
    let stages = spec["dag"]["stages"].as_array().unwrap();
    let mut daemon = Daemon::start()?;
    daemon.success(&json!({"command":"load_dag","job_id":"one","job":spec}))?;
    let run = |stage_id, task_id, attempt_id| {
        json!({
            "command":"run_dag_task", "job_id":"one",
            "task":{"stage_id":stage_id,"task_id":task_id,"attempt_id":attempt_id},
        })
    };
    daemon.success(&json!({"command":"start_dag","job_id":"one"}))?;
    assert!(
        daemon.send(&run(root, 0, 0))?["error"]["message"]
            .as_str()
            .unwrap()
            .contains("is not published")
    );
    assert_eq!(daemon.send(&run(0, 0, 3))?["ok"], false);
    assert_eq!(
        daemon.send(&json!({"command":"finalize_dag","job_id":"one","stage_id":0}))?["ok"],
        false
    );
    let cleanup = json!({"command":"cleanup_dag","job_id":"one"});
    assert_eq!(daemon.send(&cleanup)?["ok"], false);

    let mut shuffles = Vec::new();
    for stage in stages {
        let stage_id = stage["stage_id"].as_u64().unwrap();
        for task in 0..stage["task_count"].as_u64().unwrap() {
            let receipt = daemon.success(&run(stage_id, task, 0))?;
            let commit =
                json!({"command":"commit_dag_task","job_id":"one","receipt":receipt});
            daemon.success(&commit)?;
            daemon.success(&commit)?;
        }
        let finalize =
            json!({"command":"finalize_dag","job_id":"one","stage_id":stage_id});
        let published = daemon.success(&finalize)?;
        assert_eq!(daemon.success(&finalize)?, published);
        assert_eq!(daemon.send(&run(stage_id, 0, 1))?["ok"], false);
        if let Some(uri) = published["shuffle_manifest_uri"].as_str() {
            let path = url::Url::parse(uri)?.to_file_path().unwrap();
            assert!(path.is_file());
            shuffles.push(path);
        }
    }
    assert!(!shuffles.is_empty());
    daemon.success(&cleanup)?;
    daemon.success(&cleanup)?;
    assert!(shuffles.iter().all(|path| !path.parent().unwrap().exists()));
    let output = successful(
        worker()
            .args(["query-stage", "--output-root"])
            .arg(&output)
            .args(["--sql", "SELECT k, n FROM data"])
            .output()?,
    );
    assert_eq!(String::from_utf8(output)?, "{\"k\":1,\"n\":2}\n");
    assert_eq!(
        daemon.success(&json!({"command":"ping"}))?["protocol"],
        "df-worker-serve-v1"
    );
    daemon.success(&json!({"command":"shutdown"}))?;
    daemon.finish(false)
}

#[cfg(feature = "lake")]
#[test]
fn dag_lake_rebuilds_pinned_sources_across_worker_processes() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for (flag, subdir, output_rows) in [
        ("--paimon-table", "paimon", 5),
        ("--lake-table", "lance", 7),
    ] {
        let root = dir.path().join(subdir);
        let job = dir.path().join(format!("{subdir}.json"));
        successful(
            worker()
                .args([
                    "plan-dag",
                    "--sql",
                    "SELECT id % 3 AS k, COUNT(*) AS n FROM t GROUP BY id % 3 ORDER BY k",
                    flag,
                ])
                .arg(format!("t={}", fixture.join(subdir).display()))
                .arg("--output-root")
                .arg(&root)
                .arg("--out")
                .arg(&job)
                .output()?,
        );
        let spec: Value = serde_json::from_slice(&fs::read(&job)?)?;
        assert_eq!(spec["lake"], true);
        assert!(spec["dag"]["stages"][0]["task_count"].as_u64().unwrap() > 1);
        execute_job(&job, &spec)?;
        let output = successful(
            worker()
                .args(["query-stage", "--output-root"])
                .arg(&root)
                .args(["--sql", "SELECT SUM(n) AS n FROM data"])
                .output()?,
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&output)?,
            json!({"n":output_rows})
        );
    }
    expect_failure(
        worker()
            .args([
                "plan-dag",
                "--sql",
                "SELECT * FROM t",
                "--paimon-table",
                "t=s3://user:fixture-secret@fixture/path",
            ])
            .arg("--output-root")
            .arg(dir.path().join("remote"))
            .arg("--out")
            .arg(dir.path().join("remote.json")),
        "Object store URLs cannot contain embedded credentials",
    )?;
    Ok(())
}

#[cfg(feature = "lake")]
#[test]
fn dag_lake_residuals_preserve_projection_and_limit() -> Result<()> {
    let dir = tempdir()?;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cases: [(&str, &str, &[i32]); 4] = [
        (
            "lance",
            "SELECT id FROM t WHERE id > 7 AND caption LIKE 'clay%' LIMIT 1",
            &[88],
        ),
        (
            "lance",
            "SELECT id FROM t WHERE id > 7 AND (caption LIKE '%dust%' OR id = 9)
             ORDER BY id LIMIT 2",
            &[9, 16],
        ),
        (
            "paimon",
            "SELECT id FROM t WHERE id > 7 AND part LIKE 'c%' LIMIT 1",
            &[99],
        ),
        (
            "paimon",
            "SELECT id FROM t WHERE id > 7 AND (NOT (part LIKE 'a%' OR id = 43) OR id = 9)
             ORDER BY id LIMIT 2",
            &[9, 42],
        ),
    ];
    for (case, (source, sql, expected)) in cases.into_iter().enumerate() {
        let root = dir.path().join(format!("out-{case}"));
        let job = dir.path().join(format!("job-{case}.json"));
        successful(
            worker()
                .args(["plan-dag", "--sql", sql, &format!("--{source}-table")])
                .arg(format!("t={}", fixtures.join(source).display()))
                .arg("--output-root")
                .arg(&root)
                .arg("--out")
                .arg(&job)
                .output()?,
        );
        let spec: Value = serde_json::from_slice(&fs::read(&job)?)?;
        assert_eq!(spec["lake"], true);
        assert!(spec["dag"]["stages"][0]["task_count"].as_u64().unwrap() > 1);
        let published = execute_job(&job, &spec)?;
        assert_eq!(published["manifest"]["output_rows"], expected.len());
        let rows = super::query_stage(&root, "SELECT * FROM data ORDER BY id")?;
        let expected: Vec<_> = expected.iter().map(|id| json!({"id":id})).collect();
        assert_eq!(rows, expected, "{sql}");
    }
    Ok(())
}
