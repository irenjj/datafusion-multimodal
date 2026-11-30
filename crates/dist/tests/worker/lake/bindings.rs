// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::Float64Array;
use datafusion_lake::{
    LakeSearchCatalog, LakeTableOptions, LanceReadOnlyTable, RequiredIndexSpec,
    hybrid_search_function, vector_search_function,
};

use super::backfill_tests::copy_directory;
use super::*;
use crate::serve::Daemon;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[tokio::test]
async fn lance_float_comparisons_preserve_datafusion_semantics() -> Result<()> {
    let directory = tempdir()?;
    let dataset = directory.path().join("float.lance");
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as _),
        (
            "score",
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(-f64::NAN),
                None,
                Some(-1.0),
            ])) as _,
        ),
    ])?;
    InsertBuilder::new(dataset.to_str().unwrap())
        .execute(vec![batch])
        .await?;
    let output = directory.path().join("filtered");
    run_local(
        &dataset,
        &output,
        "SELECT id FROM source WHERE score < CAST(0 AS DOUBLE)",
        &[],
    )?;
    assert_eq!(
        query_stage(&output, "SELECT * FROM data ORDER BY id")?,
        [json!({"id":3}), json!({"id":5})]
    );
    Ok(())
}

#[test]
fn paimon_plan_pins_partitioned_splits_across_fresh_worker_processes() -> Result<()> {
    let dir = tempdir()?;
    let source = dir.path().join("items");
    copy_directory(&fixture_path("paimon"), &source)?;
    let latest = source.join("snapshot/LATEST");
    let snapshot = source.join("snapshot/snapshot-2");
    let snapshot_two = fs::read(&snapshot)?;
    let latest_two = fs::read(&latest)?;
    fs::remove_file(&snapshot)?;
    fs::write(&latest, "1")?;

    let output = dir.path().join("output");
    let path = dir.path().join("job.json");
    let sql = "SELECT id, part FROM items";
    let binding = format!("items={}", Url::from_file_path(&source).unwrap());
    successful(
        worker()
            .args(["plan", "--sql", sql, "--paimon-table", &binding, "--out"])
            .arg(&path)
            .arg("--output-root")
            .arg(&output)
            .output()?,
    );
    let job: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let pending = job["pending_splits"].as_array().unwrap();
    assert_eq!(pending.len(), 2);
    assert_eq!(job["lake"], true);
    let mut daemon = Daemon::start()?;
    let serve_job = daemon.success(&json!({"command":"plan", "options":{
        "sql":sql, "output_root":output,
        "paimon_tables":[format!("items={}", source.display())],
    }}))?;
    assert_eq!(serve_job, job);
    daemon.success(&json!({"command":"shutdown"}))?;
    daemon.finish(false)?;

    fs::write(&snapshot, snapshot_two)?;
    fs::write(&latest, latest_two)?;
    for split in pending {
        let attempt = worker()
            .args(["run-split", "--job"])
            .arg(&path)
            .args([
                "--split-id",
                &split["split_id"].to_string(),
                "--attempt-id",
                "0",
            ])
            .output()?;
        let artifact = dir.path().join("receipt.json");
        fs::write(&artifact, successful(attempt))?;
        successful(
            worker()
                .args(["commit-split", "--job"])
                .arg(&path)
                .arg("--artifact")
                .arg(&artifact)
                .output()?,
        );
    }
    let manifest: Value = serde_json::from_slice(&successful(
        worker()
            .args(["finalize-stage", "--job"])
            .arg(&path)
            .output()?,
    ))?;
    assert_eq!(manifest["output_rows"], 4);
    assert_eq!(
        query_stage(&output, "SELECT id, part FROM data ORDER BY id")?,
        [
            json!({"id":7,"part":"a"}),
            json!({"id":9,"part":"a"}),
            json!({"id":42,"part":"b"}),
            json!({"id":43,"part":"b"}),
        ]
    );
    let local = dir.path().join("local");
    let manifest: Value = serde_json::from_slice(&successful(
        worker()
            .current_dir(dir.path())
            .args([
                "run-local",
                "--sql",
                sql,
                "--paimon-table",
                "items=items",
                "--output-root",
            ])
            .arg(&local)
            .output()?,
    ))?;
    assert_eq!(manifest["output_rows"], 5);
    Ok(())
}

#[test]
fn lake_planning_rejects_binding_aliases_across_table_types() -> Result<()> {
    for flag in [
        "--table",
        "--stage-table",
        "--stage-dlq-table",
        "--lance-table",
        "--paimon-table",
    ] {
        let output = worker()
            .args([
                "plan",
                "--sql",
                "SELECT id FROM t",
                "--out",
                "/unused",
                flag,
                "T=/unused",
                "--paimon-table",
                "datafusion.public.t=/unused",
            ])
            .output()?;
        assert_failure(&output, "Duplicate table name");
    }
    Ok(())
}

pub(super) fn index_command(dataset: &Path, column: &str, kind: &str) -> Command {
    let mut command = worker();
    command
        .args(["build-lance-index", "--dataset"])
        .arg(dataset)
        .args(["--column", column, "--kind", kind]);
    command
}

#[test]
fn lance_index_rejects_missing_or_invalid_arguments_without_opening_dataset() -> Result<()>
{
    let dataset = Path::new("/unused");
    for (args, message) in [
        (
            vec!["--metric", "private-value"],
            "--metric must be l2, cosine, or dot",
        ),
        (
            vec!["--num-partitions", "0"],
            "--num-partitions must be a positive u32",
        ),
        (
            vec!["--num-partitions", "4294967296"],
            "--num-partitions must be a positive u32",
        ),
        (vec!["--name", ""], "Invalid --name"),
    ] {
        let output = index_command(dataset, "embedding", "vector")
            .args(args)
            .output()?;
        assert_failure(&output, message);
        assert!(!String::from_utf8_lossy(&output.stderr).contains("private-value"));
    }
    assert_failure(
        &worker()
            .args([
                "build-lance-index",
                "--dataset",
                "/unused",
                "--kind",
                "vector",
            ])
            .output()?,
        "--column is required",
    );
    assert_failure(
        &index_command(dataset, "caption", "fts")
            .args(["--num-partitions", "2"])
            .output()?,
        "apply only to vector indexes",
    );
    Ok(())
}

#[tokio::test]
async fn lance_index_cli_publishes_vector_metrics_and_fts_for_lake_search() -> Result<()>
{
    let dir = tempdir()?;
    for (metric, query, top) in [
        ("l2", "[1, 0]", 42),
        ("cosine", "[1, 0]", 42),
        ("dot", "[1, 0]", 9),
    ] {
        let path = dir.path().join(format!("{metric}.lance"));
        copy_directory(&fixture_path("lance"), &path)?;
        let build = index_command(&path, "embedding", "vector")
            .args([
                "--metric",
                metric,
                "--num-partitions",
                "1",
                "--name",
                "vectors",
            ])
            .output()?;
        let result: Value = serde_json::from_slice(&successful(build))?;
        assert_eq!(result, json!({"dataset_version":3,"index_name":"vectors"}));
        let fts = index_command(&path, "caption", "fts").output()?;
        let result: Value = serde_json::from_slice(&successful(fts))?;
        assert_eq!(
            result,
            json!({"dataset_version":4,"index_name":"caption_fts"})
        );
        assert_failure(
            &index_command(&path, "caption", "fts").output()?,
            "already exists",
        );
        let table = LanceReadOnlyTable::open(
            path.to_str().unwrap(),
            None,
            &LakeTableOptions {
                required_indices: vec![
                    RequiredIndexSpec::Vector {
                        column: "embedding".into(),
                        dimension: 2,
                    },
                    RequiredIndexSpec::FullText {
                        column: "caption".into(),
                    },
                ],
            },
        )
        .await?;
        assert_eq!(table.dataset_version(), 4);
        let catalog = Arc::new(LakeSearchCatalog::default());
        catalog.register("items", table.into())?;
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            vector_search_function(Arc::clone(&catalog)),
        );
        ctx.register_udtf("hybrid_search", hybrid_search_function(catalog));
        let vector = ctx
            .sql(&format!(
                "SELECT id FROM vector_search('items','embedding','{query}',1)"
            ))
            .await?
            .collect()
            .await?;
        assert_eq!(
            vector[0]["id"]
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            top
        );
        let hybrid = ctx.sql(&format!(
            "SELECT id FROM hybrid_search('items','embedding','{query}','caption','quartz',2,60,0.001,1.0)"
        )).await?.collect().await?;
        assert_eq!(
            hybrid[0]["id"]
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .as_ref(),
            &[9, 7]
        );
    }
    Ok(())
}
