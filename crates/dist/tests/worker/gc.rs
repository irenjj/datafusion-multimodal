// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;

fn finalized(root: &Path, input: &Path) -> Result<(std::path::PathBuf, Value)> {
    input_files(input)?;
    let output = worker()
        .args(["run-local", "--sql", "SELECT id FROM t", "--table"])
        .arg(format!("t={}", input.display()))
        .arg("--output-root")
        .arg(root)
        .output()?;
    let manifest: Value = serde_json::from_slice(&successful(output))?;
    let stage = root
        .join("stages")
        .join(manifest["plan_fingerprint"].as_str().unwrap());
    Ok((stage, manifest))
}

fn gc(root: &Path, dry_run: bool) -> Result<Output> {
    let mut command = worker();
    command.args(["gc-stage", "--output-root"]).arg(root);
    if dry_run {
        command.arg("--dry-run");
    }
    Ok(command.output()?)
}

fn write(root: &Path, relative: &str, bytes: &[u8]) -> Result<std::path::PathBuf> {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(&path, bytes)?;
    Ok(path)
}

#[test]
fn gc_stage_dry_run_and_delete_keep_readable_winners() -> Result<()> {
    let dir = tempdir()?;
    let root = dir.path().join("out");
    let (stage, manifest) = finalized(&root, &dir.path().join("input"))?;
    let first_winner = &manifest["splits"][0];
    let winner_path = stage.join(first_winner["data_rel_path"].as_str().unwrap());
    let winner_bytes = fs::read(&winner_path)?;
    let loser = write(
        &stage,
        "attempts/split-0000000000000000-attempt-0001/data.parquet",
        &winner_bytes,
    )?;
    let partial = write(
        &stage,
        "attempts/split-0000000000000001-attempt-0001/data.parquet",
        b"incomplete",
    )?;
    let dlq = write(
        &stage,
        "attempts/split-0000000000000001-attempt-0002/dlq.parquet",
        b"standalone dlq",
    )?;
    let skipped = [
        "attempts/split-0000000000000000-attempt-0000/notes.txt",
        "attempts/split-0000000000000000-attempt-10000/data.parquet",
        "attempts/split-0-attempt-0001/data.parquet",
        "attempts/split-0000000000000000-attempt-0001/nested/data.parquet",
        "attempts/data.parquet",
    ]
    .map(|path| write(&stage, path, b"keep me").unwrap());
    let beside_stage = write(
        &root,
        "attempts/split-0000000000000000-attempt-0001/data.parquet",
        b"outside stage",
    )?;
    let candidates = [&loser, &partial, &dlq];
    let bytes = candidates
        .iter()
        .map(|path| fs::metadata(path).unwrap().len())
        .sum::<u64>();

    let dry: Value = serde_json::from_slice(&successful(gc(&root, true)?))?;
    assert_eq!(dry["candidate_objects"], 3);
    assert_eq!(dry["candidate_bytes"], bytes);
    assert_eq!(dry["candidate_paths"].as_array().unwrap().len(), 3);
    assert_eq!(dry["deleted_objects"], 0);
    assert_eq!(dry["deleted_bytes"], 0);
    assert!(candidates.iter().all(|path| path.exists()));

    let report: Value = serde_json::from_slice(&successful(gc(&stage, false)?))?;
    assert_eq!(report["candidate_objects"], dry["candidate_objects"]);
    assert_eq!(report["candidate_bytes"], dry["candidate_bytes"]);
    assert_eq!(report["deleted_objects"], 3);
    assert_eq!(report["deleted_bytes"], bytes);
    assert_eq!(report["retained_objects"], 5);
    assert_eq!(report["skipped"], skipped.len());
    assert!(candidates.iter().all(|path| !path.exists()));
    assert!(skipped.iter().all(|path| path.exists()));
    assert_eq!(fs::read(beside_stage)?, b"outside stage");
    assert_eq!(fs::read(winner_path)?, winner_bytes);
    assert_eq!(
        query_stage(&root, "SELECT id FROM data ORDER BY id")?,
        [json!({"id": 7}), json!({"id": 11})],
    );
    assert!(query_stage(&root, "SELECT * FROM dlq")?.is_empty());

    let late = write(
        &stage,
        "attempts/split-0000000000000000-attempt-0002/data.parquet",
        b"late write",
    )?;
    let rerun: Value = serde_json::from_slice(&successful(gc(&root, false)?))?;
    assert_eq!(rerun["deleted_objects"], 1);
    assert!(!late.exists());
    let rerun: Value = serde_json::from_slice(&successful(gc(&root, false)?))?;
    assert_eq!(rerun["deleted_objects"], 0);
    Ok(())
}

#[test]
fn gc_stage_rejects_invalid_artifacts_before_deleting() -> Result<()> {
    let dir = tempdir()?;
    let root = dir.path().join("out");
    let (stage, manifest) = finalized(&root, &dir.path().join("input"))?;
    let manifest_path = stage.join("STAGE_MANIFEST.json");
    let manifest_bytes = fs::read(&manifest_path)?;
    let first = &manifest["splits"][0];
    let winner = stage.join(first["data_rel_path"].as_str().unwrap());
    let winner_bytes = fs::read(&winner)?;
    let marker = stage
        .join("splits")
        .join(first["split_fingerprint"].as_str().unwrap())
        .join("COMMITTED.json");
    let marker_bytes = fs::read(&marker)?;
    let orphan = write(
        &stage,
        "attempts/split-0000000000000000-attempt-0001/data.parquet",
        b"orphan",
    )?;
    let refuse = |expected: &str| -> Result<()> {
        let output = gc(&root, false)?;
        assert!(!output.status.success(), "unexpected success: {output:?}");
        let detail = String::from_utf8_lossy(&output.stderr);
        assert!(detail.contains(expected), "{detail}");
        assert!(orphan.exists());
        Ok(())
    };

    fs::remove_file(&manifest_path)?;
    refuse("STAGE_MANIFEST.json")?;
    fs::write(&manifest_path, b"broken manifest")?;
    refuse("Invalid stage manifest")?;
    let mut other_identity = manifest.clone();
    other_identity["plan_fingerprint"] = json!("a".repeat(64));
    fs::write(&manifest_path, serde_json::to_vec(&other_identity)?)?;
    refuse("fingerprint")?;
    let mut bad_totals = manifest.clone();
    bad_totals["llm_requests"] = json!(42);
    fs::write(&manifest_path, serde_json::to_vec(&bad_totals)?)?;
    refuse("totals")?;
    let mut omitted_split = manifest.clone();
    omitted_split["splits"].as_array_mut().unwrap().pop();
    omitted_split["output_rows"] = json!(1);
    fs::write(&manifest_path, serde_json::to_vec(&omitted_split)?)?;
    refuse("absent from the stage manifest")?;

    let mut wrong_rows = manifest.clone();
    wrong_rows["output_rows"] = json!(3);
    wrong_rows["splits"][0]["output_rows"] = json!(2);
    fs::write(&manifest_path, serde_json::to_vec(&wrong_rows)?)?;
    fs::write(&marker, serde_json::to_vec(&wrong_rows["splits"][0])?)?;
    refuse("row count disagrees")?;
    fs::write(&manifest_path, manifest_bytes)?;

    fs::remove_file(&marker)?;
    refuse("COMMITTED.json")?;
    let mut wrong_marker: Value = serde_json::from_slice(&marker_bytes)?;
    wrong_marker["winning_attempt_id"] = json!(1);
    fs::write(&marker, serde_json::to_vec(&wrong_marker)?)?;
    refuse("COMMITTED.json")?;
    fs::write(&marker, marker_bytes)?;

    fs::remove_file(&winner)?;
    refuse("data.parquet")?;
    fs::write(&winner, b"different size")?;
    refuse("size mismatch")?;
    let mut corrupt = winner_bytes.clone();
    corrupt[0] ^= 1;
    fs::write(&winner, corrupt)?;
    refuse("checksum")?;
    fs::write(&winner, winner_bytes)?;
    write(
        &root,
        &format!("stages/{}/STAGE_MANIFEST.json", "e".repeat(64)),
        b"other manifest",
    )?;
    let output = gc(&root, false)?;
    assert!(!output.status.success(), "{output:?}");
    let detail = String::from_utf8_lossy(&output.stderr);
    assert!(
        detail.contains("Invalid stage manifest")
            && detail.contains(&format!("stages/{}", "e".repeat(64))),
        "{detail}"
    );
    assert!(orphan.exists());
    Ok(())
}

#[cfg(unix)]
#[test]
fn gc_stage_rejects_local_symlink_escape_before_deleting() -> Result<()> {
    use std::os::unix::fs::symlink;

    let dir = tempdir()?;
    let root = dir.path().join("out");
    let (stage, _) = finalized(&root, &dir.path().join("input"))?;
    let regular = write(
        &stage,
        "attempts/split-0000000000000000-attempt-0001/data.parquet",
        b"orphan",
    )?;
    let outside = write(dir.path(), "elsewhere/data.parquet", b"outside")?;
    let linked = stage.join("attempts/split-0000000000000000-attempt-0002");
    symlink(outside.parent().unwrap(), &linked)?;
    let output = gc(&root, false)?;
    assert!(!output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("symlinks"));
    assert_eq!(fs::read(&outside)?, b"outside");
    assert!(regular.exists());
    fs::remove_file(&linked)?;

    fs::create_dir(&linked)?;
    symlink(&outside, linked.join("data.parquet"))?;
    let output = gc(&root, false)?;
    assert!(!output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("symlinks"));
    assert_eq!(fs::read(outside)?, b"outside");
    assert!(regular.exists());
    Ok(())
}

async fn local_shuffle_stage(stage: &Path) -> Result<Value> {
    use datafusion::object_store::{local::LocalFileSystem, path::Path as StorePath};
    use datafusion::physical_plan::{Partitioning, stream::RecordBatchStreamAdapter};
    use datafusion_dist::{
        ConsolidatedShuffleSink, ShuffleStageCoordinator, ShuffleWriteOptions,
    };

    let store = Arc::new(LocalFileSystem::new());
    let root = StorePath::from_absolute_path(stage)?;
    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from_iter_values(0..192)) as _,
    )])?;
    let schema = batch.schema();
    let distribution = Partitioning::UnknownPartitioning(1);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        distribution.clone(),
        ShuffleWriteOptions {
            max_segment_bytes: 512,
            ..Default::default()
        },
    )?;
    let mut coordinator = ShuffleStageCoordinator::try_new(
        store,
        root,
        "b".repeat(64),
        schema.clone(),
        &distribution,
        [0],
        None,
    )?;
    let input = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter([Ok(batch)]),
    ));
    assert!(coordinator.submit(sink.write(0, 0, input).await?).await?);
    coordinator.publish().await?;
    Ok(serde_json::from_slice(&fs::read(
        stage.join("SHUFFLE_MANIFEST.json"),
    )?)?)
}

#[tokio::test]
async fn gc_stage_cli_cleans_a_local_mixed_dag_root() -> Result<()> {
    let dir = tempdir()?;
    let root = dir.path().join("dag");
    let (parquet, _) = finalized(&root, &dir.path().join("input"))?;
    let map = root.join("stage-0000000000000001");
    fs::create_dir_all(&map)?;
    let manifest = local_shuffle_stage(&map).await?;
    let winner = map.join(
        manifest["winners"][0]["segments"][1]["object_path"]
            .as_str()
            .unwrap(),
    );
    let winner_bytes = fs::read(&winner)?;
    let parquet_orphan = write(
        &parquet,
        "attempts/split-0000000000000000-attempt-0001/data.parquet",
        b"partial",
    )?;
    let shuffle_orphan = write(
        &map,
        "attempts/split-0000000000000000-attempt-0001/shuffle-0000.arrow",
        b"partial",
    )?;
    let preserved = [
        write(
            &map,
            "attempts/split-0000000000000000-attempt-0001/shuffle-not-a-segment.arrow",
            b"keep",
        )?,
        write(
            &root,
            "unpublished/attempts/split-0000000000000000-attempt-0001/shuffle.arrow",
            b"keep",
        )?,
        write(&root, "_replay/SHUFFLE_MANIFEST.json", b"keep")?,
    ];

    let dry: Value = serde_json::from_slice(&successful(gc(&root, true)?))?;
    assert_eq!(dry["stage_count"], 2);
    assert_eq!(dry["candidate_objects"], 2);
    assert_eq!(dry["deleted_objects"], 0);
    assert!(parquet_orphan.exists() && shuffle_orphan.exists());
    let swept: Value = serde_json::from_slice(&successful(gc(&root, false)?))?;
    assert_eq!(swept["deleted_objects"], 2);
    assert_eq!(swept["skipped"], 1);
    assert!(!parquet_orphan.exists() && !shuffle_orphan.exists());
    assert_eq!(fs::read(winner)?, winner_bytes);
    assert!(preserved.iter().all(|path| path.exists()));
    let rerun: Value = serde_json::from_slice(&successful(gc(&map, false)?))?;
    assert_eq!(rerun["stage_count"], 1);
    assert_eq!(rerun["deleted_objects"], 0);
    assert_eq!(
        query_stage(&root, "SELECT id FROM data ORDER BY id")?,
        [json!({"id": 7}), json!({"id": 11})]
    );
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn gc_stage_rejects_local_shuffle_symlinks_before_deleting() -> Result<()> {
    use std::os::unix::fs::symlink;

    let dir = tempdir()?;
    let root = dir.path().join("dag");
    let stage = root.join("stage-0000000000000000");
    fs::create_dir_all(&stage)?;
    local_shuffle_stage(&stage).await?;
    let orphan = write(
        &stage,
        "attempts/split-0000000000000000-attempt-0001/shuffle-0000.arrow",
        b"partial",
    )?;
    let outside = write(dir.path(), "elsewhere/shuffle-0000.arrow", b"outside")?;
    let linked = stage.join("attempts/split-0000000000000000-attempt-0002");
    let refuse = || -> Result<()> {
        let output = gc(&root, false)?;
        assert!(!output.status.success(), "{output:?}");
        let detail = String::from_utf8_lossy(&output.stderr);
        assert!(detail.contains("symlinks"), "{detail}");
        assert_eq!(fs::read(&outside)?, b"outside");
        assert!(orphan.exists());
        Ok(())
    };

    symlink(outside.parent().unwrap(), &linked)?;
    refuse()?;
    fs::remove_file(&linked)?;
    fs::create_dir(&linked)?;
    symlink(&outside, linked.join("shuffle-0000.arrow"))?;
    refuse()?;
    fs::remove_file(linked.join("shuffle-0000.arrow"))?;

    let outside_stage = dir.path().join("outside-stage");
    fs::create_dir(&outside_stage)?;
    local_shuffle_stage(&outside_stage).await?;
    let outside_orphan = write(
        &outside_stage,
        "attempts/split-0000000000000000-attempt-0001/shuffle-0000.arrow",
        b"outside",
    )?;
    symlink(outside_stage, root.join("stage-0000000000000001"))?;
    refuse()?;
    assert_eq!(fs::read(outside_orphan)?, b"outside");
    Ok(())
}
