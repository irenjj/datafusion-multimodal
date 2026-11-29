// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::Int64Array;
use datafusion::arrow::ipc::writer::StreamWriter;
use datafusion::arrow::record_batch::RecordBatch;
use object_store::memory::InMemory;
use serde_json::{Value, json};

use crate::sink::{
    ArtifactFiles, BackfillOrder, CHECKPOINT_SCHEMA, LakeSplitSource, MANIFEST_FILE,
    attempt_path, checksum, encode_parquet, json_bytes,
};

use super::*;

struct Fixture {
    store: Arc<dyn ObjectStore>,
    stage: Path,
    checkpoint: SplitCheckpoint,
    data: Vec<u8>,
}

impl Fixture {
    async fn new(stage: Path) -> Result<Self> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int64Array::from(vec![9])) as _,
        )])?;
        let data = encode_parquet(&batch.schema(), &[batch], None)?;
        let plan_fingerprint = "a".repeat(64);
        let split = SplitCheckpoint {
            schema: CHECKPOINT_SCHEMA.into(),
            split_fingerprint: split_fingerprint(&plan_fingerprint, &[7]),
            plan_fingerprint,
            split_id: 0,
            winning_attempt_id: 0,
            lake_source: None,
            files: ArtifactFiles {
                data_rel_path: attempt_path(0, 0, DATA_FILE),
                data_sha256: checksum(&data),
                data_bytes: data.len() as u64,
                output_rows: 1,
                dlq_rel_path: Some(attempt_path(0, 0, DLQ_FILE)),
                dlq_sha256: Some(checksum(&data)),
                dlq_rows: 1,
                dlq_by_code: [("RATE_LIMITED".into(), 1)].into(),
            },
            metrics: Default::default(),
        };
        let fixture = Self {
            store,
            stage,
            checkpoint: split,
            data,
        };
        fixture
            .put(&fixture.checkpoint.files.data_rel_path, &fixture.data)
            .await?;
        fixture
            .put(
                fixture.checkpoint.files.dlq_rel_path.as_deref().unwrap(),
                &fixture.data,
            )
            .await?;
        fixture.write_marker(&fixture.checkpoint).await?;
        Ok(fixture)
    }

    async fn put(&self, relative: &str, bytes: &[u8]) -> Result<Path> {
        let path = stage_path(&self.stage, relative);
        self.store.put(&path, bytes.to_vec().into()).await?;
        Ok(path)
    }

    async fn write_marker(&self, split: &SplitCheckpoint) -> Result<()> {
        let path = checkpoint_path(&self.stage, &split.split_fingerprint);
        self.store.put(&path, json_bytes(split)?.into()).await?;
        Ok(())
    }

    async fn publish(&self, split: &SplitCheckpoint) -> Result<()> {
        let manifest = StageManifest::from_checkpoints(
            &split.plan_fingerprint,
            vec![split.clone()],
        )?;
        self.put(MANIFEST_FILE, &json_bytes(&manifest)?).await?;
        Ok(())
    }

    async fn gc(&self, dry_run: bool) -> Result<GcReport> {
        gc_stage(Arc::clone(&self.store), &self.stage, dry_run).await
    }
}

#[tokio::test]
async fn gc_can_repeat_after_a_write_between_listing_and_deletion() -> Result<()> {
    let fixture = Fixture::new(Path::from("stage")).await?;
    fixture.publish(&fixture.checkpoint).await?;
    let orphan = fixture
        .put(&attempt_path(0, 1, DATA_FILE), b"orphan")
        .await?;
    let store = fixture.store.as_ref();
    let stage = load_stage(
        store,
        &fixture.stage,
        fixture.stage.clone(),
        StageKind::Parquet,
    )
    .await?;
    let (mut report, candidates) = discover_orphans(store, &stage).await?;
    let late = fixture.put(&attempt_path(0, 2, DATA_FILE), b"late").await?;

    delete_orphans(store, &stage, candidates, &mut report).await?;
    assert_eq!(report.deleted_objects, 1);
    assert!(matches!(
        store.head(&orphan).await,
        Err(StoreError::NotFound { .. })
    ));
    store.head(&late).await?;
    verify_readback(Arc::clone(&fixture.store), &stage).await?;

    assert_eq!(fixture.gc(false).await?.deleted_objects, 1);
    assert!(matches!(
        store.head(&late).await,
        Err(StoreError::NotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn gc_checks_winning_dlq_and_accepts_manifest_only_lake_provenance() -> Result<()> {
    let fixture =
        Fixture::new(Path::from("job").join("stages").join("a".repeat(64))).await?;
    let mut checkpoint = fixture.checkpoint.clone();
    let orphan = fixture
        .put(&attempt_path(0, 1, DLQ_FILE), b"orphan")
        .await?;
    let dlq = checkpoint.files.dlq_rel_path.clone().unwrap();
    let dlq_path = stage_path(&fixture.stage, &dlq);

    checkpoint.lake_source = Some(LakeSplitSource {
        file_proto: vec![8],
        order: BackfillOrder::Position,
    });
    fixture.publish(&checkpoint).await?;
    let error = fixture.gc(false).await.unwrap_err();
    assert!(error.to_string().contains("fingerprint"), "{error}");
    fixture.store.head(&orphan).await?;

    checkpoint.lake_source.as_mut().unwrap().file_proto = vec![7];
    fixture.publish(&checkpoint).await?;
    fixture.store.delete(&dlq_path).await?;
    let error = fixture.gc(false).await.unwrap_err();
    assert!(error.to_string().contains(DLQ_FILE), "{error}");
    fixture.store.head(&orphan).await?;
    let mut tampered = fixture.data.clone();
    tampered[0] ^= 1;
    fixture.put(&dlq, &tampered).await?;
    let error = fixture.gc(false).await.unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
    fixture.store.head(&orphan).await?;
    fixture.put(&dlq, &fixture.data).await?;

    assert_eq!(fixture.gc(true).await?.candidate_objects, 1);
    let report = fixture.gc(false).await?;
    assert_eq!((report.deleted_objects, report.retained_objects), (1, 4));
    assert_eq!(
        fixture.store.get(&dlq_path).await?.bytes().await?,
        fixture.data
    );
    assert_eq!(fixture.gc(false).await?.deleted_objects, 0);
    Ok(())
}

#[tokio::test]
async fn gc_preserves_replay_workspaces_and_markers_from_losing_attempts() -> Result<()> {
    let fixture = Fixture::new(Path::from("replayed")).await?;
    fixture.publish(&fixture.checkpoint).await?;
    let fingerprint = fixture.checkpoint.plan_fingerprint.as_bytes();
    let workspace_files = [
        fixture
            .put("_replay/00000000/RESERVED", fingerprint)
            .await?,
        fixture
            .put("_replay/00000001/RESERVED", fingerprint)
            .await?,
        fixture
            .put(
                "_replay/00000001/input/part-0000000000000000.parquet",
                b"input",
            )
            .await?,
        fixture
            .put(
                "_replay/00000001/retry/stages/one/STAGE_MANIFEST.json",
                b"retry",
            )
            .await?,
    ];
    let mut other = fixture.checkpoint.clone();
    other.split_fingerprint = "b".repeat(64);
    other.winning_attempt_id = 1;
    other.files.data_rel_path = attempt_path(0, 1, DATA_FILE);
    other.files.dlq_rel_path = Some(attempt_path(0, 1, DLQ_FILE));
    fixture.write_marker(&other).await?;
    let loser = fixture
        .put(&other.files.data_rel_path, &fixture.data)
        .await?;
    let report = fixture.gc(false).await?;
    assert_eq!(report.deleted_objects, 1);
    assert_eq!(report.retained_objects, 5);
    assert_eq!(report.replay_bytes, 128 + 5 + 5);
    for path in workspace_files {
        fixture.store.head(&path).await?;
    }
    fixture
        .store
        .head(&checkpoint_path(&fixture.stage, &other.split_fingerprint))
        .await?;
    assert!(matches!(
        fixture.store.head(&loser).await,
        Err(StoreError::NotFound { .. })
    ));
    assert_eq!(fixture.gc(false).await?.deleted_objects, 0);

    let mut omitted = fixture.checkpoint.clone();
    omitted.split_id = 1;
    omitted.split_fingerprint = "c".repeat(64);
    omitted.files.data_rel_path = attempt_path(1, 0, DATA_FILE);
    omitted.files.dlq_rel_path = None;
    omitted.files.dlq_sha256 = None;
    omitted.files.dlq_rows = 0;
    omitted.files.dlq_by_code.clear();
    fixture.write_marker(&omitted).await?;
    let data = fixture
        .put(&omitted.files.data_rel_path, &fixture.data)
        .await?;
    let error = fixture.gc(false).await.unwrap_err();
    assert!(
        error.to_string().contains("absent from the stage manifest"),
        "{error}"
    );
    fixture.store.head(&data).await?;
    Ok(())
}

#[tokio::test]
async fn gc_mixed_root_validates_all_stages_before_deleting() -> Result<()> {
    let root = Path::from("dag-run");
    let map = root.clone().join("stage-0000000000000001");
    let parquet = Fixture::new(root.clone().join("stage-0000000000000000")).await?;
    parquet.publish(&parquet.checkpoint).await?;
    let store = &parquet.store;
    let parquet_orphan = parquet.put(&attempt_path(0, 1, DATA_FILE), b"data").await?;
    let parquet_skip = parquet
        .put(&attempt_path(0, 1, "shuffle.arrow"), b"skip")
        .await?;

    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from_iter_values(0..192)) as _,
    )])?;
    let schema = batch.schema();
    let mut ipc = Vec::new();
    let mut writer = StreamWriter::try_new(&mut ipc, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    let mut segments = Vec::new();
    let mut slices = Vec::new();
    let mut winner_paths = Vec::new();
    for (index, bytes) in ipc.chunks(1024).enumerate() {
        let relative = attempt_path(0, 0, &format!("shuffle-{index:04x}.arrow"));
        let path = stage_path(&map, &relative);
        store.put(&path, bytes.to_vec().into()).await?;
        segments.push(json!({"object_path": relative, "len": bytes.len(), "sha256": checksum(bytes)}));
        slices.push(json!({
            "segment_idx": index, "offset": 0, "len": bytes.len(),
            "rows": if (index + 1) * 1024 >= ipc.len() { 192 } else { 0 },
            "sha256": checksum(bytes),
        }));
        winner_paths.push(path);
    }
    let manifest_path = map.clone().join("SHUFFLE_MANIFEST.json");
    let manifest = json!({
        "schema_version": 2, "upstream_plan_fingerprint": "b".repeat(64), "schema": schema,
        "partitions": 1, "partitioning": "gather", "ordering": [],
        "winners": [{
            "split_id": 0, "attempt_id": 0, "total_len": ipc.len(), "sha256": checksum(&ipc),
            "segments": segments,
            "partitions": [{"offset": 0, "len": ipc.len(), "rows": 192, "sha256": checksum(&ipc), "slices": slices}],
        }],
    });
    let mut orphans = vec![parquet_orphan];
    for relative in [
        attempt_path(0, 1, "shuffle.arrow"),
        attempt_path(0, 1, "shuffle-0000.arrow"),
        attempt_path(1, 2, "shuffle-0003.arrow"),
        attempt_path(1, 2, DATA_FILE),
        attempt_path(1, 2, DLQ_FILE),
    ] {
        let path = stage_path(&map, &relative);
        store.put(&path, b"orphan".to_vec().into()).await?;
        orphans.push(path);
    }
    let mut preserved = vec![parquet_skip];
    for relative in [
        "attempts/split-0000000000000000-attempt-0001/shuffle-notes.arrow",
        "attempts/split-0000000000000000-attempt-0001/shuffle-10000.arrow",
        "attempts/split-0000000000000000-attempt-0001/shuffle-000F.arrow",
        "attempts/split-0000000000000000-attempt-10000/shuffle-0000.arrow",
        "attempts/split-0-attempt-0001/shuffle-0000.arrow",
        "attempts/split-0000000000000000-attempt-0001/nested/shuffle-0000.arrow",
        "_replay/0000/attempts/split-0000000000000000-attempt-0001/shuffle-0000.arrow",
    ] {
        let path = stage_path(&map, relative);
        store.put(&path, b"preserve".to_vec().into()).await?;
        preserved.push(path);
    }
    for relative in [
        "unpublished/attempts/split-0000000000000000-attempt-0001/shuffle.arrow",
        "_replay/SHUFFLE_MANIFEST.json",
        "_replay/stage-0000000000000009/SHUFFLE_MANIFEST.json",
        "unrelated/nested/SHUFFLE_MANIFEST.json",
    ] {
        let path = stage_path(&root, relative);
        store.put(&path, b"preserve".to_vec().into()).await?;
        preserved.push(path);
    }

    let mut invalid = manifest.clone();
    invalid["winners"][0]["segments"][1]["sha256"] = Value::String("0".repeat(64));
    store
        .put(&manifest_path, json_bytes(&invalid)?.into())
        .await?;
    let err = gc_stage(store.clone(), &root, false)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(map.as_ref()) && err.contains("checksum"),
        "{err}"
    );
    for path in &orphans {
        store.head(path).await?;
    }

    store
        .put(&manifest_path, json_bytes(&manifest)?.into())
        .await?;
    let dry = gc_stage(store.clone(), &root, true).await?;
    assert_eq!(dry.stage_count, 2);
    assert_eq!(
        (
            dry.candidate_objects,
            dry.deleted_objects,
            dry.skipped,
            dry.replay_bytes
        ),
        (6, 0, 7, 8)
    );
    for path in &orphans {
        store.head(path).await?;
    }
    let collected = gc_stage(store.clone(), &root, false).await?;
    assert_eq!(
        (collected.deleted_objects, collected.retained_objects),
        (6, 7)
    );
    assert_eq!(collected.candidate_paths, dry.candidate_paths);
    for path in orphans {
        assert!(
            matches!(store.head(&path).await, Err(StoreError::NotFound { .. })),
            "{path}"
        );
    }
    for path in preserved
        .into_iter()
        .chain(winner_paths)
        .chain([manifest_path])
    {
        store.head(&path).await?;
    }
    assert_eq!(
        gc_stage(store.clone(), &root, false)
            .await?
            .candidate_objects,
        0
    );
    Ok(())
}
