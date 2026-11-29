// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::Int64Array;
use datafusion::arrow::record_batch::RecordBatch;
use object_store::memory::InMemory;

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
    let stage = load_manifest(store, &fixture.stage).await?;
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
