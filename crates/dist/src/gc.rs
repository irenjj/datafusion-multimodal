// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path as FsPath;
use std::sync::Arc;

use datafusion::common::{Result, exec_datafusion_err, exec_err};
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{Error as StoreError, ObjectMeta, ObjectStore, ObjectStoreExt};
use serde::Serialize;

use crate::fingerprint::split_fingerprint;
use crate::manifest_table::{PublishedStage, check_local_file, load_manifest};
use crate::replay::replay_workspace;
use crate::sink::{
    CHECKPOINT_FILE, DATA_FILE, DLQ_FILE, SplitCheckpoint, checkpoint_path, is_sha256,
    parse_attempt_dir, read_json, stage_path, verify_sha256,
};
use crate::{StageManifest, StageOutputReader};

#[cfg(test)]
mod tests;

/// Inventory and outcome of garbage collection for one finalized stage.
#[derive(Debug, Default, Serialize)]
pub struct GcReport {
    /// Number of orphan attempt objects found before deletion.
    pub candidate_objects: usize,
    /// Aggregate listed size of those objects in bytes.
    pub candidate_bytes: u64,
    /// Up to 20 candidate paths relative to the stage directory.
    pub candidate_paths: Vec<String>,
    /// Number of deletions acknowledged by the store.
    pub deleted_objects: usize,
    /// Listed bytes of the objects whose deletion was acknowledged.
    pub deleted_bytes: u64,
    /// Number of manifest, checkpoint and winning Parquet objects retained.
    pub retained_objects: usize,
    /// Number of unrecognized objects under `attempts/` left untouched.
    pub skipped: usize,
    /// Listed bytes under the stage's preserved `_replay/` prefix.
    pub replay_bytes: u64,
}

/// Remove orphan attempt Parquet objects after validating a published stage.
///
/// `output_root` is a store-relative stage directory or a job root with a
/// single finalized stage. All winning files and checkpoints are validated
/// before deletion. Dry runs only read the store. The manifest, all checkpoint
/// markers, winning files and replay workspaces are preserved.
///
/// Publication and winning paths must remain immutable. An attempt that writes
/// new orphan objects after the listing may require another pass. On a delete
/// error, earlier deletions may already have succeeded.
///
/// ```no_run
/// # async fn example() -> datafusion::common::Result<()> {
/// use std::sync::Arc;
/// use datafusion::object_store::{local::LocalFileSystem, path::Path};
/// use datafusion_dist::gc_stage;
///
/// let report = gc_stage(
///     Arc::new(LocalFileSystem::new()),
///     &Path::from("tmp/job-output"),
///     true,
/// ).await?;
/// assert_eq!(report.deleted_objects, 0);
/// println!("{} candidate bytes", report.candidate_bytes);
/// # Ok(())
/// # }
/// ```
pub async fn gc_stage(
    store: Arc<dyn ObjectStore>,
    output_root: &Path,
    dry_run: bool,
) -> Result<GcReport> {
    let stage = load_manifest(store.as_ref(), output_root).await?;
    let (mut report, candidates) = discover_orphans(store.as_ref(), &stage).await?;
    if !dry_run {
        delete_orphans(store.as_ref(), &stage, candidates, &mut report).await?;
        verify_readback(store, &stage).await?;
    }
    Ok(report)
}

async fn discover_orphans(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
) -> Result<(GcReport, Vec<(String, ObjectMeta)>)> {
    let manifest = &stage.manifest;
    if StageManifest::from_checkpoints(
        &manifest.plan_fingerprint,
        manifest.splits.clone(),
    )? != *manifest
    {
        return exec_err!("Stage manifest totals do not match its checkpoints");
    }
    let markers = validate_markers(store, stage).await?;
    let mut winners = BTreeSet::new();
    for split in &manifest.splits {
        let files = &split.files;
        winners.insert(
            validate_winner(
                store,
                stage,
                &files.data_rel_path,
                &files.data_sha256,
                Some(files.data_bytes),
                files.output_rows,
            )
            .await?,
        );
        if let (Some(path), Some(sha256)) = (&files.dlq_rel_path, &files.dlq_sha256) {
            winners.insert(
                validate_winner(store, stage, path, sha256, None, files.dlq_rows).await?,
            );
        }
    }

    let attempts = stage.stage_root.clone().join("attempts");
    let replay = stage.stage_root.clone().join("_replay");
    check_local_prefix(stage, "attempts").await?;
    check_local_prefix(stage, "_replay").await?;
    let mut report = GcReport {
        retained_objects: 1 + markers + winners.len(),
        replay_bytes: store
            .list(Some(&replay))
            .err_into()
            .try_fold(
                0,
                |total, object| async move { sum_bytes(total, object.size) },
            )
            .await?,
        ..Default::default()
    };
    let mut candidates = Vec::new();
    let mut listing = store.list(Some(&attempts));
    while let Some(object) = listing.try_next().await? {
        if winners.contains(&object.location) {
            continue;
        }
        let Some(relative) = orphan_path(&attempts, &object.location) else {
            report.skipped += 1;
            continue;
        };
        check_local_object(stage, &relative).await?;
        report.candidate_bytes = sum_bytes(report.candidate_bytes, object.size)?;
        candidates.push((relative, object));
    }
    candidates.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
    report.candidate_objects = candidates.len();
    report.candidate_paths = candidates
        .iter()
        .take(20)
        .map(|(relative, _)| relative.clone())
        .collect();
    Ok((report, candidates))
}

async fn delete_orphans(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    candidates: Vec<(String, ObjectMeta)>,
    report: &mut GcReport,
) -> Result<()> {
    for (relative, object) in candidates {
        check_local_object(stage, &relative).await?;
        match store.delete(&object.location).await {
            Ok(()) => {
                report.deleted_objects += 1;
                report.deleted_bytes += object.size;
            }
            Err(StoreError::NotFound { .. }) => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

async fn validate_markers(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
) -> Result<usize> {
    let manifest = &stage.manifest;
    let mut markers = BTreeSet::new();
    for split in &manifest.splits {
        let path = checkpoint_path(&stage.stage_root, &split.split_fingerprint);
        let mut marker = read_marker(store, stage, &path).await?;
        if let Some(source) = &split.lake_source {
            if split_fingerprint(&manifest.plan_fingerprint, &source.file_proto)
                != split.split_fingerprint
            {
                return exec_err!("Invalid Lake split fingerprint in stage manifest");
            }
            // Lake finalization adds provenance to the manifest after the marker is written.
            if marker.lake_source.is_none() {
                marker.lake_source.clone_from(&split.lake_source);
            }
        }
        if marker != *split {
            return exec_err!("Checkpoint {path} disagrees with the stage manifest");
        }
        markers.insert(path);
    }

    check_local_prefix(stage, "splits").await?;
    let splits = stage.stage_root.clone().join("splits");
    let mut listing = store.list(Some(&splits));
    let mut retained = markers.len();
    let first_attempt = manifest.splits[0].winning_attempt_id;
    let published_attempt = manifest
        .splits
        .iter()
        .all(|split| split.winning_attempt_id == first_attempt)
        .then_some(first_attempt);
    let mut reservations = BTreeMap::new();
    while let Some(object) = listing.try_next().await? {
        let path = &object.location;
        let Some(mut parts) = path.prefix_match(&splits) else {
            continue;
        };
        if let (Some(fingerprint), Some(file), None) =
            (parts.next(), parts.next(), parts.next())
            && file.as_ref() == CHECKPOINT_FILE
            && !markers.contains(path)
        {
            retained += 1;
            if is_sha256(fingerprint.as_ref()) {
                validate_extra_marker(
                    store,
                    stage,
                    path,
                    published_attempt,
                    &mut reservations,
                )
                .await?;
            }
        }
    }
    Ok(retained)
}

async fn validate_extra_marker(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    path: &Path,
    published_attempt: Option<u32>,
    reservations: &mut BTreeMap<u32, String>,
) -> Result<()> {
    let extra = read_marker(store, stage, path).await?;
    // A replay can publish markers from more than one reserved merge attempt.
    let Some(published_attempt) =
        published_attempt.filter(|&id| id != extra.winning_attempt_id)
    else {
        return exec_err!("Checkpoint {path} is absent from the stage manifest");
    };
    for (attempt, fingerprint) in [
        (published_attempt, &stage.manifest.plan_fingerprint),
        (extra.winning_attempt_id, &extra.plan_fingerprint),
    ] {
        match reservations.get(&attempt) {
            Some(known) if known == fingerprint => (),
            None if replay_reservation_matches(store, stage, attempt, fingerprint)
                .await? =>
            {
                reservations.insert(attempt, fingerprint.clone());
            }
            _ => return exec_err!("Checkpoint {path} is absent from the stage manifest"),
        }
    }
    Ok(())
}

async fn replay_reservation_matches(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    attempt_id: u32,
    fingerprint: &str,
) -> Result<bool> {
    let path = replay_workspace(&stage.stage_root, attempt_id).join("RESERVED");
    match store.get(&path).await {
        Ok(object) => {
            check_local_path(stage, &path).await?;
            Ok(object.bytes().await?.as_ref() == fingerprint.as_bytes())
        }
        Err(StoreError::NotFound { .. }) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

async fn read_marker(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    path: &Path,
) -> Result<SplitCheckpoint> {
    check_local_path(stage, path).await?;
    read_json(store, path)
        .await?
        .ok_or_else(|| exec_datafusion_err!("Missing checkpoint {path}"))
}

fn orphan_path(attempts: &Path, path: &Path) -> Option<String> {
    let mut parts = path.prefix_match(attempts)?;
    let directory = parts.next()?;
    let file = parts.next()?;
    if parts.next().is_some() || !matches!(file.as_ref(), DATA_FILE | DLQ_FILE) {
        return None;
    }
    let (_, id) = parse_attempt_dir(directory.as_ref())?;
    u16::try_from(id).ok()?;
    Some(format!("attempts/{}/{}", directory.as_ref(), file.as_ref()))
}

async fn validate_winner(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    relative: &str,
    sha256: &str,
    bytes: Option<u64>,
    rows: u64,
) -> Result<Path> {
    check_local_object(stage, relative).await?;
    let path = stage_path(&stage.stage_root, relative);
    let meta = store.head(&path).await?;
    if meta.location != path
        || meta.size == 0
        || bytes.is_some_and(|size| size != meta.size)
    {
        return exec_err!("Winning Parquet size mismatch or invalid metadata at {path}");
    }
    verify_sha256(store, &path, sha256).await?;
    let metadata = DFParquetMetadata::new(store, &meta)
        .fetch_metadata()
        .await?;
    if u64::try_from(metadata.file_metadata().num_rows()).ok() != Some(rows) {
        return exec_err!(
            "Winning Parquet row count disagrees with its checkpoint at {path}"
        );
    }
    Ok(path)
}

async fn check_local_prefix(stage: &PublishedStage, name: &str) -> Result<()> {
    if let Some(root) = &stage.local_root {
        let path = root.join(name);
        match tokio::fs::symlink_metadata(&path).await {
            Ok(meta) if meta.is_dir() => (),
            Ok(_) => {
                return exec_err!(
                    "Stage prefix must be a directory without symlinks: {}",
                    path.display()
                );
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

async fn check_local_object(
    stage: &PublishedStage,
    relative: impl AsRef<FsPath>,
) -> Result<()> {
    if let Some(root) = &stage.local_root {
        check_local_file(&root.join(relative)).await?;
    }
    Ok(())
}

async fn check_local_path(stage: &PublishedStage, path: &Path) -> Result<()> {
    if stage.local_root.is_some() {
        let parts = path.prefix_match(&stage.stage_root).ok_or_else(|| {
            exec_datafusion_err!("Object is outside the stage root: {path}")
        })?;
        let relative: std::path::PathBuf =
            parts.map(|part| part.as_ref().to_owned()).collect();
        check_local_object(stage, relative).await?;
    }
    Ok(())
}

fn sum_bytes(total: u64, bytes: u64) -> Result<u64> {
    total
        .checked_add(bytes)
        .ok_or_else(|| exec_datafusion_err!("Stage GC byte count overflow"))
}

async fn verify_readback(
    store: Arc<dyn ObjectStore>,
    stage: &PublishedStage,
) -> Result<()> {
    let ctx = SessionContext::new();
    let url = ObjectStoreUrl::parse("stage-gc://output")?;
    ctx.register_object_store(url.as_ref(), store);
    let reader = StageOutputReader::open(&ctx, url, &stage.stage_root).await?;
    if reader.manifest != stage.manifest {
        return exec_err!("Stage manifest changed during GC");
    }
    for (table, expected) in [
        (reader.data_table(), stage.manifest.output_rows),
        (reader.dlq_table(), stage.manifest.dlq_rows),
    ] {
        let rows = ctx
            .read_table(table)?
            .execute_stream()
            .await?
            .try_fold(0_u64, |total, batch| async move {
                Ok(total + batch.num_rows() as u64)
            })
            .await?;
        if rows != expected {
            return exec_err!("Stage GC read back {rows} rows, expected {expected}");
        }
    }
    Ok(())
}
