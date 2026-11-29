// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use datafusion::common::{DataFusionError, Result, exec_datafusion_err, exec_err};
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{
    Error as StoreError, GetResultPayload, ObjectMeta, ObjectStore, ObjectStoreExt,
};
use serde::Serialize;

use crate::fingerprint::split_fingerprint;
use crate::manifest_table::{check_local_file, validate_manifest};
use crate::replay::replay_workspace;
use crate::shuffle::{
    MANIFEST_NAME as SHUFFLE_MANIFEST_FILE, ShuffleManifest, ShuffleManifestRef,
    ShuffleStageReader, is_shuffle_file,
};
use crate::sink::{
    CHECKPOINT_FILE, DATA_FILE, DLQ_FILE, MANIFEST_FILE, SplitCheckpoint,
    checkpoint_path, checksum, is_sha256, parse_attempt_dir, read_json, stage_path,
    verify_sha256,
};
use crate::{StageManifest, StageOutputReader};

#[cfg(test)]
mod tests;

/// Inventory and outcome of garbage collection across finalized stages.
#[derive(Debug, Default, Serialize)]
pub struct GcReport {
    /// Number of orphan attempt objects found before deletion.
    pub candidate_objects: usize,
    /// Aggregate listed size of those objects in bytes.
    pub candidate_bytes: u64,
    /// Up to 20 candidate paths, relative to the stage directory for a single
    /// stage and relative to the supplied output root for a multi-stage run.
    pub candidate_paths: Vec<String>,
    /// Number of deletions acknowledged by the store.
    pub deleted_objects: usize,
    /// Listed bytes of the objects whose deletion was acknowledged.
    pub deleted_bytes: u64,
    /// Number of manifest, checkpoint and winning Parquet or shuffle objects retained.
    pub retained_objects: usize,
    /// Number of unrecognized objects under `attempts/` left untouched.
    pub skipped: usize,
    /// Listed bytes under the processed stages' preserved `_replay/` prefixes.
    pub replay_bytes: u64,
    /// Number of finalized stages included in the report.
    pub stage_count: usize,
}

/// Remove orphan attempt objects after validating each published stage.
///
/// `output_root` is a store-relative stage or run directory. The run layout
/// supports immediate stage children and the job layout `stages/<fingerprint>/`.
/// All winning files and checkpoints are validated before any deletion. Dry
/// runs only read the store. Manifests, checkpoint markers, winning files and
/// replay workspaces are preserved.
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
    let stages = find_stages(store.as_ref(), output_root).await?;
    let mut report = GcReport {
        stage_count: stages.len(),
        ..Default::default()
    };
    let mut sweeps = Vec::with_capacity(stages.len());
    for (root, kind) in stages {
        let stage = load_stage(store.as_ref(), output_root, root.clone(), kind)
            .await
            .map_err(|error| error.context(format!("Stage GC at {root}")))?;
        let (inventory, candidates) = discover_orphans(store.as_ref(), &stage)
            .await
            .map_err(|error| error.context(format!("Stage GC at {root}")))?;
        report.candidate_bytes =
            sum_bytes(report.candidate_bytes, inventory.candidate_bytes)?;
        report.replay_bytes = sum_bytes(report.replay_bytes, inventory.replay_bytes)?;
        report.candidate_objects += inventory.candidate_objects;
        report.retained_objects += inventory.retained_objects;
        report.skipped += inventory.skipped;
        if report.stage_count == 1 {
            report.candidate_paths = inventory.candidate_paths;
        } else {
            let relative = root
                .prefix_match(output_root)
                .expect("discovered stage under output root");
            let prefix = relative
                .map(|part| part.as_ref().to_owned())
                .collect::<Vec<_>>()
                .join("/");
            report.candidate_paths.extend(
                inventory
                    .candidate_paths
                    .into_iter()
                    .map(|path| format!("{prefix}/{path}")),
            );
            report.candidate_paths.sort_unstable();
            report.candidate_paths.truncate(20);
        }
        sweeps.push((stage, candidates));
    }

    if dry_run {
        return Ok(report);
    }
    for (stage, candidates) in sweeps {
        delete_orphans(store.as_ref(), &stage, candidates, &mut report)
            .await
            .map_err(|error| {
                error.context(format!("Stage GC at {}", stage.stage_root))
            })?;
        verify_readback(Arc::clone(&store), &stage)
            .await
            .map_err(|error| {
                error.context(format!("Stage GC at {}", stage.stage_root))
            })?;
    }
    Ok(report)
}

#[derive(Clone, Copy)]
enum StageKind {
    Parquet,
    Shuffle,
}

impl StageKind {
    fn filename(self) -> &'static str {
        match self {
            Self::Parquet => MANIFEST_FILE,
            Self::Shuffle => SHUFFLE_MANIFEST_FILE,
        }
    }
}

enum Manifest {
    Parquet(StageManifest),
    Shuffle(ShuffleManifest, ShuffleManifestRef),
}

struct GcStage {
    stage_root: Path,
    local_root: Option<PathBuf>,
    manifest: Manifest,
}

async fn find_stages(
    store: &dyn ObjectStore,
    root: &Path,
) -> Result<Vec<(Path, StageKind)>> {
    if let Some(kind) = stage_kind(store, root).await? {
        return Ok(vec![(root.clone(), kind)]);
    }
    let mut candidates = BTreeSet::new();
    for child in store.list_with_delimiter(Some(root)).await?.common_prefixes {
        if child.parent().as_ref() != Some(root) {
            continue;
        }
        match child.filename() {
            Some("attempts" | "splits" | "_replay") => (),
            Some("stages") => {
                candidates.extend(
                    store
                        .list_with_delimiter(Some(&child))
                        .await?
                        .common_prefixes
                        .into_iter()
                        .filter(|path| {
                            path.parent().as_ref() == Some(&child)
                                && path.filename().is_some_and(is_sha256)
                        }),
                );
            }
            _ => {
                candidates.insert(child);
            }
        }
    }
    let mut stages = Vec::new();
    for child in candidates {
        if let Some(kind) = stage_kind(store, &child).await? {
            stages.push((child, kind));
        }
    }
    if stages.is_empty() {
        return exec_err!("No {MANIFEST_FILE} or {SHUFFLE_MANIFEST_FILE} under {root}");
    }
    Ok(stages)
}

async fn stage_kind(store: &dyn ObjectStore, root: &Path) -> Result<Option<StageKind>> {
    let mut selected = None;
    for kind in [StageKind::Parquet, StageKind::Shuffle] {
        let path = root.clone().join(kind.filename());
        match store.head(&path).await {
            Ok(_) if selected.is_some() => {
                return exec_err!("Ambiguous stage manifests at {root}");
            }
            Ok(_) => selected = Some(kind),
            Err(StoreError::NotFound { .. }) => (),
            Err(error) => {
                return Err(DataFusionError::from(error)
                    .context(format!("Stage GC at {root}, check {path}")));
            }
        }
    }
    Ok(selected)
}

async fn load_stage(
    store: &dyn ObjectStore,
    output_root: &Path,
    stage_root: Path,
    kind: StageKind,
) -> Result<GcStage> {
    let manifest_path = stage_root.clone().join(kind.filename());
    let object = store.get(&manifest_path).await?;
    let local_root = if let GetResultPayload::File(_, path) = &object.payload {
        // Anchor to the caller's root even when a discovered child is a symlink.
        let relative: PathBuf = manifest_path
            .prefix_match(output_root)
            .ok_or_else(|| {
                exec_datafusion_err!("Stage manifest is outside its output root")
            })?
            .map(|part| part.as_ref().to_owned())
            .collect();
        let base = path
            .ancestors()
            .nth(relative.components().count())
            .ok_or_else(|| {
                exec_datafusion_err!("Cannot resolve the local stage output root")
            })?;
        let expected = tokio::fs::canonicalize(base).await?.join(relative);
        check_local_file(&expected).await?;
        Some(
            expected
                .parent()
                .expect("manifest has a filename")
                .to_path_buf(),
        )
    } else {
        None
    };
    let bytes = object.bytes().await?;
    let manifest = match kind {
        StageKind::Parquet => {
            let manifest = serde_json::from_slice(&bytes).map_err(|error| {
                exec_datafusion_err!("Invalid stage manifest at {manifest_path}: {error}")
            })?;
            validate_manifest(&manifest, &stage_root)?;
            Manifest::Parquet(manifest)
        }
        StageKind::Shuffle => Manifest::Shuffle(
            ShuffleManifest::decode(&manifest_path, &bytes)?,
            ShuffleManifestRef {
                path: manifest_path.to_string(),
                sha256: checksum(&bytes),
            },
        ),
    };
    Ok(GcStage {
        stage_root,
        local_root,
        manifest,
    })
}

async fn validate_parquet_stage(
    store: &dyn ObjectStore,
    stage: &GcStage,
    manifest: &StageManifest,
) -> Result<(usize, BTreeSet<Path>)> {
    if StageManifest::from_checkpoints(
        &manifest.plan_fingerprint,
        manifest.splits.clone(),
    )? != *manifest
    {
        return exec_err!("Stage manifest totals do not match its checkpoints");
    }
    let markers = validate_markers(store, stage, manifest).await?;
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
    Ok((markers, winners))
}

async fn discover_orphans(
    store: &dyn ObjectStore,
    stage: &GcStage,
) -> Result<(GcReport, Vec<(String, ObjectMeta)>)> {
    let (markers, winners) = match &stage.manifest {
        Manifest::Parquet(manifest) => {
            validate_parquet_stage(store, stage, manifest).await?
        }
        Manifest::Shuffle(manifest, _) => {
            let mut winners = BTreeSet::new();
            for winner in &manifest.winners {
                for (relative, _, _) in winner.objects() {
                    check_local_object(stage, relative).await?;
                    winners.insert(stage_path(&stage.stage_root, relative));
                }
                winner.verify_objects(store, &stage.stage_root).await?;
            }
            (0, winners)
        }
    };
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
    let shuffle = matches!(stage.manifest, Manifest::Shuffle(..));
    let mut listing = store.list(Some(&attempts));
    while let Some(object) = listing.try_next().await? {
        if winners.contains(&object.location) {
            continue;
        }
        let Some(relative) = orphan_path(&attempts, &object.location, shuffle) else {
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
    stage: &GcStage,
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
    stage: &GcStage,
    manifest: &StageManifest,
) -> Result<usize> {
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
                    &manifest.plan_fingerprint,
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
    stage: &GcStage,
    path: &Path,
    plan_fingerprint: &str,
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
        (published_attempt, plan_fingerprint),
        (extra.winning_attempt_id, &extra.plan_fingerprint),
    ] {
        match reservations.get(&attempt) {
            Some(known) if known == fingerprint => (),
            None if replay_reservation_matches(store, stage, attempt, fingerprint)
                .await? =>
            {
                reservations.insert(attempt, fingerprint.to_owned());
            }
            _ => return exec_err!("Checkpoint {path} is absent from the stage manifest"),
        }
    }
    Ok(())
}

async fn replay_reservation_matches(
    store: &dyn ObjectStore,
    stage: &GcStage,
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
    stage: &GcStage,
    path: &Path,
) -> Result<SplitCheckpoint> {
    check_local_path(stage, path).await?;
    read_json(store, path)
        .await?
        .ok_or_else(|| exec_datafusion_err!("Missing checkpoint {path}"))
}

fn orphan_path(attempts: &Path, path: &Path, shuffle: bool) -> Option<String> {
    let mut parts = path.prefix_match(attempts)?;
    let directory = parts.next()?;
    let file = parts.next()?;
    if parts.next().is_some()
        || !(matches!(file.as_ref(), DATA_FILE | DLQ_FILE)
            || (shuffle && is_shuffle_file(file.as_ref())))
    {
        return None;
    }
    let (_, id) = parse_attempt_dir(directory.as_ref())?;
    u16::try_from(id).ok()?;
    Some(format!("attempts/{}/{}", directory.as_ref(), file.as_ref()))
}

async fn validate_winner(
    store: &dyn ObjectStore,
    stage: &GcStage,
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

async fn check_local_prefix(stage: &GcStage, name: &str) -> Result<()> {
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

async fn check_local_object(stage: &GcStage, relative: impl AsRef<FsPath>) -> Result<()> {
    if let Some(root) = &stage.local_root {
        check_local_file(&root.join(relative)).await?;
    }
    Ok(())
}

async fn check_local_path(stage: &GcStage, path: &Path) -> Result<()> {
    if stage.local_root.is_some() {
        let parts = path.prefix_match(&stage.stage_root).ok_or_else(|| {
            exec_datafusion_err!("Object is outside the stage root: {path}")
        })?;
        let relative: PathBuf = parts.map(|part| part.as_ref().to_owned()).collect();
        check_local_object(stage, relative).await?;
    }
    Ok(())
}

fn sum_bytes(total: u64, bytes: u64) -> Result<u64> {
    total
        .checked_add(bytes)
        .ok_or_else(|| exec_datafusion_err!("Stage GC byte count overflow"))
}

async fn verify_readback(store: Arc<dyn ObjectStore>, stage: &GcStage) -> Result<()> {
    let manifest = match &stage.manifest {
        Manifest::Parquet(manifest) => manifest,
        Manifest::Shuffle(_, reference) => {
            check_local_object(stage, SHUFFLE_MANIFEST_FILE).await?;
            ShuffleStageReader::load(store, reference.clone(), 1).await?;
            return Ok(());
        }
    };
    let ctx = SessionContext::new();
    let url = ObjectStoreUrl::parse("stage-gc://output")?;
    ctx.register_object_store(url.as_ref(), store);
    let reader = StageOutputReader::open(&ctx, url, &stage.stage_root).await?;
    if reader.manifest != *manifest {
        return exec_err!("Stage manifest changed during GC");
    }
    for (table, expected) in [
        (reader.data_table(), manifest.output_rows),
        (reader.dlq_table(), manifest.dlq_rows),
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
