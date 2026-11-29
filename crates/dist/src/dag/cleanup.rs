// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::common::{DataFusionError, Result, exec_err};
use futures::{StreamExt, TryStreamExt, stream};
use object_store::{
    Error as StoreError, GetResultPayload, ObjectStore, ObjectStoreExt, path::Path,
};

use crate::manifest_table::check_local_file;
use crate::sink::{
    MANIFEST_FILE, checksum, json_bytes, parse_attempt_dir, read_json, write_immutable,
};
use crate::{ShuffleStageCoordinator, ShuffleStageReader, gc_stage};

use super::executor::SHUFFLE_MANIFEST;

pub(super) async fn retire_shuffle(
    store: &Arc<dyn ObjectStore>,
    root: &Path,
    marker: &Path,
    task_count: usize,
    load: impl AsyncFnOnce() -> Result<ShuffleStageReader>,
    coordinator: impl FnOnce() -> Result<ShuffleStageCoordinator>,
) -> Result<()> {
    if read_json::<Vec<String>>(store.as_ref(), marker)
        .await?
        .is_none()
    {
        let reader = load().await?;
        let mut paths = owned_paths(store.as_ref(), root, task_count).await?;
        match gc_stage(Arc::clone(store), root, false).await {
            Ok(_) => {
                // Shared GC removes losing attempts. The DAG owns the winners
                // too after its final Parquet boundary has been published.
                paths = owned_paths(store.as_ref(), root, task_count).await?;
            }
            Err(error)
                if reader.manifest().schema_version == 1
                    && matches!(error.find_root(), DataFusionError::Execution(message)
                    if message == &format!("No {MANIFEST_FILE} under {root}")) =>
            {
                // Older workers have only Parquet GC. Check every winning
                // object using the v1 coordinator before retiring this prefix.
                let mut coordinator = coordinator()?;
                for checkpoint in &reader.manifest().winners {
                    if !coordinator.submit(checkpoint.clone()).await? {
                        return exec_err!("Conflicting shuffle winner at {root}");
                    }
                }
            }
            Err(error) => return Err(error),
        }
        let names: Vec<_> = paths.iter().map(Path::as_ref).collect();
        let bytes = json_bytes(&names)?;
        let digest = checksum(&bytes);
        write_immutable(store.as_ref(), marker, bytes, &digest).await?;
    }
    let paths = owned_paths(store.as_ref(), root, task_count).await?;
    let approved = read_json::<Vec<String>>(store.as_ref(), marker)
        .await?
        .expect("retirement inventory is immutable");
    if paths.iter().any(|path| {
        approved
            .binary_search_by(|approved| approved.as_str().cmp(path.as_ref()))
            .is_err()
    }) {
        return exec_err!("Unexpected new object under retiring shuffle {root}");
    }
    let mut deleted =
        store.delete_stream(stream::iter(paths.into_iter().map(Ok)).boxed());
    while let Some(result) = deleted.next().await {
        match result {
            Ok(_) | Err(StoreError::NotFound { .. }) => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

async fn owned_paths(
    store: &dyn ObjectStore,
    root: &Path,
    task_count: usize,
) -> Result<Vec<Path>> {
    let mut paths = Vec::new();
    let mut listing = store.list(Some(root));
    let mut local = None;
    while let Some(object) = listing.try_next().await? {
        let path = object.location;
        let Some(parts) = path.prefix_match(root) else {
            return exec_err!("Object outside retiring shuffle {root}: {path}");
        };
        let relative: Vec<_> = parts.collect();
        let owned = match relative.as_slice() {
            [manifest] => manifest.as_ref() == SHUFFLE_MANIFEST,
            [attempts, directory, file] => {
                attempts.as_ref() == "attempts"
                    && parse_attempt_dir(directory.as_ref()).is_some_and(
                        |(task, attempt)| {
                            task < task_count as u64 && u16::try_from(attempt).is_ok()
                        },
                    )
                    && is_shuffle_file(file.as_ref())
            }
            _ => false,
        };
        if !owned {
            return exec_err!("Unexpected object under retiring shuffle {root}: {path}");
        }
        if local != Some(false) {
            let object = store.get(&path).await?;
            if let GetResultPayload::File(_, physical_path) = object.payload {
                check_local_file(&physical_path).await?;
                local = Some(true);
            } else {
                local = Some(false);
            }
        }
        paths.push(path);
    }
    paths.sort_unstable();
    Ok(paths)
}

fn is_shuffle_file(name: &str) -> bool {
    name == "shuffle.arrow"
        || name
            .strip_prefix("shuffle-")
            .and_then(|index| index.strip_suffix(".arrow"))
            .is_some_and(|index| {
                index.len() == 4
                    && index
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
            })
}
