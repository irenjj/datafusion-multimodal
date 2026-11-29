// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs;
use std::path::Path as FsPath;
use std::process::Command;
use std::sync::Arc;

use datafusion::common::{Result, exec_datafusion_err};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlan, Partitioning, collect};
use datafusion_dist::{
    BroadcastReadCodec, BroadcastStageExec, ConsolidatedShuffleSink,
    DistExtensionRegistry, DistPhysicalCodec, ShuffleManifestRef, ShufflePartitionExec,
    ShuffleReadCodec, ShuffleStageReader, ShuffleWriteOptions,
};
use datafusion_proto::bytes::{
    physical_plan_from_bytes_with_extension_codec,
    physical_plan_to_bytes_with_extension_codec,
};
use object_store::{ObjectStore, local::LocalFileSystem, path::Path};

use super::shuffle::{batch, coordinator, input};

const CHILD_DIR: &str = "DF_DIST_SHUFFLE_WIRE_TEST_DIRECTORY";

#[tokio::test]
async fn shuffle_and_broadcast_codecs_cross_process() -> Result<()> {
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        return decode_in_worker(FsPath::new(&dir)).await;
    }

    let dir = tempfile::tempdir()?;
    let store = local_store(dir.path())?;
    let root = Path::from("stage");
    let data = batch(vec![11, 22, 33])?;
    let schema = data.schema();
    let partitioning = Partitioning::UnknownPartitioning(1);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions::default(),
    )?;
    let mut coordinator = coordinator(
        store.clone(),
        root,
        schema.clone(),
        &partitioning,
        [0],
        None,
    )?;
    assert!(
        coordinator
            .submit(sink.write(0, 0, input(schema, vec![data.clone()])).await?)
            .await?
    );
    let reference = coordinator.publish().await?;
    let reader = ShuffleStageReader::load(store, reference.clone(), 2).await?;
    let ctx = Arc::new(TaskContext::default());
    let shuffle = Arc::new(ShufflePartitionExec::try_new(reader.clone(), 0, &ctx)?);
    let broadcast = Arc::new(BroadcastStageExec::try_new(reader)?);
    let codec = make_codec(ShuffleReadCodec::default())?;
    let plans: [(&str, &str, Arc<dyn ExecutionPlan>); 2] = [
        ("shuffle.pb", "df.dist.shuffle_read", shuffle),
        ("broadcast.pb", "df.dist.broadcast_read", broadcast),
    ];
    for (file, name, plan) in plans {
        assert_eq!(
            collect(Arc::clone(&plan), ctx.clone()).await?,
            std::slice::from_ref(&data)
        );
        let bytes = physical_plan_to_bytes_with_extension_codec(plan, &codec)?;
        assert!(
            bytes
                .windows(name.len())
                .any(|part| part == name.as_bytes())
        );
        let local_prefix = dir.path().as_os_str().as_encoded_bytes();
        assert!(
            !bytes
                .windows(local_prefix.len())
                .any(|part| part == local_prefix)
        );
        assert!(
            physical_plan_from_bytes_with_extension_codec(&bytes, &ctx, &codec).is_err()
        );
        fs::write(dir.path().join(file), bytes)?;
    }
    fs::write(
        dir.path().join("manifest-ref.json"),
        serde_json::to_vec(&reference).unwrap(),
    )?;
    let output = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "wire::shuffle_and_broadcast_codecs_cross_process",
            "--nocapture",
        ])
        .env(CHILD_DIR, dir.path())
        .output()?;
    assert!(
        output.status.success(),
        "child decode failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("worker verified both codecs")
    );
    Ok(())
}

async fn decode_in_worker(dir: &FsPath) -> Result<()> {
    let reference: ShuffleManifestRef =
        serde_json::from_slice(&fs::read(dir.join("manifest-ref.json"))?)
            .map_err(|error| exec_datafusion_err!("{error}"))?;
    let reader = ShuffleStageReader::load(local_store(dir)?, reference, 2).await?;
    let codec = make_codec(ShuffleReadCodec::new([reader])?)?;
    let ctx = Arc::new(TaskContext::default());
    for (file, name) in [
        ("shuffle.pb", "ShufflePartitionExec"),
        ("broadcast.pb", "BroadcastStageExec"),
    ] {
        let plan = physical_plan_from_bytes_with_extension_codec(
            &fs::read(dir.join(file))?,
            &ctx,
            &codec,
        )?;
        assert_eq!(plan.name(), name);
        assert_eq!(
            collect(plan, ctx.clone()).await?,
            [batch(vec![11, 22, 33])?]
        );
    }
    println!("worker verified both codecs");
    Ok(())
}

fn make_codec(read: ShuffleReadCodec) -> Result<DistPhysicalCodec> {
    let mut registry = DistExtensionRegistry::default();
    registry.register(Arc::new(BroadcastReadCodec::new(read.clone())))?;
    registry.register(Arc::new(read))?;
    Ok(DistPhysicalCodec::new(registry))
}

fn local_store(dir: &FsPath) -> Result<Arc<dyn ObjectStore>> {
    Ok(Arc::new(LocalFileSystem::new_with_prefix(dir)?))
}
