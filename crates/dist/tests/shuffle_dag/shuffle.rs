// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::Ordering;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::ipc::writer::StreamWriter;
use datafusion::common::Result;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::{
    Partitioning, SendableRecordBatchStream, collect, collect_partitioned,
    repartition::RepartitionExec, sorts::sort_preserving_merge::SortPreservingMergeExec,
    stream::RecordBatchStreamAdapter,
};
use datafusion_dist::{
    ConsolidatedShuffleSink, ShuffleCompression, ShuffleManifestRef,
    ShufflePartitionExec, ShuffleStageCoordinator, ShuffleStageReader,
    ShuffleWriteOptions,
};
use futures::stream;
use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::store::CountingStore;

pub(super) fn batch(ids: Vec<i64>) -> Result<RecordBatch> {
    Ok(RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from(ids)) as _,
    )])?)
}

pub(super) fn input(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(batches.into_iter().map(Ok)),
    ))
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect()
}

pub(super) fn coordinator(
    store: Arc<dyn ObjectStore>,
    root: Path,
    schema: SchemaRef,
    partitioning: &Partitioning,
    splits: impl IntoIterator<Item = u64>,
    ordering: Option<&LexOrdering>,
) -> Result<ShuffleStageCoordinator> {
    ShuffleStageCoordinator::try_new(
        store,
        root,
        "71".repeat(32),
        schema,
        partitioning,
        splits,
        ordering,
    )
}

#[tokio::test]
async fn consolidated_attempt_is_immutable() -> Result<()> {
    let original = batch(vec![1, 2, 3])?;
    let sink = ConsolidatedShuffleSink::try_new(
        Arc::new(InMemory::new()),
        Path::from("stage"),
        original.schema(),
        Partitioning::UnknownPartitioning(1),
        ShuffleWriteOptions {
            buffer_bytes: 0,
            ..Default::default()
        },
    )?;
    let split = || input(original.schema(), vec![original.clone()]);
    let checkpoint = sink.write(42, 7, split()).await?;
    assert_eq!(checkpoint, sink.write(42, 7, split()).await?);
    assert_eq!(
        checkpoint.object_path,
        "attempts/split-000000000000002a-attempt-0007/shuffle.arrow"
    );
    assert_eq!(checkpoint.partitions[0].rows, 3);
    let changed = input(original.schema(), vec![batch(vec![7, 8, 9])?]);
    assert!(
        sink.write(42, 7, changed)
            .await
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    Ok(())
}

#[tokio::test]
async fn default_shuffle_segments_one_ipc_message_across_two_puts() -> Result<()> {
    const SEGMENT_BYTES: usize = 64 * 1024 * 1024;
    let store = Arc::new(CountingStore::default());
    let root = Path::from("default-segment");
    let data = batch((0..(SEGMENT_BYTES as i64 / 8 + 16)).collect())?;
    let schema = data.schema();
    let partitioning = Partitioning::RoundRobinBatch(2);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions::default(),
    )?;
    let checkpoint = sink
        .write(0, 0, input(schema.clone(), vec![data.clone()]))
        .await?;
    assert_eq!(store.puts.load(Ordering::Relaxed), 2);
    assert_eq!(checkpoint.segments[0].len, SEGMENT_BYTES as u64);
    assert!(checkpoint.segments[1].len > 8);
    let mut stage = coordinator(store.clone(), root, schema, &partitioning, [0], None)?;
    assert!(stage.submit(checkpoint).await?);
    let reader =
        ShuffleStageReader::load(store.clone(), stage.publish().await?, 1).await?;
    let ctx = Arc::new(TaskContext::default());
    let full = ShufflePartitionExec::try_new(reader.clone(), 0, &ctx)?;
    assert_eq!(collect(Arc::new(full), ctx.clone()).await?, [data]);
    assert_eq!(store.ranges.load(Ordering::Relaxed), 2);
    let empty = ShufflePartitionExec::try_new(reader, 1, &ctx)?;
    assert!(collect(Arc::new(empty), ctx).await?.is_empty());
    assert_eq!(store.ranges.load(Ordering::Relaxed), 2);
    Ok(())
}

#[tokio::test]
async fn segmented_buckets_share_objects_and_a_v2_stage_can_include_v1_winners()
-> Result<()> {
    let store = Arc::new(CountingStore::default());
    let root = Path::from("mixed-winners");
    let expected = [batch((0..168).collect())?, batch(vec![200, 201])?];
    let schema = expected[0].schema();
    let partitioning = Partitioning::RoundRobinBatch(3);
    let mut stage = coordinator(
        store.clone(),
        root.clone(),
        schema.clone(),
        &partitioning,
        [7, 8],
        None,
    )?;
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root,
        schema.clone(),
        partitioning,
        ShuffleWriteOptions {
            buffer_bytes: 0,
            max_put_bytes: 512,
            max_segment_bytes: 1024,
            ..Default::default()
        },
    )?;
    let multi = sink
        .write(7, 0, input(schema.clone(), expected.to_vec()))
        .await?;
    let first = multi.partitions[0].slices.last().unwrap();
    let next = &multi.partitions[1].slices[0];
    assert_eq!(next.segment_idx, first.segment_idx);
    assert_eq!(next.offset, first.offset + first.len);
    assert!(multi.segments.iter().all(|segment| segment.len <= 512));
    assert!(multi.object_path.is_empty());
    assert!(multi.partitions[2].slices.is_empty());
    let empty = sink.write(8, 0, input(schema, vec![])).await?;
    assert_eq!(empty.total_len, 0);
    assert!(empty.segments.is_empty());
    assert!(empty.object_path.ends_with("/shuffle.arrow"));
    assert!(stage.submit(multi.clone()).await?);
    assert!(stage.submit(empty.clone()).await?);
    let reader =
        ShuffleStageReader::load(store.clone(), stage.publish().await?, 2).await?;
    assert_eq!(reader.manifest().schema_version, 2);
    assert_eq!(reader.manifest().winners, [multi.clone(), empty]);
    let ctx = Arc::new(TaskContext::default());
    for (bucket, range) in multi.partitions.iter().enumerate() {
        let before = store.ranges.load(Ordering::Relaxed);
        let read = ShufflePartitionExec::try_new(reader.clone(), bucket, &ctx)?;
        let expected = expected
            .get(bucket)
            .map(std::slice::from_ref)
            .unwrap_or_default();
        assert_eq!(collect(Arc::new(read), ctx.clone()).await?, expected);
        assert_eq!(
            store.ranges.load(Ordering::Relaxed) - before,
            range.slices.len()
        );
    }
    Ok(())
}

#[tokio::test]
async fn segmented_attempt_retries_immutable_puts_and_never_publishes_partial_data()
-> Result<()> {
    let store = Arc::new(InMemory::new());
    let root = Path::from("segment-retry");
    let data = batch((0..192).collect())?;
    let schema = data.schema();
    let partitioning = Partitioning::UnknownPartitioning(1);
    let mut stage = coordinator(
        store.clone(),
        root.clone(),
        schema.clone(),
        &partitioning,
        [42],
        None,
    )?;
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning,
        ShuffleWriteOptions {
            buffer_bytes: 0,
            max_segment_bytes: 512,
            ..Default::default()
        },
    )?;
    let segment = |index: u16| {
        Path::from(format!(
            "{root}/attempts/split-000000000000002a-attempt-0007/shuffle-{index:04x}.arrow"
        ))
    };
    store
        .put(&segment(1), b"conflicting".to_vec().into())
        .await?;
    let attempt = || input(schema.clone(), vec![data.clone()]);
    let err = sink.write(42, 7, attempt()).await.unwrap_err().to_string();
    assert!(
        err.contains("checksum") && err.contains("shuffle-0001.arrow"),
        "{err}"
    );
    assert_eq!(store.head(&segment(0)).await?.size, 512);
    assert_eq!(
        store.get(&segment(1)).await?.bytes().await?,
        b"conflicting".as_slice()
    );
    assert!(
        stage
            .publish()
            .await
            .unwrap_err()
            .to_string()
            .contains("incomplete")
    );
    assert!(matches!(
        store
            .head(&root.clone().join("SHUFFLE_MANIFEST.json"))
            .await,
        Err(object_store::Error::NotFound { .. })
    ));

    store.delete(&segment(1)).await?;
    let checkpoint = sink.write(42, 7, attempt()).await?;
    assert_eq!(checkpoint, sink.write(42, 7, attempt()).await?);
    let last = Path::from(format!(
        "{root}/{}",
        checkpoint.segments.last().unwrap().object_path
    ));
    store.delete(&last).await?;
    assert!(
        stage
            .submit(checkpoint.clone())
            .await
            .unwrap_err()
            .to_string()
            .contains(last.as_ref())
    );
    assert!(stage.publish().await.is_err());
    let resumed = sink.write(42, 7, attempt()).await?;
    assert_eq!(checkpoint, resumed);
    let mut changed: Vec<_> = (0..192).collect();
    changed[191] = 300;
    let err = sink
        .write(42, 7, input(schema, vec![batch(changed)?]))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("checksum") && err.contains(last.as_ref()),
        "{err}"
    );
    assert!(stage.submit(resumed).await?);
    stage.publish().await?;
    Ok(())
}

#[tokio::test]
async fn v1_manifest_and_checkpoint_read_without_segment_fields() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let root = Path::from("legacy");
    let data = batch(vec![7, 11, 17])?;
    let schema = data.schema();
    let mut writer = StreamWriter::try_new(Vec::new(), &schema)?;
    writer.write(&data)?;
    let ipc = writer.into_inner()?;
    let sha = hex::encode(Sha256::digest(&ipc));
    let object_path = "attempts/split-0000000000000000-attempt-0000/shuffle.arrow";
    let checkpoint = json!({
        "split_id": 0, "attempt_id": 0, "object_path": object_path, "total_len": ipc.len(),
        "partitions": [{"offset": 0, "len": ipc.len(), "rows": 3, "sha256": sha}], "sha256": sha,
    });
    store
        .put(&Path::from(format!("{root}/{object_path}")), ipc.into())
        .await?;
    let manifest = json!({
        "schema_version": 1, "upstream_plan_fingerprint": "71".repeat(32), "schema": schema,
        "partitions": 1, "partitioning": "gather", "ordering": [], "winners": [checkpoint],
    });
    let path = root.clone().join("SHUFFLE_MANIFEST.json");
    let reference = put_manifest_json(&store, &path, &manifest).await?;
    let reader = ShuffleStageReader::load(store, reference, 1).await?;
    assert_eq!(reader.manifest().schema_version, 1);
    assert_eq!(
        serde_json::to_value(&reader.manifest().winners[0]).unwrap(),
        checkpoint
    );
    let ctx = Arc::new(TaskContext::default());
    let read = ShufflePartitionExec::try_new(reader, 0, &ctx)?;
    assert_eq!(collect(Arc::new(read), ctx).await?, [data]);
    Ok(())
}

async fn put_manifest_json(
    store: &InMemory,
    path: &Path,
    manifest: &Value,
) -> Result<ShuffleManifestRef> {
    let bytes = serde_json::to_vec(manifest).unwrap();
    let sha256 = hex::encode(Sha256::digest(&bytes));
    store.put(path, bytes.into()).await?;
    Ok(ShuffleManifestRef {
        path: path.to_string(),
        sha256,
    })
}

#[tokio::test]
async fn segmented_reader_rejects_bad_layout_lengths_checksums_and_rows() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let root = Path::from("segment-tamper");
    let data = batch((0..192).collect())?;
    let schema = data.schema();
    let partitioning = Partitioning::UnknownPartitioning(1);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions {
            max_segment_bytes: 512,
            ..Default::default()
        },
    )?;
    let mut stage = coordinator(
        store.clone(),
        root.clone(),
        schema.clone(),
        &partitioning,
        [0],
        None,
    )?;
    let winner = sink.write(0, 0, input(schema, vec![data])).await?;
    assert!(stage.submit(winner.clone()).await?);
    let reference = stage.publish().await?;
    let reader = ShuffleStageReader::load(store.clone(), reference.clone(), 1).await?;
    let valid = serde_json::to_value(reader.manifest()).unwrap();
    let manifest_path = Path::from(reference.path.as_str());
    let mut wrong_version = valid.clone();
    wrong_version["schema_version"] = json!(1);
    let wrong_version = put_manifest_json(&store, &manifest_path, &wrong_version).await?;
    assert!(
        ShuffleStageReader::load(store.clone(), wrong_version, 1)
            .await
            .unwrap_err()
            .to_string()
            .contains("v1")
    );

    for (field, value) in [("segment_idx", 1), ("offset", 1), ("len", 511), ("rows", 1)] {
        let mut invalid = valid.clone();
        invalid["winners"][0]["partitions"][0]["slices"][0][field] = json!(value);
        let altered = put_manifest_json(&store, &manifest_path, &invalid).await?;
        let error = ShuffleStageReader::load(store.clone(), altered, 1)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("Invalid shuffle slice"), "{field}: {error}");
    }

    let ctx = Arc::new(TaskContext::default());
    let read_error = |reader| {
        let ctx = ctx.clone();
        async move {
            let read = ShufflePartitionExec::try_new(reader, 0, &ctx)?;
            let limit = datafusion::physical_plan::limit::GlobalLimitExec::new(
                Arc::new(read),
                0,
                Some(1),
            );
            Ok::<_, datafusion::common::DataFusionError>(
                collect(Arc::new(limit), ctx).await.unwrap_err().to_string(),
            )
        }
    };
    let mut bad_hash = valid.clone();
    bad_hash["winners"][0]["partitions"][0]["sha256"] = json!("0".repeat(64));
    let altered = put_manifest_json(&store, &manifest_path, &bad_hash).await?;
    let error =
        read_error(ShuffleStageReader::load(store.clone(), altered, 1).await?).await?;
    assert!(error.contains("bucket checksum"), "{error}");

    let mut bad_rows = valid;
    let range = &mut bad_rows["winners"][0]["partitions"][0];
    range["rows"] = json!(193);
    range["slices"].as_array_mut().unwrap().last_mut().unwrap()["rows"] = json!(193);
    let altered = put_manifest_json(&store, &manifest_path, &bad_rows).await?;
    let error =
        read_error(ShuffleStageReader::load(store.clone(), altered, 1).await?).await?;
    assert!(error.contains("expected 193 rows, found 192"), "{error}");

    let path = Path::from(format!("{root}/{}", winner.segments[1].object_path));
    let original = store.get(&path).await?.bytes().await?;
    let mut corrupt = original.to_vec();
    corrupt[0] ^= 1;
    store.put(&path, corrupt.into()).await?;
    let error = read_error(reader.clone()).await?;
    assert!(error.contains("range length or checksum"), "{error}");
    let mut appended = original.to_vec();
    appended.push(0);
    store.put(&path, appended.into()).await?;
    let error = read_error(reader).await?;
    assert!(error.contains("object or range length"), "{error}");
    Ok(())
}

#[test]
fn segment_limit_rejects_tiny_or_oversized_objects() -> Result<()> {
    let schema = batch(vec![])?.schema();
    for max_segment_bytes in [511, 5 * 1024 * 1024 * 1024 + 1] {
        let error = ConsolidatedShuffleSink::try_new(
            Arc::new(InMemory::new()),
            Path::from("invalid-segment-limit"),
            schema.clone(),
            Partitioning::UnknownPartitioning(1),
            ShuffleWriteOptions {
                max_segment_bytes,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("Shuffle segment limit"),
            "{error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn six_maps_six_conditional_puts_and_empty_buckets_skip_ranges() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let root = Path::from("counts");
    let batches = batch(vec![5, 6, 7])?;
    let schema = batches.schema();
    let partitioning = Partitioning::RoundRobinBatch(16);
    let mut coordinator = coordinator(
        store.clone(),
        root.clone(),
        schema.clone(),
        &partitioning,
        0..6,
        None,
    )?;
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root,
        schema.clone(),
        partitioning,
        ShuffleWriteOptions::default(),
    )?;
    let mut expected = [0_usize; 16];
    for split in 0..6 {
        let checkpoint = sink
            .write_partition(
                split as u64,
                0,
                split,
                6,
                input(schema.clone(), vec![batches.clone()]),
            )
            .await?;
        for (bucket, range) in checkpoint.partitions.iter().enumerate() {
            expected[bucket] += usize::from(range.len != 0);
        }
        assert!(coordinator.submit(checkpoint).await?);
    }
    assert_eq!(store.puts.load(Ordering::Relaxed), 6);
    let reference = coordinator.publish().await?;
    assert_eq!(store.puts.load(Ordering::Relaxed), 7);
    let reader = ShuffleStageReader::load(store.clone(), reference, 3).await?;
    let mut empty = 0;
    let ctx = Arc::new(TaskContext::default());
    for (bucket, requests) in expected.into_iter().enumerate() {
        let before = store.ranges.load(Ordering::Relaxed);
        let read = ShufflePartitionExec::try_new(reader.clone(), bucket, &ctx)?;
        let batches = collect(Arc::new(read), ctx.clone()).await?;
        assert_eq!(store.ranges.load(Ordering::Relaxed) - before, requests);
        assert_eq!(ids(&batches).len(), requests * 3);
        empty += usize::from(requests == 0);
    }
    assert_eq!(empty, 10);
    assert_eq!(store.ranges.load(Ordering::Relaxed), 6);
    println!("M=6, P=16, map PUTs=6, nonempty range GETs=6, empty buckets={empty}");
    Ok(())
}

#[tokio::test]
async fn native_hash_and_round_robin_partition_membership() -> Result<()> {
    let inputs = (0..3)
        .map(|part| {
            (0..12)
                .map(|index| {
                    batch(vec![part * 1000 + index * 2, part * 1000 + index * 2 + 1])
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let schema = inputs[0][0].schema();
    let store = Arc::new(InMemory::new());
    let ctx = Arc::new(TaskContext::default());
    for partitioning in [
        Partitioning::Hash(vec![Arc::new(Column::new("id", 0))], 7),
        Partitioning::RoundRobinBatch(7),
    ] {
        let root = Path::from(format!(
            "compare-{}",
            usize::from(matches!(partitioning, Partitioning::Hash(..)))
        ));
        let mut coordinator = coordinator(
            store.clone(),
            root.clone(),
            schema.clone(),
            &partitioning,
            0..3,
            None,
        )?;
        let sink = ConsolidatedShuffleSink::try_new(
            store.clone(),
            root,
            schema.clone(),
            partitioning.clone(),
            ShuffleWriteOptions::default(),
        )?;
        for (split, batches) in inputs.iter().enumerate() {
            let checkpoint = sink
                .write_partition(
                    split as u64,
                    0,
                    split,
                    inputs.len(),
                    input(schema.clone(), batches.clone()),
                )
                .await?;
            assert!(coordinator.submit(checkpoint).await?);
        }
        let source = MemorySourceConfig::try_new_exec(&inputs, schema.clone(), None)?;
        let native = Arc::new(RepartitionExec::try_new(source, partitioning)?);
        let expected = collect_partitioned(native, ctx.clone()).await?;
        let reader =
            ShuffleStageReader::load(store.clone(), coordinator.publish().await?, 2)
                .await?;
        for (bucket, expected) in expected.iter().enumerate() {
            let read = ShufflePartitionExec::try_new(reader.clone(), bucket, &ctx)?;
            let mut actual = ids(&collect(Arc::new(read), ctx.clone()).await?);
            let mut expected = ids(expected);
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected, "bucket {bucket}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn sorted_winners_merge_with_bounded_range_concurrency() -> Result<()> {
    let store = Arc::new(CountingStore::default());
    let root = Path::from("sorted");
    let schema = batch(vec![])?.schema();
    let partitioning = Partitioning::UnknownPartitioning(1);
    let order =
        LexOrdering::new([datafusion::physical_expr::PhysicalSortExpr::new_default(
            Arc::new(Column::new("id", 0)),
        )])
        .unwrap();
    let mut coordinator = coordinator(
        store.clone(),
        root.clone(),
        schema.clone(),
        &partitioning,
        0..5,
        Some(&order),
    )?;
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root,
        schema.clone(),
        partitioning,
        ShuffleWriteOptions::default(),
    )?;
    for split in (0..5_u64).rev() {
        let rows = (0..3).map(|row| row * 5 + split as i64).collect();
        let data = input(schema.clone(), vec![batch(rows)?]);
        assert!(
            coordinator
                .submit(sink.write(split, 0, data).await?)
                .await?
        );
    }
    let reader =
        ShuffleStageReader::load(store.clone(), coordinator.publish().await?, 2).await?;
    let order_ctx = Arc::new(TaskContext::default());
    let read = ShufflePartitionExec::try_new(reader, 0, &order_ctx)?;
    let plan = SortPreservingMergeExec::new(order, Arc::new(read)).with_fetch(Some(11));
    let merged = collect(Arc::new(plan), order_ctx).await?;
    assert_eq!(ids(&merged), (0..11).collect::<Vec<_>>());
    assert_eq!(store.ranges.load(Ordering::Relaxed), 5);
    assert_eq!(store.peak_ranges.load(Ordering::Relaxed), 2);
    Ok(())
}

#[tokio::test]
async fn compression_modes_write_and_read() -> Result<()> {
    let plain = ShuffleWriteOptions::default();
    assert_eq!(plain.compression, ShuffleCompression::Uncompressed);
    let data = batch(vec![41; 4096])?;
    let schema = data.schema();
    let store = Arc::new(InMemory::new());
    let mut plain_len = 0;
    for compression in [
        plain.compression,
        ShuffleCompression::Lz4,
        ShuffleCompression::Zstd,
    ] {
        let root = Path::from(format!("{compression:?}"));
        let partitioning = Partitioning::UnknownPartitioning(1);
        let sink = ConsolidatedShuffleSink::try_new(
            store.clone(),
            root.clone(),
            schema.clone(),
            partitioning.clone(),
            ShuffleWriteOptions {
                compression,
                ..plain
            },
        );
        let available = compression.is_available();
        println!("Arrow IPC {compression:?}: available={available}");
        // The pinned DataFusion physical-plan crate enables both IPC codecs.
        assert!(available);
        let checkpoint = sink?
            .write(0, 0, input(schema.clone(), vec![data.clone()]))
            .await?;
        if compression == plain.compression {
            plain_len = checkpoint.total_len;
        } else {
            assert!(checkpoint.total_len < plain_len / 2);
        }
        let mut coordinator = coordinator(
            store.clone(),
            root,
            schema.clone(),
            &partitioning,
            [0],
            None,
        )?;
        assert!(coordinator.submit(checkpoint).await?);
        let reader =
            ShuffleStageReader::load(store.clone(), coordinator.publish().await?, 1)
                .await?;
        let ctx = Arc::new(TaskContext::default());
        let read = ShufflePartitionExec::try_new(reader, 0, &ctx)?;
        assert_eq!(
            collect(Arc::new(read), ctx).await?,
            std::slice::from_ref(&data)
        );
    }
    Ok(())
}

#[tokio::test]
async fn manifest_winners_conflicts_and_tamper() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let root = Path::from("manifest");
    let data = batch(vec![10, 20])?;
    let schema = data.schema();
    let partitioning = Partitioning::UnknownPartitioning(1);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions::default(),
    )?;
    let make_coordinator = || {
        coordinator(
            store.clone(),
            root.clone(),
            schema.clone(),
            &partitioning,
            [0],
            None,
        )
    };
    let mut first = make_coordinator()?;
    assert!(first.publish().await.is_err());
    let candidate = sink
        .write(0, 0, input(schema.clone(), vec![data.clone()]))
        .await?;
    let mut wrong_sha = candidate.clone();
    wrong_sha.sha256 = "00".repeat(32);
    assert!(
        first
            .submit(wrong_sha)
            .await
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    assert!(first.submit(candidate.clone()).await?);
    assert!(first.submit(candidate.clone()).await?);
    let orphan = sink.write(0, 1, input(schema.clone(), vec![data])).await?;
    assert!(!first.submit(orphan.clone()).await?);
    let manifest_ref = first.publish().await?;
    assert_eq!(manifest_ref, first.publish().await?);
    let mut conflict = make_coordinator()?;
    assert!(conflict.submit(orphan).await?);
    assert!(
        conflict
            .publish()
            .await
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    let reader = ShuffleStageReader::load(store.clone(), manifest_ref.clone(), 1).await?;
    assert_eq!(reader.manifest().winners, std::slice::from_ref(&candidate));

    let ctx = Arc::new(TaskContext::default());
    let path = Path::from(format!("{root}/{}", candidate.object_path));
    let mut corrupted = store.get(&path).await?.bytes().await?.to_vec();
    corrupted[24] ^= 1;
    store.put(&path, corrupted.into()).await?;
    let read = ShufflePartitionExec::try_new(reader.clone(), 0, &ctx)?;
    let error = collect(Arc::new(read), ctx.clone()).await.unwrap_err();
    assert!(error.to_string().contains("range length or checksum"));

    let path = Path::from(manifest_ref.path.as_str());
    let mut json = serde_json::to_value(reader.manifest()).unwrap();
    json["winners"][0]["partitions"][0]["unknown"] = 0.into();
    let bytes = serde_json::to_vec(&json).unwrap();
    store.put(&path, bytes.clone().into()).await?;
    assert!(
        ShuffleStageReader::load(store.clone(), manifest_ref.clone(), 1)
            .await
            .unwrap_err()
            .to_string()
            .contains("manifest checksum")
    );
    let rehashed = ShuffleManifestRef {
        sha256: hex::encode(Sha256::digest(bytes)),
        ..manifest_ref
    };
    assert!(
        ShuffleStageReader::load(store, rehashed, 1)
            .await
            .unwrap_err()
            .to_string()
            .contains("unknown field")
    );
    Ok(())
}

#[tokio::test]
async fn bad_row_count_fails_before_top_k_and_large_attempt_fails_before_put()
-> Result<()> {
    let store = Arc::new(CountingStore::default());
    let data = batch(vec![7, 8, 9])?;
    let schema = data.schema();
    let root = Path::from("row-count");
    let partitioning = Partitioning::UnknownPartitioning(1);
    let tiny = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions {
            max_put_bytes: 64,
            buffer_bytes: 0,
            ..Default::default()
        },
    )?;
    let err = tiny
        .write(0, 0, input(schema.clone(), vec![data.clone()]))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("single PUT limit"));
    assert_eq!(store.puts.load(Ordering::Relaxed), 0);

    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions::default(),
    )?;
    let mut checkpoint = sink.write(0, 0, input(schema.clone(), vec![data])).await?;
    checkpoint.partitions[0].rows += 1;
    let mut coordinator =
        coordinator(store.clone(), root, schema, &partitioning, [0], None)?;
    assert!(coordinator.submit(checkpoint).await?);
    let reader = ShuffleStageReader::load(store, coordinator.publish().await?, 1).await?;
    let ctx = Arc::new(TaskContext::default());
    let read = ShufflePartitionExec::try_new(reader, 0, &ctx)?;
    let limit = datafusion::physical_plan::limit::GlobalLimitExec::new(
        Arc::new(read),
        0,
        Some(1),
    );
    let err = collect(Arc::new(limit), ctx).await.unwrap_err();
    assert!(err.to_string().contains("row count"));
    Ok(())
}

#[tokio::test]
async fn spilled_ipc_preserves_dictionary_replacements_across_batches() -> Result<()> {
    use datafusion::arrow::array::{ArrayRef, StringDictionaryBuilder};
    use datafusion::arrow::datatypes::Int32Type;

    let make_dictionary = |value: &str| {
        let mut dictionary = StringDictionaryBuilder::<Int32Type>::new();
        dictionary.append(value)?;
        dictionary.append_null();
        RecordBatch::try_from_iter([("id", Arc::new(dictionary.finish()) as ArrayRef)])
    };
    let expected = vec![make_dictionary("first")?, make_dictionary("replacement")?];
    let schema = expected[0].schema();
    let store = Arc::new(InMemory::new());
    let root = Path::from("dictionary-spill");
    let partitioning = Partitioning::UnknownPartitioning(1);
    let sink = ConsolidatedShuffleSink::try_new(
        store.clone(),
        root.clone(),
        schema.clone(),
        partitioning.clone(),
        ShuffleWriteOptions {
            buffer_bytes: 0,
            ..Default::default()
        },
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
            .submit(sink.write(0, 0, input(schema, expected.clone())).await?)
            .await?
    );
    let reader = ShuffleStageReader::load(store, coordinator.publish().await?, 1).await?;
    let ctx = Arc::new(TaskContext::default());
    let read = ShufflePartitionExec::try_new(reader, 0, &ctx)?;
    assert_eq!(collect(Arc::new(read), ctx).await?, expected);
    Ok(())
}
