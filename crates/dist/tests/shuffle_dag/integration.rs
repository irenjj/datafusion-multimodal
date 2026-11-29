// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::Path as FsPath;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::common::{JoinType, Result};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::physical_plan::{
    ExecutionPlan, Partitioning,
    aggregates::{AggregateExec, AggregateMode},
    displayable,
    joins::{HashJoinExec, PartitionMode},
    repartition::RepartitionExec,
};
use datafusion::prelude::{ParquetReadOptions, SessionContext};
use datafusion_dist::{
    DagExecutor, DagOptions, DagPlan, DagTask, DistCodecs, ExecutionDag,
    ShuffleManifestRef, ShuffleStageReader, ShuffleWriteOptions, SinkOptions,
    StageOutputReader, gc_stage, plan_dag,
};
use futures::TryStreamExt;
use object_store::{ObjectStore, PutMode, local::LocalFileSystem, path::Path};
use serde_json::Value;
use tempfile::tempdir;

use super::dag::{config, rows};
use super::store::CountingStore;

const PARTITIONS: usize = 8;
const SEGMENT_BYTES: u64 = 1024;

async fn context(dir: &FsPath, broadcast_threshold: usize) -> Result<SessionContext> {
    let mut conf = config(PARTITIONS);
    conf.options_mut()
        .optimizer
        .hash_join_single_partition_threshold = broadcast_threshold;
    conf.options_mut()
        .optimizer
        .hash_join_single_partition_threshold_rows = broadcast_threshold / 8;
    let ctx = SessionContext::new_with_config(conf);
    // Disable dictionary encoding to keep the projected bytes proportional to
    // the number of rows. The two large inputs share only four possible keys.
    let properties = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    for (table, files, keys) in [("clips", 4, 4), ("ratings", 4, 3), ("seen", 1, 1)] {
        let path = dir.join(table);
        fs::create_dir(&path)?;
        for file in 0..files {
            let ids = (file * 256)..((file + 1) * 256);
            let batch = RecordBatch::try_from_iter([
                (
                    "join_key",
                    Arc::new(Int64Array::from_iter_values(
                        ids.clone().map(|id| id % keys),
                    )) as _,
                ),
                (
                    "group_key",
                    Arc::new(Int64Array::from_iter_values(ids.clone().map(|id| id % 11)))
                        as _,
                ),
                (
                    "score",
                    Arc::new(Int64Array::from_iter_values(ids.map(|id| id + 1))) as _,
                ),
            ])?;
            let mut writer = ArrowWriter::try_new(
                File::create(path.join(format!("{file}.parquet")))?,
                batch.schema(),
                Some(properties.clone()),
            )?;
            writer.write(&batch)?;
            writer.close()?;
        }
        ctx.register_parquet(
            table,
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    }
    Ok(ctx)
}

fn has_node(
    plan: &dyn ExecutionPlan,
    matches: &impl Fn(&dyn ExecutionPlan) -> bool,
) -> bool {
    matches(plan)
        || plan
            .children()
            .iter()
            .any(|child| has_node(child.as_ref(), matches))
}

fn prepare(
    ctx: &SessionContext,
    plan: &Arc<dyn ExecutionPlan>,
    store: Arc<dyn ObjectStore>,
    root: &Path,
) -> Result<(ExecutionDag, Value, DagExecutor)> {
    assert!(
        has_node(plan.as_ref(), &|node| {
            node.downcast_ref::<RepartitionExec>()
                .is_some_and(|repartition| {
                    matches!(repartition.partitioning(), Partitioning::Hash(..))
                        && has_node(repartition.input().as_ref(), &|input| {
                            input
                                .downcast_ref::<AggregateExec>()
                                .is_some_and(|agg| *agg.mode() == AggregateMode::Partial)
                        })
                })
        }),
        "GROUP BY must repartition partial aggregates\n{}",
        displayable(plan.as_ref()).indent(false)
    );
    let codecs = DistCodecs::default();
    let dag = plan_dag(
        plan,
        &codecs,
        DagOptions {
            write: ShuffleWriteOptions {
                max_segment_bytes: SEGMENT_BYTES,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let wire =
        serde_json::to_vec(&DagPlan::try_new(&dag, SinkOptions::default())?).unwrap();
    let executor = DagExecutor::try_new(
        serde_json::from_slice(&wire).unwrap(),
        &ctx.task_ctx(),
        store,
        root.clone(),
        &codecs,
    )?;
    Ok((dag, serde_json::from_slice(&wire).unwrap(), executor))
}

fn partitioned_join(wire: &Value) -> (usize, [usize; 2]) {
    let (id, inputs) = wire["stages"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .find_map(|(id, stage)| {
            let inputs = stage["inputs"].as_array().unwrap();
            (inputs.len() == 2
                && inputs
                    .iter()
                    .all(|input| input["partition_mapping"] == "same_bucket"))
            .then_some((id, inputs))
        })
        .unwrap_or_else(|| {
            let inputs: Vec<_> = wire["stages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|stage| &stage["inputs"])
                .collect();
            panic!("expected a co-partitioned join stage, got {inputs:?}")
        });
    let sources = std::array::from_fn(|index| {
        let source: usize =
            serde_json::from_value(inputs[index]["source_stage"].clone()).unwrap();
        assert_eq!(wire["stages"][source]["write_partitioning"]["kind"], "hash");
        source
    });
    assert_ne!(sources[0], sources[1]);
    (id, sources)
}

async fn commit_task(
    executor: &DagExecutor,
    stage_id: usize,
    task_id: usize,
) -> Result<()> {
    let task = DagTask {
        stage_id,
        task_id,
        attempt_id: 0,
    };
    executor
        .commit(executor.run_task(task, &mut None).await?)
        .await
}

async fn read_output(
    ctx: &SessionContext,
    store: Arc<dyn ObjectStore>,
    root: &Path,
) -> Result<Vec<Vec<String>>> {
    let origin = ObjectStoreUrl::parse("memory://segmented-dag-test")?;
    ctx.register_object_store(origin.as_ref(), store);
    let reader = StageOutputReader::open(ctx, origin, root).await?;
    ctx.register_table("result", reader.data_table())?;
    rows(&ctx.sql("SELECT * FROM result").await?.collect().await?)
}

async fn listing(store: &dyn ObjectStore, prefix: &Path) -> Result<BTreeMap<Path, u64>> {
    Ok(store
        .list(Some(prefix))
        .map_ok(|meta| (meta.location, meta.size))
        .try_collect()
        .await?)
}

async fn segmented_reader(
    store: Arc<dyn ObjectStore>,
    reference: &ShuffleManifestRef,
) -> Result<ShuffleStageReader> {
    let reader = ShuffleStageReader::load(store.clone(), reference.clone(), 2).await?;
    let manifest = reader.manifest();
    assert_eq!(
        manifest.schema_version, 2,
        "{} must have segmented winners",
        reference.path
    );
    let stage_root = Path::parse(&reference.path).unwrap().parent().unwrap();
    let mut segments = 0;
    for winner in &manifest.winners {
        let attempt = stage_root.clone().join("attempts").join(format!(
            "split-{:016x}-attempt-{:04x}",
            winner.split_id, winner.attempt_id,
        ));
        let objects = listing(store.as_ref(), &attempt).await?;
        assert!(objects.values().all(|&len| len <= SEGMENT_BYTES));
        if winner.segments.is_empty() {
            assert_eq!(
                objects,
                BTreeMap::from([(attempt.join("shuffle.arrow"), winner.total_len)])
            );
        } else {
            assert!(winner.segments.len() >= 2);
            let expected = winner
                .segments
                .iter()
                .enumerate()
                .map(|(index, segment)| {
                    (
                        attempt.clone().join(format!("shuffle-{index:04x}.arrow")),
                        segment.len,
                    )
                })
                .collect::<BTreeMap<_, _>>();
            assert_eq!(objects, expected);
            segments += objects.len();
        }
    }
    assert!(manifest.winners.iter().any(|winner| {
        winner
            .partitions
            .iter()
            .any(|bucket| bucket.slices.len() > 1)
    }));
    println!(
        "{}: {segments} winning segment objects, each at most {SEGMENT_BYTES} bytes",
        reference.path
    );
    Ok(reader)
}

async fn collect_orphans(
    store: Arc<dyn ObjectStore>,
    reference: &ShuffleManifestRef,
) -> Result<()> {
    let manifest = Path::parse(&reference.path).unwrap();
    let root = manifest.parent().unwrap();
    let attempts = root.clone().join("attempts");
    let loser = attempts.clone().join("split-0000000000000000-attempt-0001");
    let mut orphans = listing(store.as_ref(), &loser).await?;
    assert!(orphans.contains_key(&loser.clone().join("shuffle-0000.arrow")));
    assert!(orphans.contains_key(&loser.join("shuffle-0001.arrow")));
    let partial = attempts
        .join("split-0000000000000000-attempt-0002")
        .join("shuffle-0000.arrow");
    store
        .put_opts(
            &partial,
            b"partial".as_slice().into(),
            PutMode::Create.into(),
        )
        .await?;
    orphans.insert(partial, 7);

    let mut retained = listing(store.as_ref(), &root).await?;
    let dry = gc_stage(store.clone(), &root, true).await?;
    assert_eq!(dry.stage_count, 1);
    assert_eq!(dry.candidate_objects, orphans.len());
    assert_eq!(dry.candidate_bytes, orphans.values().sum::<u64>());
    assert_eq!(dry.deleted_objects, 0);
    assert_eq!(listing(store.as_ref(), &root).await?, retained);

    let swept = gc_stage(store.clone(), &root, false).await?;
    assert_eq!(swept.deleted_objects, orphans.len());
    assert_eq!(swept.deleted_bytes, dry.candidate_bytes);
    retained.retain(|path, _| !orphans.contains_key(path));
    assert!(retained.contains_key(&manifest));
    assert_eq!(listing(store.as_ref(), &root).await?, retained);
    ShuffleStageReader::load(store.clone(), reference.clone(), 2).await?;
    let repeat = gc_stage(store, &root, false).await?;
    assert_eq!((repeat.candidate_objects, repeat.deleted_objects), (0, 0));
    println!(
        "GC dry-run found {} orphans, sweep deleted {}, repeat deleted 0",
        orphans.len(),
        swept.deleted_objects
    );
    Ok(())
}

#[tokio::test]
async fn segmented_partitioned_group_by_survives_shuffle_gc() -> Result<()> {
    let dir = tempdir()?;
    let ctx = context(dir.path(), 0).await?;
    let frame = ctx
        .sql(
            "SELECT c.group_key, COUNT(*) AS n, SUM(c.score) AS total
         FROM clips c LEFT SEMI JOIN ratings r ON c.join_key = r.join_key
         GROUP BY c.group_key",
        )
        .await?;
    let plan = frame.clone().create_physical_plan().await?;
    let store: Arc<dyn ObjectStore> =
        Arc::new(LocalFileSystem::new_with_prefix(dir.path())?);
    let root = Path::from("partitioned-group-by");
    let (dag, wire, executor) = prepare(&ctx, &plan, store.clone(), &root)?;
    let (_, [map, _]) = partitioned_join(&wire);
    assert!(dag.stages().len() >= 3);
    executor.start().await?;
    for stage in dag.stages() {
        let stage_id = stage.id().0;
        if stage_id == map {
            let task = DagTask {
                stage_id,
                task_id: 0,
                attempt_id: 1,
            };
            executor.run_task(task, &mut None).await?;
        }
        for task_id in 0..stage.task_count() {
            commit_task(&executor, stage_id, task_id).await?;
        }
        let result = executor.finalize(stage_id).await?;
        if stage_id == map {
            let reference = result.shuffle.unwrap();
            segmented_reader(store.clone(), &reference).await?;
            // Run GC before the consumers start so native SQL equality checks
            // a fresh DAG read of the preserved winning segments.
            collect_orphans(store.clone(), &reference).await?;
        }
    }
    let mut actual = read_output(&ctx, store, &root).await?;
    let mut expected = rows(&frame.collect().await?)?;
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual.len(), 11);
    assert_eq!(actual, expected);
    println!(
        "Partitioned join and hash GROUP BY matched native SQL after GC across {} stages and {} result rows",
        dag.stages().len(),
        actual.len()
    );
    Ok(())
}

#[tokio::test]
async fn segmented_broadcast_and_partitioned_join_feed_top_k_without_empty_reads()
-> Result<()> {
    let dir = tempdir()?;
    let ctx = context(dir.path(), 4096).await?;
    let frame = ctx
        .sql(
            "SELECT c.group_key, COUNT(*) AS n, SUM(c.score) AS total
         FROM (SELECT c.join_key, c.group_key, c.score FROM clips c
               LEFT ANTI JOIN seen s ON c.join_key = s.join_key) c
         LEFT SEMI JOIN ratings r ON c.join_key = r.join_key
         GROUP BY c.group_key ORDER BY total DESC, c.group_key LIMIT 5",
        )
        .await?;
    let plan = frame.clone().create_physical_plan().await?;
    assert!(
        has_node(plan.as_ref(), &|node| node
            .downcast_ref::<HashJoinExec>()
            .is_some_and(|join| {
                *join.partition_mode() == PartitionMode::CollectLeft
                    && matches!(
                        join.join_type(),
                        JoinType::LeftAnti | JoinType::RightAnti
                    )
            })),
        "anti join must broadcast\n{}",
        displayable(plan.as_ref()).indent(false)
    );
    let counter = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counter.clone();
    let root = Path::from("broadcast-anti-top-k");
    let (dag, wire, executor) = prepare(&ctx, &plan, store.clone(), &root)?;
    let (probe, maps) = partitioned_join(&wire);
    assert_eq!(dag.stages()[probe].task_count(), PARTITIONS);
    let broadcast: usize = serde_json::from_value(
        wire["stages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|stage| stage["inputs"].as_array().unwrap())
            .find(|input| input["mode"] == "broadcast")
            .expect("expected broadcast build")["source_stage"]
            .clone(),
    )
    .unwrap();
    assert!(dag.stages().len() >= 3);
    let mut map_readers = Vec::new();
    let mut empty_buckets = 0;
    let mut nonempty_reads = 0;
    let mut ordered_shuffle = false;
    executor.start().await?;
    for stage in dag.stages() {
        let stage_id = stage.id().0;
        for bucket in 0..stage.task_count() {
            let before = counter.ranges.load(Ordering::Relaxed);
            commit_task(&executor, stage_id, bucket).await?;
            if stage_id == probe {
                assert_eq!(map_readers.len(), 2);
                let ranges = counter.ranges.load(Ordering::Relaxed) - before;
                if map_readers.iter().all(|reader: &ShuffleStageReader| {
                    reader
                        .manifest()
                        .winners
                        .iter()
                        .all(|winner| winner.partitions[bucket].len == 0)
                }) {
                    assert_eq!(ranges, 0, "read both-empty bucket {bucket}");
                    empty_buckets += 1;
                } else {
                    nonempty_reads += ranges;
                }
            }
        }
        if let Some(reference) = executor.finalize(stage_id).await?.shuffle {
            if maps.contains(&stage_id) {
                map_readers.push(segmented_reader(store.clone(), &reference).await?);
            } else if stage_id == broadcast {
                segmented_reader(store.clone(), &reference).await?;
            } else {
                let reader =
                    ShuffleStageReader::load(store.clone(), reference, 2).await?;
                ordered_shuffle |= !reader.manifest().ordering.is_empty()
                    && reader.manifest().winners.len() > 1;
            }
        }
    }
    assert!(empty_buckets > 0 && nonempty_reads > 0);
    assert!(ordered_shuffle, "Top-K must merge ordered shuffle streams");
    let actual = read_output(&ctx, store, &root).await?;
    assert_eq!(actual.len(), 5);
    assert_eq!(actual, rows(&frame.collect().await?)?);
    println!(
        "Broadcast anti join and partitioned join matched native Top-K across {} stages, with zero range requests for {empty_buckets} empty buckets and {nonempty_reads} requests on nonempty buckets",
        dag.stages().len()
    );
    Ok(())
}
