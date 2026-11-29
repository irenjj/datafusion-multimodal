// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::File;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::{JoinType, Result};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::joins::{
    HashJoinExec, HashJoinExecBuilder, PartitionMode,
};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, collect};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_dist::{DagOptions, DistCodecs, LocalDagRunner, plan_dag};
use object_store::{ObjectStore, local::LocalFileSystem, memory::InMemory, path::Path};
use tempfile::tempdir;

pub(super) fn config(partitions: usize) -> SessionConfig {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    config.options_mut().optimizer.prefer_hash_join = true;
    config
}

fn write_files(path: &FsPath, files: i64, build: bool) -> Result<()> {
    std::fs::create_dir_all(path)?;
    for file in 0..files {
        let ids = (0..23).map(|row| file * 23 + row);
        let keys = ids.clone().map(|id| {
            if id % 19 == 0 {
                None
            } else if id % 3 == 0 {
                Some(1)
            } else {
                Some(id % if build { 5 } else { 13 })
            }
        });
        let scores = ids.clone().map(|id| id * 11 - 7);
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from_iter_values(ids)) as _),
            ("clip_id", Arc::new(Int64Array::from_iter(keys)) as _),
            ("score", Arc::new(Int64Array::from_iter_values(scores)) as _),
        ])?;
        let mut writer = ArrowWriter::try_new(
            File::create(path.join(format!("{file}.parquet")))?,
            batch.schema(),
            None,
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }
    Ok(())
}

pub(super) async fn fixture(ctx: &SessionContext, dir: &FsPath) -> Result<()> {
    for (name, files, build) in [("clips", 6, false), ("seen", 2, true)] {
        let path = dir.join(name);
        write_files(&path, files, build)?;
        ctx.register_parquet(name, path.to_str().unwrap(), ParquetReadOptions::default())
            .await?;
    }
    Ok(())
}

pub(super) fn rows(batches: &[RecordBatch]) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|col| array_value_to_string(col.as_ref(), row))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
        }
    }
    Ok(rows)
}

fn join_mode(plan: &dyn ExecutionPlan) -> Option<PartitionMode> {
    plan.downcast_ref::<HashJoinExec>()
        .map(|join| *join.partition_mode())
        .or_else(|| {
            plan.children()
                .into_iter()
                .find_map(|child| join_mode(child.as_ref()))
        })
}

async fn compare_sql(
    ctx: &SessionContext,
    sql: &str,
    ordered: bool,
    mode: Option<PartitionMode>,
) -> Result<()> {
    let frame = ctx.sql(sql).await?;
    let ours = frame.clone().create_physical_plan().await?;
    if let Some(mode) = mode {
        assert_eq!(join_mode(ours.as_ref()), Some(mode));
    }
    let schema = ours.schema();
    let dag = plan_dag(&ours, &DistCodecs::default(), DagOptions::default())?;
    assert!(dag.stages().len() >= 2);
    let scratch = tempdir()?;
    let store: Arc<dyn ObjectStore> = if ordered {
        Arc::new(LocalFileSystem::new_with_prefix(scratch.path())?)
    } else {
        Arc::new(InMemory::new())
    };
    let runner = LocalDagRunner::new(&ctx.task_ctx(), store.clone(), Path::from("run"));
    let run = tokio::time::timeout(Duration::from_secs(30), runner.run(&dag))
        .await
        .expect("DAG execution timed out")?;
    if ordered {
        let mut ordered_shuffle = false;
        for reference in &run.manifests {
            let reader = datafusion_dist::ShuffleStageReader::load(
                store.clone(),
                reference.clone(),
                2,
            )
            .await?;
            ordered_shuffle |= !reader.manifest().ordering.is_empty()
                && reader.manifest().winners.len() > 1;
        }
        assert!(
            ordered_shuffle,
            "Top-K must merge several ordered shuffle streams"
        );
    }
    if mode == Some(PartitionMode::Partitioned) {
        let join = dag
            .stages()
            .iter()
            .find(|stage| stage.dependencies().len() == 2)
            .expect("co-partitioned join stage");
        let partitions = ctx.state().config().target_partitions();
        assert_eq!(join.task_count(), partitions);
        let mut has_empty_bucket = false;
        for id in join.dependencies() {
            let reader = datafusion_dist::ShuffleStageReader::load(
                store.clone(),
                run.manifests[id.0].clone(),
                1,
            )
            .await?;
            let manifest = reader.manifest();
            assert_eq!(manifest.partitions, partitions);
            assert_eq!(
                manifest.partitioning,
                datafusion_dist::ShufflePartitioning::Hash
            );
            has_empty_bucket |= (0..partitions).any(|bucket| {
                manifest
                    .winners
                    .iter()
                    .all(|map| map.partitions[bucket].len == 0)
            });
        }
        assert!(has_empty_bucket);
    }
    assert!(run.batches.iter().all(|batch| batch.schema() == schema));
    let mut actual = rows(&run.batches)?;
    let reference = tokio::time::timeout(Duration::from_secs(30), frame.collect())
        .await
        .expect("native execution timed out")?;
    let mut expected = rows(&reference)?;
    if !ordered {
        actual.sort_unstable();
        expected.sort_unstable();
    }
    assert!(!expected.is_empty());
    assert_eq!(actual, expected, "{sql}");
    println!(
        "{mode:?}, stages={}, rows={}: {sql}",
        dag.stages().len(),
        actual.len()
    );
    Ok(())
}

#[tokio::test]
async fn parquet_group_by_and_distinct() -> Result<()> {
    let dir = tempdir()?;
    let ctx = SessionContext::new_with_config(config(6));
    fixture(&ctx, dir.path()).await?;
    compare_sql(&ctx, "SELECT clip_id, COUNT(*), SUM(score), AVG(score), MIN(score), MAX(score), COUNT(DISTINCT id % 9) FROM clips GROUP BY clip_id", false, None).await
}

#[tokio::test]
async fn parquet_global_top_k() -> Result<()> {
    let dir = tempdir()?;
    let ctx = SessionContext::new_with_config(config(4));
    fixture(&ctx, dir.path()).await?;
    compare_sql(
        &ctx,
        "SELECT id, score FROM clips ORDER BY score DESC LIMIT 19",
        true,
        None,
    )
    .await
}

async fn compare_joins(mode: PartitionMode, partitions: usize) -> Result<()> {
    let dir = tempdir()?;
    let mut conf = config(partitions);
    if mode == PartitionMode::CollectLeft {
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold = usize::MAX;
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold_rows = usize::MAX;
    } else {
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold = 0;
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold_rows = 0;
    }
    let ctx = SessionContext::new_with_config(conf);
    fixture(&ctx, dir.path()).await?;
    for sql in [
        "SELECT l.id, r.id AS matched FROM clips l INNER JOIN seen r ON l.clip_id = r.clip_id",
        "SELECT l.id, r.id AS matched FROM clips l LEFT JOIN seen r ON l.clip_id = r.clip_id",
        "SELECT l.id FROM clips l LEFT ANTI JOIN seen r ON l.clip_id = r.clip_id",
    ] {
        compare_sql(&ctx, sql, false, Some(mode)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn parquet_collect_left_joins() -> Result<()> {
    compare_joins(PartitionMode::CollectLeft, 4).await
}

#[tokio::test]
async fn parquet_partitioned_joins() -> Result<()> {
    compare_joins(PartitionMode::Partitioned, 8).await
}

#[tokio::test]
async fn unsupported_cross_join_fails_closed() -> Result<()> {
    let dir = tempdir()?;
    let ctx = SessionContext::new_with_config(config(4));
    fixture(&ctx, dir.path()).await?;
    let plan = ctx
        .sql("SELECT l.id, r.id FROM clips l CROSS JOIN seen r")
        .await?
        .create_physical_plan()
        .await?;
    let error =
        plan_dag(&plan, &DistCodecs::default(), DagOptions::default()).unwrap_err();
    assert!(matches!(
        error,
        datafusion::common::DataFusionError::NotImplemented(_)
    ));
    assert!(error.to_string().contains("CrossJoinExec"));
    Ok(())
}

#[tokio::test]
async fn build_preserving_collect_left_finalizes_matches_across_all_probes() -> Result<()>
{
    let dir = tempdir()?;
    let ctx = SessionContext::new_with_config(config(4));
    fixture(&ctx, dir.path()).await?;
    // Each native execution gets fresh Parquet source state.
    for join_type in [JoinType::Left, JoinType::LeftAnti] {
        let left = ctx
            .sql("SELECT clip_id, id FROM clips")
            .await?
            .create_physical_plan()
            .await?;
        let right = ctx
            .sql("SELECT clip_id, id FROM seen")
            .await?
            .create_physical_plan()
            .await?;
        assert!(right.output_partitioning().partition_count() > 1);
        let join = HashJoinExecBuilder::new(
            Arc::new(CoalescePartitionsExec::new(left)),
            right,
            vec![(
                Arc::new(Column::new("clip_id", 0)),
                Arc::new(Column::new("clip_id", 0)),
            )],
            join_type,
        )
        .with_partition_mode(PartitionMode::CollectLeft)
        .build_exec()?;
        let dag = plan_dag(&join, &DistCodecs::default(), DagOptions::default())?;
        assert_eq!(dag.stages().len(), 3);
        assert_eq!(dag.stages().last().unwrap().task_count(), 1);
        let store = Arc::new(InMemory::new());
        let run =
            LocalDagRunner::new(&ctx.task_ctx(), store, Path::from("build-preserving"))
                .run(&dag)
                .await?;
        let mut actual = rows(&run.batches)?;
        let mut expected = rows(&collect(join, ctx.task_ctx()).await?)?;
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected, "{join_type:?}");
        let expected_rows = if join_type == JoinType::Left {
            1280
        } else {
            60
        };
        assert_eq!(actual.len(), expected_rows);
        println!("Build-preserving {join_type:?}, stages=3, rows={expected_rows}");
    }
    Ok(())
}

#[tokio::test]
async fn transported_join_binds_each_dependency_to_the_same_probe_bucket() -> Result<()> {
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion_dist::{
        DagExecutor, DagPlan, DagTask, SinkOptions, StageOutputReader,
    };

    let dir = tempdir()?;
    for mode in [PartitionMode::CollectLeft, PartitionMode::Partitioned] {
        let mut conf = config(8);
        let threshold = if mode == PartitionMode::Partitioned {
            0
        } else {
            usize::MAX
        };
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold = threshold;
        conf.options_mut()
            .optimizer
            .hash_join_single_partition_threshold_rows = threshold;
        let ctx = SessionContext::new_with_config(conf);
        fixture(&ctx, dir.path()).await?;
        let sql = "SELECT l.id AS probe, r.id AS matched, l.score + r.score AS score
                   FROM clips l INNER JOIN seen r ON l.clip_id = r.clip_id";
        let frame = ctx.sql(sql).await?;
        let plan = frame.clone().create_physical_plan().await?;
        assert_eq!(join_mode(plan.as_ref()), Some(mode));
        let topology = plan_dag(&plan, &DistCodecs::default(), DagOptions::default())?;
        let wire = DagPlan::try_new(&topology, SinkOptions::default())?;
        let bytes = serde_json::to_vec(&wire).unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(wire.root_stage(), topology.stages().len() - 1);
        let stages = json["stages"].as_array().unwrap();
        if mode == PartitionMode::Partitioned {
            let (stage, inputs) = stages
                .iter()
                .find_map(|stage| {
                    let inputs = stage["inputs"].as_array().unwrap();
                    (inputs.len() == 2).then_some((stage, inputs))
                })
                .expect("two-input reduce stage");
            assert_eq!(stage["task_count"], 8);
            assert_ne!(inputs[0]["source_stage"], inputs[1]["source_stage"]);
            assert!(
                inputs
                    .iter()
                    .all(|input| input["partition_mapping"] == "same_bucket")
            );
        } else {
            assert!(
                stages
                    .iter()
                    .flat_map(|stage| stage["inputs"].as_array().unwrap())
                    .any(|input| input["mode"] == "broadcast")
            );
        }
        let root = Path::from("transported");
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let make_worker = || {
            DagExecutor::try_new(
                serde_json::from_slice(&bytes).unwrap(),
                &ctx.task_ctx(),
                store.clone(),
                root.clone(),
                &DistCodecs::default(),
            )
        };
        let coordinator = make_worker()?;
        coordinator.start().await?;
        for stage in topology.stages() {
            for task_id in 0..stage.task_count() {
                let task = DagTask {
                    stage_id: stage.id().0,
                    task_id,
                    attempt_id: 0,
                };
                let receipt = make_worker()?.run_task(task, &mut None).await?;
                coordinator.commit(receipt).await?;
            }
            coordinator.finalize(stage.id().0).await?;
        }
        let origin = ObjectStoreUrl::parse("memory://dag-tests")?;
        ctx.register_object_store(origin.as_ref(), store);
        let reader = StageOutputReader::open(&ctx, origin, &root).await?;
        ctx.register_table("output", reader.data_table())?;
        let mut actual = rows(&ctx.sql("SELECT * FROM output").await?.collect().await?)?;
        let mut expected = rows(&frame.collect().await?)?;
        actual.sort_unstable();
        expected.sort_unstable();
        assert!(!expected.is_empty());
        assert_eq!(actual, expected, "{mode:?}");
    }
    Ok(())
}

#[cfg(feature = "ai")]
#[path = "dag_worker_ai.rs"]
mod worker_ai;
