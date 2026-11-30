// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::{self, File};
use std::path::Path as FsPath;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use datafusion::arrow::{
    array::{Array, Int64Array, RecordBatch},
    compute::cast,
    datatypes::{DataType, Field, Schema},
};
use datafusion::common::Result;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::prelude::{ParquetReadOptions, SessionContext};
use datafusion_dist::{
    DagExecutor, DagOptions, DagPlan, DagTask, DistCodecs, ExecutionDag,
    ShufflePartitioning, ShuffleStageReader, SinkOptions, StageOutputReader, plan_dag,
};
use object_store::{ObjectStore, path::Path};
use tempfile::tempdir;

use super::dag::config;
use super::store::CountingStore;

const WORKERS: usize = 4;
type Input = (i64, Option<i64>, Option<i64>);
type Rows = Vec<Vec<Option<i64>>>;
type RunOutput = (Rows, Vec<Vec<usize>>, Vec<ShufflePartitioning>);

fn context() -> SessionContext {
    let mut config = config(WORKERS);
    config.options_mut().optimizer.repartition_file_scans = false;
    SessionContext::new_with_config(config)
}

async fn table(
    ctx: &SessionContext,
    dir: &FsPath,
    name: &str,
    fragments: &[&[Input]],
) -> Result<()> {
    let path = dir.join(name);
    fs::create_dir(&path)?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Int64, true),
        Field::new("ts", DataType::Int64, true),
    ]));
    for (index, fragment) in fragments.iter().enumerate() {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    fragment.iter().map(|row| row.0),
                )),
                Arc::new(Int64Array::from_iter(fragment.iter().map(|row| row.1))),
                Arc::new(Int64Array::from_iter(fragment.iter().map(|row| row.2))),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(
            File::create(path.join(format!("{index}.parquet")))?,
            Arc::clone(&schema),
            None,
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }
    ctx.register_parquet(name, path.to_str().unwrap(), ParquetReadOptions::default())
        .await
}

async fn windows(ctx: &SessionContext, dir: &FsPath) -> Result<()> {
    table(
        ctx,
        dir,
        "w",
        &[
            &[(1, Some(1), Some(10)), (4, Some(2), Some(2))],
            &[(2, Some(1), Some(10)), (5, None, None)],
            &[(3, Some(1), None), (6, None, Some(3))],
        ],
    )
    .await
}

fn rows<const WIDTH: usize>(values: &[[Option<i64>; WIDTH]]) -> Rows {
    let mut result: Rows = values.iter().map(|row| row.to_vec()).collect();
    result.sort_unstable();
    result
}

async fn prepare(
    ctx: &SessionContext,
    sql: &str,
    store: &Arc<CountingStore>,
    root: &Path,
) -> Result<(ExecutionDag, DagExecutor)> {
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let codecs = DistCodecs::default();
    let dag = plan_dag(&plan, &codecs, DagOptions::default())?;
    let wire = DagPlan::try_new(&dag, SinkOptions::default())?;
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let worker_store: Arc<dyn ObjectStore> = Arc::clone(store) as _;
    let executor = DagExecutor::try_new(
        serde_json::from_slice(&wire_bytes).unwrap(),
        &ctx.task_ctx(),
        worker_store,
        root.clone(),
        &codecs,
    )?;
    executor.start().await?;
    Ok((dag, executor))
}

async fn run(ctx: &SessionContext, sql: &str, inject_retry: bool) -> Result<RunOutput> {
    let store = Arc::new(CountingStore::default());
    let root = Path::from("run");
    let (dag, executor) = prepare(ctx, sql, &store, &root).await?;
    let mut winning_rows = Vec::new();
    let mut shuffles = Vec::new();
    let mut retried = false;
    for stage in dag.stages() {
        let mut outputs = Vec::new();
        for task_id in 0..stage.task_count() {
            let mut task = DagTask {
                stage_id: stage.id().0,
                task_id,
                attempt_id: 0,
            };
            let receipt = executor.run_task(task, &mut None).await?;
            let original = serde_json::to_value(&receipt).unwrap();
            let rows = original["metrics"]["output_rows"].as_u64().unwrap() as usize;
            if inject_retry && !retried && stage.dependencies().len() == 2 && rows > 0 {
                // Lose the receipt after the attempt writes, then elect retry 1.
                task.attempt_id = 1;
                let retry = executor.run_task(task, &mut None).await?;
                let encoded = serde_json::to_value(&retry).unwrap();
                assert_eq!(encoded["artifact"]["attempt_id"], 1);
                assert_eq!(encoded["metrics"]["output_rows"], rows);
                executor.commit(retry).await?;
                executor
                    .commit(serde_json::from_value(encoded).unwrap())
                    .await?;
                retried = true;
            } else {
                executor.commit(receipt).await?;
            }
            outputs.push(rows);
        }
        winning_rows.push(outputs);
        if let Some(reference) = executor.finalize(stage.id().0).await?.shuffle {
            let reader =
                ShuffleStageReader::load(Arc::clone(&store) as _, reference, 1).await?;
            shuffles.push(reader.manifest().partitioning);
        }
    }
    assert_eq!(retried, inject_retry);

    let reader_ctx = SessionContext::new();
    let origin = ObjectStoreUrl::parse("memory://dag-relations")?;
    reader_ctx.register_object_store(origin.as_ref(), store);
    let reader = StageOutputReader::open(&reader_ctx, origin, &root).await?;
    reader_ctx.register_table("result", reader.data_table())?;
    let mut output = Vec::new();
    for batch in reader_ctx
        .sql("SELECT * FROM result")
        .await?
        .collect()
        .await?
    {
        let columns = batch
            .columns()
            .iter()
            .map(|array| cast(array, &DataType::Int64))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let arrays = columns
            .iter()
            .map(|column| column.as_any().downcast_ref::<Int64Array>().unwrap())
            .collect::<Vec<_>>();
        output.extend((0..batch.num_rows()).map(|row| {
            arrays
                .iter()
                .map(|array| array.is_valid(row).then(|| array.value(row)))
                .collect::<Vec<_>>()
        }));
    }
    output.sort_unstable();
    Ok((output, winning_rows, shuffles))
}

async fn bounded_run(ctx: &SessionContext, sql: &str, retry: bool) -> Result<RunOutput> {
    tokio::time::timeout(Duration::from_secs(30), run(ctx, sql, retry))
        .await
        .unwrap_or_else(|_| panic!("DAG timed out for {sql}"))
}

#[tokio::test]
async fn windows_partitioned_peers_and_nulls() -> Result<()> {
    let mut config = config(WORKERS);
    config.options_mut().optimizer.repartition_file_scans = false;
    // The native physical plan inserts a gather under its sort in this mode.
    // Lowering should distribute independently by the SQL partition keys.
    config.options_mut().optimizer.repartition_windows = false;
    let ctx = SessionContext::new_with_config(config);
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    let sql = "SELECT id,
        row_number() OVER (PARTITION BY grp ORDER BY ts NULLS LAST, id) AS rn,
        rank() OVER (PARTITION BY grp ORDER BY ts NULLS LAST) AS r,
        sum(ts) OVER (PARTITION BY grp ORDER BY ts NULLS LAST
                      RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS frame
        FROM w";
    let (actual, tasks, shuffle) = bounded_run(&ctx, sql, false).await?;
    assert_eq!(
        actual,
        rows(&[
            [Some(1), Some(1), Some(1), Some(20)],
            [Some(2), Some(2), Some(1), Some(20)],
            [Some(3), Some(3), Some(3), Some(20)],
            [Some(4), Some(1), Some(1), Some(2)],
            [Some(5), Some(2), Some(2), Some(3)],
            [Some(6), Some(1), Some(1), Some(3)],
        ])
    );
    assert_eq!(shuffle, [ShufflePartitioning::Hash]);
    assert_eq!(tasks[0].len(), 3);
    assert_eq!(tasks.last().unwrap().len(), WORKERS);
    Ok(())
}

#[tokio::test]
async fn windows_global_rank_and_complete_frame() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    let sql = "SELECT id,
        row_number() OVER (ORDER BY ts DESC NULLS FIRST, id DESC) AS rn,
        sum(ts) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS total
        FROM w";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(false)
        .to_string();
    assert!(
        display
            .lines()
            .any(|line| line.trim_start().starts_with("WindowAggExec:")),
        "{display}"
    );
    let (actual, tasks, _) = bounded_run(&ctx, sql, false).await?;
    assert_eq!(
        actual,
        rows(&[
            [Some(1), Some(4), Some(25)],
            [Some(2), Some(3), Some(25)],
            [Some(3), Some(2), Some(25)],
            [Some(4), Some(6), Some(25)],
            [Some(5), Some(1), Some(25)],
            [Some(6), Some(5), Some(25)],
        ])
    );
    assert_eq!(tasks.last().unwrap(), &[6]);
    assert!(tasks.iter().any(|task| task.len() == 3));
    Ok(())
}

#[tokio::test]
async fn union_distinct_deduplicates_all_fragments_and_union_all_retains_multiplicity()
-> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    table(&ctx, dir.path(), "empty_input", &[&[]]).await?;
    let sql = |union: &str| {
        format!(
            "SELECT grp FROM w WHERE id <= 5 {union}
         SELECT grp FROM w WHERE id IN (1, 6) {union}
         SELECT grp FROM empty_input"
        )
    };
    let (all, all_tasks, _) = bounded_run(&ctx, &sql("UNION ALL"), false).await?;
    assert_eq!(
        all,
        rows(&[
            [None],
            [None],
            [Some(1)],
            [Some(1)],
            [Some(1)],
            [Some(1)],
            [Some(2)]
        ])
    );
    assert!(all_tasks.last().unwrap().len() > 1);
    let (distinct, _, _) = bounded_run(&ctx, &sql("UNION DISTINCT"), false).await?;
    assert_eq!(distinct, rows(&[[None], [Some(1)], [Some(2)]]));
    Ok(())
}

#[tokio::test]
async fn union_interleaves_compatible_hash_partitions() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    let sql = "SELECT grp, count(*) AS n FROM w WHERE id <= 5 GROUP BY grp
        UNION ALL SELECT grp, count(*) AS n FROM w WHERE id IN (1, 6) GROUP BY grp";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(false)
        .to_string();
    assert!(display.contains("InterleaveExec"), "{display}");
    let (actual, tasks, shuffles) = bounded_run(&ctx, sql, false).await?;
    assert_eq!(
        actual,
        rows(&[
            [None, Some(1)],
            [None, Some(1)],
            [Some(1), Some(1)],
            [Some(1), Some(3)],
            [Some(2), Some(1)],
        ])
    );
    assert_eq!(tasks.last().unwrap().len(), WORKERS);
    assert_eq!(
        shuffles
            .iter()
            .filter(|&&kind| kind == ShufflePartitioning::Hash)
            .count(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn nested_loop_range_join_rows_and_retry() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    table(
        &ctx,
        dir.path(),
        "l",
        &[
            &[(1, None, Some(1)), (3, None, None)],
            &[(2, None, Some(2))],
            &[(1, None, Some(1)), (4, None, Some(8))],
        ],
    )
    .await?;
    table(
        &ctx,
        dir.path(),
        "r",
        &[
            &[(10, None, Some(2)), (12, None, None)],
            &[(11, None, Some(3))],
        ],
    )
    .await?;
    let matched = [
        [Some(1), Some(10)],
        [Some(1), Some(11)],
        [Some(1), Some(10)],
        [Some(1), Some(11)],
        [Some(2), Some(11)],
    ];
    for (join, additional) in [
        ("INNER", vec![]),
        ("LEFT", vec![[Some(3), None], [Some(4), None]]),
        ("RIGHT", vec![[None, Some(12)]]),
        (
            "FULL",
            vec![[Some(3), None], [Some(4), None], [None, Some(12)]],
        ),
    ] {
        let sql = format!(
            "SELECT l.id AS lid, r.id AS rid FROM l {join} JOIN r
            ON l.ts < r.ts AND r.ts <= l.ts + 2"
        );
        let expected = rows(&[matched.to_vec(), additional].concat());
        let (actual, tasks, _) = bounded_run(&ctx, &sql, join == "INNER").await?;
        assert_eq!(actual, expected, "{join}");
        let root = tasks.last().unwrap();
        if join == "FULL" {
            assert_eq!(root.len(), 1);
        } else if join == "INNER" {
            assert!(root.iter().filter(|&&n| n > 0).count() > 1, "{tasks:?}");
        }
    }
    for (join, side, expected) in [
        ("LEFT SEMI", "l", vec![[Some(1)], [Some(1)], [Some(2)]]),
        ("RIGHT SEMI", "r", vec![[Some(10)], [Some(11)]]),
        ("LEFT ANTI", "l", vec![[Some(3)], [Some(4)]]),
        ("RIGHT ANTI", "r", vec![[Some(12)]]),
    ] {
        let sql = format!(
            "SELECT {side}.id FROM l {join} JOIN r
            ON l.ts < r.ts AND r.ts <= l.ts + 2"
        );
        assert_eq!(
            bounded_run(&ctx, &sql, false).await?.0,
            rows(&expected),
            "{join}"
        );
    }
    let sql = "SELECT l.id AS lid, r.id AS rid FROM l JOIN r
         ON l.ts < r.ts AND r.ts <= l.ts + 2 ORDER BY lid DESC, rid LIMIT 2";
    assert_eq!(
        bounded_run(&ctx, sql, false).await?.0,
        rows(&[[Some(2), Some(11)], [Some(1), Some(10)]])
    );
    Ok(())
}

#[tokio::test]
async fn range_join_preserves_probe_hash_layout_for_aggregation() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    table(&ctx, dir.path(), "b", &[&[(7, None, Some(7))]]).await?;
    let sql = "SELECT p.grp, SUM(p.rn) AS n
        FROM b RIGHT JOIN (
            SELECT grp, ts, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) AS rn FROM w
        ) p ON b.ts < p.ts
        GROUP BY p.grp";
    let (actual, _, _) = bounded_run(&ctx, sql, false).await?;
    assert_eq!(
        actual,
        rows(&[[None, Some(3)], [Some(1), Some(6)], [Some(2), Some(1)]])
    );
    Ok(())
}

#[tokio::test]
async fn nested_loop_range_join_empty_sides() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    table(&ctx, dir.path(), "empty_input", &[&[], &[]]).await?;
    for (left, right, join, side, expected) in [
        ("w", "empty_input", "LEFT", "l", 6),
        ("empty_input", "w", "RIGHT", "r", 6),
        ("w", "empty_input", "FULL", "l", 6),
        ("empty_input", "w", "FULL", "r", 6),
        ("w", "empty_input", "INNER", "l", 0),
        ("empty_input", "w", "INNER", "r", 0),
        ("empty_input", "empty_input", "FULL", "l", 0),
        ("w", "empty_input", "LEFT ANTI", "l", 6),
        ("empty_input", "w", "RIGHT ANTI", "r", 6),
        ("w", "empty_input", "LEFT SEMI", "l", 0),
        ("empty_input", "w", "RIGHT SEMI", "r", 0),
    ] {
        let sql = format!(
            "SELECT {side}.id FROM {left} l {join} JOIN {right} r ON l.ts < r.ts"
        );
        let actual = bounded_run(&ctx, &sql, false).await?.0;
        assert_eq!(
            actual,
            (1..=expected).map(|id| vec![Some(id)]).collect::<Rows>(),
            "{sql}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn range_broadcast_falls_back_to_one_gather_when_build_exceeds_row_budget()
-> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    windows(&ctx, dir.path()).await?;
    let build = (0..32_769)
        .map(|id| (id, None, Some(-1)))
        .collect::<Vec<_>>();
    table(&ctx, dir.path(), "large_build", &[&build]).await?;
    let (actual, tasks, _) = bounded_run(
        &ctx,
        "SELECT w.id FROM large_build b RIGHT ANTI JOIN w ON b.ts > w.ts",
        true,
    )
    .await?;
    assert_eq!(actual, (1..=6).map(|id| vec![Some(id)]).collect::<Rows>());
    assert_eq!(tasks.last().unwrap(), &[6, 0, 0]);
    Ok(())
}

#[tokio::test]
async fn range_join_rejects_candidate_budget_before_payload_reads() -> Result<()> {
    let ctx = context();
    let dir = tempdir()?;
    let left = (0..4097).map(|id| (id, None, Some(id))).collect::<Vec<_>>();
    let right = (0..4097)
        .map(|id| (id, None, Some(-id)))
        .collect::<Vec<_>>();
    table(&ctx, dir.path(), "l", &[&left]).await?;
    table(&ctx, dir.path(), "r", &[&right]).await?;
    let store = Arc::new(CountingStore::default());
    let sql = "SELECT l.id AS lid, r.id AS rid FROM l FULL JOIN r ON l.ts < r.ts";
    let (dag, executor) = prepare(&ctx, sql, &store, &Path::from("budget")).await?;
    let (join, producers) = dag.stages().split_last().unwrap();
    assert_eq!(join.task_count(), 1);
    for stage in producers {
        for task_id in 0..stage.task_count() {
            let task = DagTask {
                stage_id: stage.id().0,
                task_id,
                attempt_id: 0,
            };
            executor
                .commit(executor.run_task(task, &mut None).await?)
                .await?;
        }
        executor.finalize(stage.id().0).await?;
    }
    let before = store.ranges.load(Ordering::Relaxed);
    for attempt_id in 0..2 {
        let task = DagTask {
            stage_id: join.id().0,
            task_id: 0,
            attempt_id,
        };
        let error = executor.run_task(task, &mut None).await.unwrap_err();
        assert!(error.to_string().contains("candidate pairs"), "{error}");
    }
    assert_eq!(store.ranges.load(Ordering::Relaxed), before);
    assert!(executor.finalize(join.id().0).await.is_err());
    Ok(())
}
