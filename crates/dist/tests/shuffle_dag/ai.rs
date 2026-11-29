// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::Int64Array;
use datafusion::common::Result;
use datafusion::physical_plan::joins::PartitionMode;
use datafusion::prelude::SessionContext;
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmProviderRegistry, LlmRequest,
    LlmResponse, MockLlmBackend,
};
use datafusion_ai::session_context_with_ai_config;
use datafusion_dist::{
    DagFaults, DagOptions, DistCodecs, LlmExecCodec, LocalDagRunner, ShuffleStageReader,
    plan_dag,
};
use futures::future::BoxFuture;
use object_store::{memory::InMemory, path::Path};
use tempfile::tempdir;

use super::dag::{config, fixture, rows};

#[derive(Debug, Default)]
struct CountingBackend(AtomicUsize);

impl LlmBackend for CountingBackend {
    fn generate<'s, 'f>(
        &'s self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'f, std::result::Result<LlmResponse, LlmBackendError>>
    where
        's: 'f,
        Self: 'f,
    {
        assert_eq!(request.prompts.len(), 1);
        self.0.fetch_add(1, Ordering::Relaxed);
        MockLlmBackend.generate(request, cancel)
    }
}

fn session(
    mode: PartitionMode,
) -> Result<(SessionContext, Arc<CountingBackend>, DistCodecs)> {
    let backend = Arc::new(CountingBackend::default());
    let registry = LlmProviderRegistry::default();
    registry.register("counting", backend.clone())?;
    let mut config = config(6).with_extension(Arc::new(registry));
    let threshold = if mode == PartitionMode::Partitioned {
        0
    } else {
        usize::MAX
    };
    config
        .options_mut()
        .optimizer
        .hash_join_single_partition_threshold = threshold;
    config
        .options_mut()
        .optimizer
        .hash_join_single_partition_threshold_rows = threshold;
    let ctx = session_context_with_ai_config(config);
    let mut codecs = DistCodecs::default();
    codecs.physical.register(Arc::new(LlmExecCodec::new()))?;
    Ok((ctx, backend, codecs))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn downstream_aggregate_retry_does_not_repeat_llm() -> Result<()> {
    let dir = tempdir()?;
    let (ctx, backend, codecs) = session(PartitionMode::Partitioned)?;
    fixture(&ctx, dir.path()).await?;
    let dedup = "FROM clips l LEFT ANTI JOIN seen r ON l.clip_id = r.clip_id";
    let count = ctx
        .sql(&format!("SELECT COUNT(*) {dedup}"))
        .await?
        .collect()
        .await?;
    let dedup_rows = count[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0) as usize;
    let sql = format!(
        r#"
        SELECT clip_id, COUNT(*) AS n, SUM(LENGTH(answer)) AS total
        FROM (
            SELECT l.clip_id, llm(CAST(l.id AS VARCHAR), 'mock',
                '{{"provider":"counting","batch_size":1}}') AS answer
            {dedup}
        )
        GROUP BY clip_id
        ORDER BY total DESC, clip_id ASC NULLS LAST LIMIT 8
    "#
    );
    let frame = ctx.sql(&sql).await?;
    let baseline = rows(&frame.clone().collect().await?)?;
    assert_eq!(backend.0.swap(0, Ordering::Relaxed), dedup_rows);
    assert!(dedup_rows > 0);

    let dag = plan_dag(
        &frame.create_physical_plan().await?,
        &codecs,
        DagOptions::default(),
    )?;
    assert!(dag.stages().len() >= 3);
    let llm = dag
        .stages()
        .iter()
        .find(|stage| !stage.retryable())
        .unwrap();
    assert_eq!(llm.root_operator(), "LlmExec");
    let aggregate = dag
        .stages()
        .iter()
        .find(|stage| {
            stage.id() > llm.id()
                && stage.root_operator() == "AggregateExec"
                && stage.task_count() > 1
        })
        .expect("retryable downstream aggregate stage");
    let store = Arc::new(InMemory::new());
    let runner =
        LocalDagRunner::new(&ctx.task_ctx(), store.clone(), Path::from("ai-dag"))
            .with_faults(DagFaults {
                fail_first: Some((aggregate.id(), 0)),
                duplicate_submissions: true,
            });
    let result = runner.run(&dag).await?;
    assert_eq!(rows(&result.batches)?, baseline);
    assert_eq!(backend.0.load(Ordering::Relaxed), dedup_rows);
    let retries =
        ShuffleStageReader::load(store, result.manifests[aggregate.id().0].clone(), 2)
            .await?;
    assert_eq!(retries.manifest().winners[0].attempt_id, 1);
    assert!(
        runner
            .run(&dag)
            .await
            .unwrap_err()
            .to_string()
            .contains("already used")
    );
    assert_eq!(backend.0.load(Ordering::Relaxed), dedup_rows);
    println!(
        "LLM requests={dedup_rows}, stage count={}, retried aggregate stage={}",
        dag.stages().len(),
        aggregate.id().0
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broadcast_probe_retry_reuses_effectful_build() -> Result<()> {
    use datafusion::common::JoinType;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::HashJoinExecBuilder;

    let dir = tempdir()?;
    let (ctx, backend, codecs) = session(PartitionMode::CollectLeft)?;
    fixture(&ctx, dir.path()).await?;
    let build = ctx
        .sql(
            r#"SELECT clip_id, llm(CAST(id AS VARCHAR), 'mock',
        '{"provider":"counting","batch_size":1}') AS answer FROM seen"#,
        )
        .await?
        .create_physical_plan()
        .await?;
    let probe = ctx
        .sql("SELECT clip_id, id FROM clips")
        .await?
        .create_physical_plan()
        .await?;
    let join = HashJoinExecBuilder::new(
        Arc::new(CoalescePartitionsExec::new(build)),
        probe,
        vec![(
            Arc::new(Column::new("clip_id", 0)),
            Arc::new(Column::new("clip_id", 0)),
        )],
        JoinType::Inner,
    )
    .with_partition_mode(PartitionMode::CollectLeft)
    .build_exec()?;
    let dag = plan_dag(&join, &codecs, DagOptions::default())?;
    let join = collect(join, ctx.task_ctx()).await?;
    assert_eq!(backend.0.swap(0, Ordering::Relaxed), 46);
    let probe = dag.stages().last().unwrap();
    assert_eq!(probe.root_operator(), "HashJoinExec");
    assert!(probe.task_count() > 1);
    assert_eq!(
        dag.stages()
            .iter()
            .filter(|stage| !stage.retryable())
            .count(),
        1
    );

    let store = Arc::new(InMemory::new());
    let result =
        LocalDagRunner::new(&ctx.task_ctx(), store.clone(), Path::from("broadcast-llm"))
            .with_faults(DagFaults {
                fail_first: Some((probe.id(), 0)),
                duplicate_submissions: true,
            })
            .run(&dag)
            .await?;
    let mut expected = rows(&join)?;
    let mut actual = rows(&result.batches)?;
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(expected, actual);
    assert_eq!(backend.0.load(Ordering::Relaxed), 46);
    let published =
        ShuffleStageReader::load(store, result.manifests[probe.id().0].clone(), 2)
            .await?;
    assert_eq!(published.manifest().winners[0].attempt_id, 1);
    println!(
        "LLM build requests=46 across {} probe tasks and one retry",
        probe.task_count()
    );
    Ok(())
}
