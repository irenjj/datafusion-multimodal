// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::Int64Array;
use datafusion::common::Result;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmProviderRegistry, LlmRequest,
    LlmResponse, MockLlmBackend,
};
use datafusion_ai::session_context_with_ai_config;
use datafusion_dist::{
    DagExecutor, DagOptions, DagPlan, DagTask, DistCodecs, LlmExecCodec,
    ShuffleStageReader, SinkOptions, StageOutputReader, plan_dag,
};
use futures::future::BoxFuture;
use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
use tempfile::tempdir;

use super::{config, fixture, rows};

#[derive(Debug, Default)]
struct CountingChat(AtomicUsize);

impl LlmBackend for CountingChat {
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

#[tokio::test]
async fn published_inference_is_read_after_downstream_failure_without_recomputation()
-> Result<()> {
    let backend = Arc::new(CountingChat::default());
    let registry = LlmProviderRegistry::default();
    registry.register("counting", backend.clone())?;
    let ctx =
        session_context_with_ai_config(config(6).with_extension(Arc::new(registry)));
    let dir = tempdir()?;
    fixture(&ctx, dir.path()).await?;
    let anti = "FROM clips l LEFT ANTI JOIN seen r ON l.clip_id = r.clip_id";
    let dedup = ctx
        .sql(&format!("SELECT COUNT(*) {anti}"))
        .await?
        .collect()
        .await?;
    let dedup = dedup[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0) as usize;
    let sql = format!(
        r#"
        SELECT score, COUNT(*) AS n, SUM(LENGTH(answer)) AS total
        FROM (SELECT l.clip_id AS score,
                     llm(CAST(l.id AS VARCHAR), 'mock', '{{"provider":"counting","batch_size":1}}') AS answer
              {anti})
        GROUP BY score ORDER BY total DESC, score ASC NULLS LAST LIMIT 8
    "#
    );
    let frame = ctx.sql(&sql).await?;
    let expected = rows(&frame.clone().collect().await?)?;
    assert!(dedup > 0);
    assert_eq!(backend.0.swap(0, Ordering::Relaxed), dedup);

    let codecs = DistCodecs::default().with_physical_codecs({
        let mut registry = datafusion_dist::DistExtensionRegistry::default();
        registry.register(Arc::new(LlmExecCodec::new()))?;
        registry
    });
    let dag = plan_dag(
        &frame.create_physical_plan().await?,
        &codecs,
        DagOptions::default(),
    )?;
    let wire =
        serde_json::to_vec(&DagPlan::try_new(&dag, SinkOptions::default())?).unwrap();
    let fenced = dag
        .stages()
        .iter()
        .find(|stage| !stage.retryable())
        .unwrap()
        .id();
    let dependent = dag
        .stages()
        .iter()
        .find(|stage| stage.dependencies().any(|id| id == fenced))
        .unwrap();
    let root = Path::from("transported-ai");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let make_worker = || {
        DagExecutor::try_new(
            serde_json::from_slice(&wire).unwrap(),
            &ctx.task_ctx(),
            store.clone(),
            root.clone(),
            &codecs,
        )
    };
    let coordinator = make_worker()?;
    coordinator.start().await?;
    let mut fault = None;
    for stage in dag.stages() {
        let stage_id = stage.id().0;
        for task_id in 0..stage.task_count() {
            let mut task = DagTask {
                stage_id,
                task_id,
                attempt_id: 0,
            };
            if let Some((partition, path)) = &fault
                && stage.id() == dependent.id()
                && task_id == *partition
            {
                let bytes = store.get(path).await?.bytes().await?;
                store.delete(path).await?;
                let error = make_worker()?.run_task(task, &mut None).await.unwrap_err();
                assert!(error.to_string().contains(path.as_ref()), "{error}");
                assert_eq!(backend.0.load(Ordering::Relaxed), dedup);
                assert!(coordinator.cleanup().await.is_err());
                store.put(path, bytes.into()).await?;
                task.attempt_id = 1;
            }
            let receipt = make_worker()?.run_task(task, &mut None).await?;
            if stage.id() == fenced {
                let requests = backend.0.load(Ordering::Relaxed);
                let error = make_worker()?.run_task(task, &mut None).await.unwrap_err();
                assert!(error.to_string().contains("already started"));
                assert_eq!(backend.0.load(Ordering::Relaxed), requests);
            }
            coordinator.commit(receipt).await?;
        }
        let published = coordinator.finalize(stage_id).await?;
        if stage.id() == fenced {
            assert_eq!(backend.0.load(Ordering::Relaxed), dedup);
            assert_eq!(published.manifest.unwrap().llm_requests, dedup);
            assert_eq!(
                published.parquet_path.unwrap().filename(),
                Some("STAGE_MANIFEST.json")
            );
            let reader =
                ShuffleStageReader::load(store.clone(), published.shuffle.unwrap(), 2)
                    .await?;
            let winner = reader
                .manifest()
                .winners
                .iter()
                .find(|winner| winner.partitions[0].rows > 0)
                .unwrap();
            fault = Some((
                winner.split_id as usize,
                Path::parse(format!(
                    "{root}/_dag/stage-{stage_id:016x}/shuffle/{}",
                    winner.object_path,
                ))
                .unwrap(),
            ));
        } else if stage.id() == dependent.id() {
            let reader =
                ShuffleStageReader::load(store.clone(), published.shuffle.unwrap(), 2)
                    .await?;
            assert_eq!(
                reader.manifest().winners[fault.as_ref().unwrap().0].attempt_id,
                1
            );
        }
    }
    assert_eq!(backend.0.load(Ordering::Relaxed), dedup);
    let origin = ObjectStoreUrl::parse("memory://worker-ai")?;
    ctx.register_object_store(origin.as_ref(), store);
    let reader = StageOutputReader::open(&ctx, origin, &root).await?;
    ctx.register_table("output", reader.data_table())?;
    let actual = ctx
        .sql("SELECT * FROM output ORDER BY total DESC, score ASC NULLS LAST")
        .await?
        .collect()
        .await?;
    assert_eq!(rows(&actual)?, expected);
    println!("Unchanged request count after downstream retry: {dedup}");
    Ok(())
}
