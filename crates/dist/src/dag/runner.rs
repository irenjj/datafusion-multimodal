// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::sync::Arc;

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, exec_datafusion_err, exec_err, plan_err};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlanProperties, collect};
use datafusion_proto::bytes::physical_plan_from_bytes_with_extension_codec;
use object_store::ObjectStore;
use object_store::path::Path;
use tokio::task::JoinSet;
use tokio::time::{Instant, interval_at};

use crate::fingerprint::split_fingerprint;
use crate::shuffle::{
    ConsolidatedShuffleSink, ShuffleManifestRef, ShufflePartitionExec,
    ShuffleSplitCheckpoint, ShuffleStageCoordinator, ShuffleStageReader,
};
use crate::sink::put_create;
use crate::{
    CommitOutcome, DistPhysicalCodec, LeaseConfig, LeaseToken, LeasedSplitQueue, Split,
    SplitMetrics, SplitOutput, SplitState, SystemClock,
};

use super::input::DagInputCodec;
use super::{DagOptions, DagStage, ExecutionDag, StageId};

/// Faults for exercising retry and commit behavior in the local runner.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct DagFaults {
    /// Fail attempt zero of this (stage, task) after its object is written and before commit.
    pub fail_first: Option<(StageId, usize)>,
    /// Replay the winning lease commit and its checkpoint submission.
    pub duplicate_submissions: bool,
}

/// Completed query output and immutable stage publications.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct DagRunResult {
    /// Result batches from the final stage.
    pub batches: Vec<RecordBatch>,
    /// Manifest references indexed by stage ID.
    pub manifests: Vec<ShuffleManifestRef>,
}

/// Executes a stage DAG with independent, fenced local tasks.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct LocalDagRunner {
    ctx: Arc<TaskContext>,
    store: Arc<dyn ObjectStore>,
    run_root: Path,
    faults: DagFaults,
}

impl LocalDagRunner {
    /// Set the worker environment and a new prefix for this DAG invocation.
    pub fn new(ctx: &TaskContext, store: Arc<dyn ObjectStore>, run_root: Path) -> Self {
        // Independently leased partitions own their file groups. Join and
        // Top-K bound accumulators cannot wait on sibling partitions of a
        // freshly decoded plan, so disable their detached runtime filters.
        let config = ctx
            .session_config()
            .clone()
            .set_bool(
                "datafusion.execution.enable_file_stream_work_stealing",
                false,
            )
            .set_bool("datafusion.optimizer.enable_dynamic_filter_pushdown", false);
        let ctx = Arc::new(TaskContext::new(
            ctx.task_id(),
            ctx.session_id(),
            config,
            ctx.scalar_functions().clone(),
            ctx.higher_order_functions().clone(),
            ctx.aggregate_functions().clone(),
            ctx.window_functions().clone(),
            ctx.runtime_env(),
        ));
        Self {
            ctx,
            store,
            run_root,
            faults: DagFaults::default(),
        }
    }

    /// Inject deterministic failures and duplicate submissions.
    pub fn with_faults(mut self, faults: DagFaults) -> Self {
        self.faults = faults;
        self
    }

    /// Run all stages once. A used run prefix fails closed, including after an
    /// incomplete run with possible non-idempotent side effects.
    pub async fn run(&self, dag: &ExecutionDag) -> Result<DagRunResult> {
        if let Some((stage, task)) = self.faults.fail_first
            && dag
                .stages
                .get(stage.0)
                .is_none_or(|stage| task >= stage.tasks)
        {
            return plan_err!("DAG fault references an unknown task {}:{task}", stage.0);
        }
        let marker = self.run_root.clone().join("DAG_RUN_STARTED");
        if !put_create(self.store.as_ref(), &marker, b"df.dist.dag.v1\n".to_vec()).await?
        {
            return exec_err!("DAG run prefix was already used: {}", self.run_root);
        }

        let mut manifests = Vec::with_capacity(dag.stages.len());
        let mut readers = Vec::with_capacity(dag.stages.len());
        for stage in &dag.stages {
            let mut bindings = BTreeMap::new();
            for (&source, input) in &stage.inputs {
                let reader = readers.get(source.0).ok_or_else(|| {
                    exec_datafusion_err!(
                        "Unpublished dependency {} of stage {}",
                        source.0,
                        stage.id.0
                    )
                })?;
                bindings.insert(source, input.bind(reader, &self.ctx)?);
            }
            let mut registry = dag.registry.clone();
            registry.register(Arc::new(DagInputCodec(bindings)))?;
            let reference = self
                .run_stage(stage, dag.options, DistPhysicalCodec::new(registry))
                .await?;
            let reader = ShuffleStageReader::load(
                Arc::clone(&self.store),
                reference.clone(),
                dag.options.read_concurrency,
            )
            .await?;
            if reader.manifest().upstream_plan_fingerprint != stage.fingerprint {
                return exec_err!(
                    "Published manifest fingerprint differs from stage {}",
                    stage.id.0
                );
            }
            manifests.push(reference);
            readers.push(reader);
        }

        let reader = readers
            .pop()
            .ok_or_else(|| exec_datafusion_err!("DAG has no final stage"))?;
        let plan = ShufflePartitionExec::try_new(reader, 0, &self.ctx)?;
        let batches = collect(Arc::new(plan), Arc::clone(&self.ctx)).await?;
        Ok(DagRunResult { batches, manifests })
    }

    async fn run_stage(
        &self,
        stage: &DagStage,
        options: DagOptions,
        codec: DistPhysicalCodec,
    ) -> Result<ShuffleManifestRef> {
        let stage_root = self
            .run_root
            .clone()
            .join(format!("stage-{:016x}", stage.id.0));
        let sink = ConsolidatedShuffleSink::try_new(
            Arc::clone(&self.store),
            stage_root.clone(),
            Arc::clone(&stage.schema),
            stage.write_partitioning.clone(),
            options.write,
        )?;
        let mut coordinator = ShuffleStageCoordinator::try_new(
            Arc::clone(&self.store),
            stage_root,
            stage.fingerprint.clone(),
            Arc::clone(&stage.schema),
            &stage.write_partitioning,
            0..(stage.tasks as u64),
            stage.write_ordering.as_ref(),
        )?;
        let splits = (0..stage.tasks as u64).map(|split_id| Split {
            split_id,
            attempt_id: 0,
            file_proto: vec![],
            fingerprint: split_fingerprint(&stage.fingerprint, &split_id.to_le_bytes()),
        });
        let lease_config = LeaseConfig {
            max_attempts: if stage.retryable {
                options.max_attempts
            } else {
                1
            },
            ..LeaseConfig::default()
        };
        let queue = LeasedSplitQueue::new(
            splits,
            lease_config,
            Arc::new(SystemClock::default()),
        )?;
        let worker = Arc::new(StageWorker {
            id: stage.id,
            tasks: stage.tasks,
            schema: Arc::clone(&stage.schema),
            plan_bytes: stage.plan_bytes.clone(),
            sink,
            queue,
            lease_config,
            codec,
            ctx: Arc::clone(&self.ctx),
            faults: self.faults,
            retryable: stage.retryable,
        });
        let mut workers = JoinSet::new();
        for worker_id in 0..options.workers.min(stage.tasks) as u64 {
            let worker = Arc::clone(&worker);
            workers.spawn(async move { worker.run(worker_id).await });
        }
        let accepted = async {
            while let Some(result) = workers.join_next().await {
                let checkpoints = result.map_err(|error| {
                    exec_datafusion_err!(
                        "DAG worker for stage {} stopped: {error}",
                        stage.id.0
                    )
                })??;
                for checkpoint in checkpoints {
                    if !coordinator.submit(checkpoint.clone()).await? {
                        return exec_err!(
                            "Multiple leased winners for stage {}",
                            stage.id.0
                        );
                    }
                    if self.faults.duplicate_submissions
                        && !coordinator.submit(checkpoint).await?
                    {
                        return exec_err!("DAG checkpoint replay lost its winner");
                    }
                }
            }
            Ok::<_, datafusion::common::DataFusionError>(())
        }
        .await;
        if let Err(error) = accepted {
            workers.shutdown().await;
            return Err(error);
        }
        coordinator.publish().await
    }
}

struct StageWorker {
    id: StageId,
    tasks: usize,
    schema: datafusion::arrow::datatypes::SchemaRef,
    plan_bytes: Vec<u8>,
    sink: ConsolidatedShuffleSink,
    queue: LeasedSplitQueue,
    lease_config: LeaseConfig,
    codec: DistPhysicalCodec,
    ctx: Arc<TaskContext>,
    faults: DagFaults,
    retryable: bool,
}

impl StageWorker {
    async fn run(&self, worker_id: u64) -> Result<Vec<ShuffleSplitCheckpoint>> {
        let mut accepted = Vec::new();
        while let Some((_, token)) = self.queue.claim(worker_id)? {
            self.queue.start(&token)?;
            let checkpoint = match self.with_heartbeat(&token).await {
                Ok(checkpoint) => checkpoint,
                Err(error) => {
                    self.queue.report_failure(
                        &token,
                        self.retryable,
                        error.to_string(),
                    )?;
                    if self.queue.state(token.split_id)? == SplitState::Failed {
                        return exec_err!(
                            "DAG stage {} task {} attempt {} failed: {error}",
                            self.id.0,
                            token.split_id,
                            token.attempt_id
                        );
                    }
                    continue;
                }
            };
            let output_rows = checkpoint
                .partitions
                .iter()
                .try_fold(0_usize, |sum, range| {
                    usize::try_from(range.rows)
                        .ok()
                        .and_then(|rows| sum.checked_add(rows))
                })
                .ok_or_else(|| exec_datafusion_err!("DAG output row count overflow"))?;
            let output = || SplitOutput {
                split_id: token.split_id,
                attempt_id: token.attempt_id,
                batches: vec![],
                metrics: SplitMetrics {
                    output_rows,
                    ..SplitMetrics::default()
                },
            };
            if self.queue.commit(&token, output())? != CommitOutcome::Committed {
                return exec_err!(
                    "DAG task unexpectedly replayed its initial lease commit"
                );
            }
            if self.faults.duplicate_submissions
                && self.queue.commit(&token, output())? != CommitOutcome::AlreadyCommitted
            {
                return exec_err!("DAG task failed to replay its lease commit");
            }
            accepted.push(checkpoint);
        }
        Ok(accepted)
    }

    async fn with_heartbeat(&self, token: &LeaseToken) -> Result<ShuffleSplitCheckpoint> {
        let period = self.lease_config.lease_ttl / 3;
        let mut heartbeat = interval_at(Instant::now() + period, period);
        let work = self.execute(token);
        tokio::pin!(work);
        loop {
            tokio::select! {
                result = &mut work => return result,
                _ = heartbeat.tick() => self.queue.heartbeat(token)?,
            }
        }
    }

    async fn execute(&self, token: &LeaseToken) -> Result<ShuffleSplitCheckpoint> {
        let task = token.split_id as usize;
        let plan = physical_plan_from_bytes_with_extension_codec(
            &self.plan_bytes,
            &self.ctx,
            &self.codec,
        )?;
        if plan.schema() != self.schema
            || plan.output_partitioning().partition_count() != self.tasks
        {
            return exec_err!(
                "Decoded DAG stage {} changed its schema or task count",
                self.id.0
            );
        }
        let input = plan.execute(task, Arc::clone(&self.ctx))?;
        let checkpoint = self
            .sink
            .write_partition(token.split_id, token.attempt_id, task, self.tasks, input)
            .await?;
        if token.attempt_id == 0 && self.faults.fail_first == Some((self.id, task)) {
            return exec_err!(
                "Injected failure after writing DAG stage {} task {task}",
                self.id.0
            );
        }
        Ok(checkpoint)
    }
}
