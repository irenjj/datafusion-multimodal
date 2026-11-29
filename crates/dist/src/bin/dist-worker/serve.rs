// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeSet;
use std::io::{self, BufRead};

use datafusion::common::{Result, exec_datafusion_err, plan_datafusion_err, plan_err};
#[cfg(feature = "lake")]
use datafusion_dist::LanceBackfillJob;
use datafusion_dist::{
    DagTask, DagTaskReceipt, LeaseConfig, LocalWorker, ParquetSplitSink, PreparedStage,
    ReplaySummary, SplitMetrics, StageManifest,
};
#[cfg(feature = "lake")]
use datafusion_lake::backfill::BackfillReceipt;
use serde::{Deserialize, Serialize};

use super::dag::{DagJob, Finalized, LoadedDag};
#[cfg(feature = "lake")]
use super::job;
use super::replay::{ReplayOptions, lease_config};
use super::{
    AttemptReceipt, FailureDetails, PlanningOptions, StageJob, run_attempt, write_json,
};

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Ping,
    Plan {
        options: Box<PlanningOptions>,
    },
    LoadJob {
        job_id: String,
        job: Box<StageJob>,
        output_root: Option<String>,
    },
    RunSplit {
        job_id: String,
        split_id: u64,
        attempt_id: u32,
    },
    CommitSplit {
        job_id: String,
        receipt: Box<AttemptReceipt>,
    },
    FinalizeStage {
        job_id: String,
    },
    LoadDag {
        job_id: String,
        job: Box<DagJob>,
    },
    StartDag {
        job_id: String,
    },
    RunDagTask {
        job_id: String,
        task: DagTask,
    },
    CommitDagTask {
        job_id: String,
        receipt: Box<DagTaskReceipt>,
    },
    FinalizeDag {
        job_id: String,
        stage_id: usize,
    },
    CleanupDag {
        job_id: String,
    },
    ReplayDlq {
        options: Box<ReplayOptions>,
        timeout_secs: Option<f64>,
        max_attempts: Option<u32>,
    },
    #[cfg(feature = "lake")]
    PrepareLanceBackfill {
        dataset: String,
        stage_output_root: String,
    },
    #[cfg(feature = "lake")]
    LoadLanceBackfillJob {
        job_id: String,
        job: Box<LanceBackfillJob>,
    },
    #[cfg(feature = "lake")]
    WriteLanceBackfillUnit {
        job_id: Option<String>,
        job: Option<Box<LanceBackfillJob>>,
        fragment_id: u32,
        attempt_id: u32,
    },
    #[cfg(feature = "lake")]
    FinalizeLanceBackfill {
        job: Box<LanceBackfillJob>,
        receipts: Vec<BackfillReceipt>,
    },
    Shutdown,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Reply<'a> {
    Success { ok: bool, result: &'a Response },
    Failure { ok: bool, error: Failure },
}

#[derive(Serialize)]
struct Failure {
    #[serde(flatten)]
    details: FailureDetails,
    message: String,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    Pong {
        protocol: &'static str,
    },
    StageJob(Box<StageJob>),
    Receipt(AttemptReceipt),
    Manifest(StageManifest),
    Replay(Box<ReplaySummary>),
    DagTask(Box<DagTaskReceipt>),
    DagStage(Box<Finalized>),
    #[cfg(feature = "lake")]
    BackfillJob(Box<LanceBackfillJob>),
    #[cfg(feature = "lake")]
    BackfillReceipt(Box<BackfillReceipt>),
    #[cfg(feature = "lake")]
    DatasetVersion {
        dataset_version: u64,
    },
    Ack,
}

struct LoadedJob {
    id: String,
    job: StageJob,
    _worker: LocalWorker,
    stage: PreparedStage,
    sink: ParquetSplitSink,
}

impl LoadedJob {
    fn prepare(id: String, job: StageJob, output_root: Option<&str>) -> Result<Self> {
        if id.trim().is_empty() {
            return plan_err!("job_id cannot be empty");
        }
        job.validate()?;
        let mut fingerprints = BTreeSet::new();
        for (index, split) in job.splits.iter().enumerate() {
            if split.split_id != index as u64 || !fingerprints.insert(&split.fingerprint)
            {
                return plan_err!("Invalid stage job split inventory");
            }
        }
        let mut pending_ids = BTreeSet::new();
        for pending in &job.pending_splits {
            if !pending_ids.insert(pending.split_id)
                || usize::try_from(pending.split_id)
                    .ok()
                    .and_then(|id| job.splits.get(id))
                    .is_none_or(|split| pending.attempt_id < split.attempt_id)
            {
                return plan_err!("Invalid pending split in stage job");
            }
        }
        let worker = job.worker()?;
        let stage = worker.prepare_stage(job.stage())?;
        let sink = job.sink_with_context(output_root, Some(worker.context()))?;
        Ok(Self {
            id,
            job,
            _worker: worker,
            stage,
            sink,
        })
    }
}

#[derive(Default)]
struct Server {
    loaded: Option<LoadedJob>,
    dag: Option<(String, LoadedDag)>,
    #[cfg(feature = "lake")]
    backfill: Option<(String, Box<LanceBackfillJob>)>,
}

impl Server {
    fn job(&self, id: &str) -> Result<&LoadedJob> {
        self.loaded
            .as_ref()
            .filter(|loaded| loaded.id == id)
            .ok_or_else(|| plan_datafusion_err!("No stage loaded for job_id"))
    }

    fn dag(&self, id: &str) -> Result<&LoadedDag> {
        self.dag
            .as_ref()
            .filter(|(job_id, _)| job_id == id)
            .map(|(_, dag)| dag)
            .ok_or_else(|| plan_datafusion_err!("No DAG loaded for job_id"))
    }

    async fn handle(
        &mut self,
        request: Request,
        failure_metrics: &mut Option<SplitMetrics>,
    ) -> Result<Response> {
        match request {
            Request::Ping => Ok(Response::Pong {
                protocol: "df-worker-serve-v1",
            }),
            Request::Plan { options } => Ok(Response::StageJob(Box::new(
                StageJob::plan(*options).await?,
            ))),
            Request::LoadJob {
                job_id,
                job,
                output_root,
            } => {
                if self.loaded.is_some() {
                    return plan_err!("A stage job is already loaded");
                }
                self.loaded =
                    Some(LoadedJob::prepare(job_id, *job, output_root.as_deref())?);
                Ok(Response::Ack)
            }
            Request::RunSplit {
                job_id,
                split_id,
                attempt_id,
            } => {
                let loaded = self.job(&job_id)?;
                let split = loaded.job.split(split_id, attempt_id)?;
                Ok(Response::Receipt(
                    run_attempt(&loaded.stage, &loaded.sink, &split, failure_metrics)
                        .await?,
                ))
            }
            Request::CommitSplit { job_id, receipt } => {
                let loaded = self.job(&job_id)?;
                let split = loaded
                    .job
                    .split(receipt.artifact.split_id, receipt.artifact.attempt_id)?;
                loaded
                    .sink
                    .commit_split_with_metrics(&split, receipt.artifact, receipt.metrics)
                    .await?;
                Ok(Response::Ack)
            }
            Request::FinalizeStage { job_id } => {
                let loaded = self.job(&job_id)?;
                let manifest = loaded.sink.finalize_stage(&loaded.job.splits).await?;
                Ok(Response::Manifest(manifest))
            }
            Request::LoadDag { job_id, job } => {
                if self.dag.is_some() {
                    return plan_err!("A DAG job is already loaded");
                }
                if job_id.trim().is_empty() {
                    return plan_err!("job_id cannot be empty");
                }
                self.dag = Some((job_id, job.prepare()?));
                Ok(Response::Ack)
            }
            Request::StartDag { job_id } => {
                self.dag(&job_id)?.executor.start().await?;
                Ok(Response::Ack)
            }
            Request::RunDagTask { job_id, task } => {
                let receipt = self
                    .dag(&job_id)?
                    .executor
                    .run_task(task, failure_metrics)
                    .await?;
                Ok(Response::DagTask(Box::new(receipt)))
            }
            Request::CommitDagTask { job_id, receipt } => {
                self.dag(&job_id)?.executor.commit(*receipt).await?;
                Ok(Response::Ack)
            }
            Request::FinalizeDag { job_id, stage_id } => {
                let result = self.dag(&job_id)?.finalize(stage_id).await?;
                Ok(Response::DagStage(Box::new(result)))
            }
            Request::CleanupDag { job_id } => {
                self.dag(&job_id)?.executor.cleanup().await?;
                Ok(Response::Ack)
            }
            Request::ReplayDlq {
                options,
                timeout_secs,
                max_attempts,
            } => {
                let config = lease_config(
                    timeout_secs.unwrap_or(60.0),
                    max_attempts.unwrap_or_else(|| LeaseConfig::default().max_attempts),
                )?;
                Ok(Response::Replay(Box::new(options.run(config).await?)))
            }
            #[cfg(feature = "lake")]
            Request::PrepareLanceBackfill {
                dataset,
                stage_output_root,
            } => Ok(Response::BackfillJob(Box::new(
                job::prepare_lance_backfill(&dataset, &stage_output_root).await?,
            ))),
            #[cfg(feature = "lake")]
            Request::LoadLanceBackfillJob { job_id, job } => {
                if self.backfill.is_some() {
                    return plan_err!("A Lance backfill job is already loaded");
                }
                if job_id.trim().is_empty() {
                    return plan_err!("job_id cannot be empty");
                }
                self.backfill = Some((job_id, job));
                Ok(Response::Ack)
            }
            #[cfg(feature = "lake")]
            Request::WriteLanceBackfillUnit {
                job_id,
                job,
                fragment_id,
                attempt_id,
            } => {
                let job = match (job_id, job.as_deref()) {
                    (None, Some(job)) => job,
                    (Some(id), None) => self
                        .backfill
                        .as_ref()
                        .filter(|(loaded, _)| *loaded == id)
                        .map(|(_, job)| job.as_ref())
                        .ok_or_else(|| {
                            plan_datafusion_err!("No Lance backfill loaded for job_id")
                        })?,
                    _ => return plan_err!("Supply exactly one of job or job_id"),
                };
                Ok(Response::BackfillReceipt(Box::new(
                    job::write_lance_backfill_unit(job, fragment_id, attempt_id).await?,
                )))
            }
            #[cfg(feature = "lake")]
            Request::FinalizeLanceBackfill { job, receipts } => {
                Ok(Response::DatasetVersion {
                    dataset_version: job::finalize_lance_backfill(&job, &receipts)
                        .await?,
                })
            }
            Request::Shutdown => Ok(Response::Ack),
        }
    }
}

pub(super) fn run() -> Result<()> {
    // The protocol thread waits on stdin between commands. Keep the Tokio reactor
    // and pooled connection tasks running independently of that blocking read.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let mut server = Server::default();
    let mut output = io::stdout().lock();
    // Read bytes so invalid UTF-8 is a request error and the next line remains usable.
    for line in io::stdin().lock().split(b'\n') {
        let mut failure_metrics = None;
        let (result, code, shutdown) = match serde_json::from_slice::<Request>(&line?) {
            Ok(request) => {
                let shutdown = matches!(request, Request::Shutdown);
                (
                    runtime.block_on(server.handle(request, &mut failure_metrics)),
                    "command_failed",
                    shutdown,
                )
            }
            Err(error) => (
                Err(exec_datafusion_err!("Invalid worker request: {error}")),
                "invalid_request",
                false,
            ),
        };
        let reply = match &result {
            Ok(result) => Reply::Success { ok: true, result },
            Err(error) => Reply::Failure {
                ok: false,
                error: Failure {
                    details: FailureDetails::new(error, code, failure_metrics),
                    message: error.to_string(),
                },
            },
        };
        write_json(&mut output, &reply)?;
        if shutdown {
            break;
        }
    }
    Ok(())
}
