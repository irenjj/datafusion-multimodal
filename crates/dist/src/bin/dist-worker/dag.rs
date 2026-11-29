// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufReader};

use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion_dist::{
    DagExecutor, DagOptions, DagPlan, DagTask, DagTaskReceipt, ShuffleWriteOptions,
    SplitMetrics, StageManifest, plan_dag,
};
use object_store::path::Path;
use serde::{Deserialize, Serialize};

use super::job::{Location, PlanningOptions, codecs, worker_context};
use super::{Arguments, FailureDetails, read_json, write_json};

const SCHEMA: &str = "df-dag-job-v1";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DagJob {
    schema: String,
    output_root: String,
    input_stores: BTreeSet<String>,
    lake: bool,
    dag: DagPlan,
}

impl DagJob {
    async fn plan(options: PlanningOptions, limits: DagOptions) -> Result<Self> {
        let output_root = options
            .output_root
            .as_deref()
            .ok_or_else(|| plan_datafusion_err!("--output-root is required"))?;
        let root = Location::parse(output_root)?.resolve_local()?;
        let mut input_stores = BTreeSet::new();
        let lake = options.lake();
        let plan = options
            .physical_plan(&mut input_stores, Some(limits.workers))
            .await?;
        options.sink.validate_plan(plan.as_ref())?;
        let dag = DagPlan::try_new(&plan_dag(&plan, &codecs()?, limits)?, options.sink)?;
        Ok(Self {
            schema: SCHEMA.into(),
            output_root: root.as_str().into(),
            input_stores,
            lake,
            dag,
        })
    }

    pub(super) fn prepare(self) -> Result<LoadedDag> {
        if self.schema != SCHEMA {
            return plan_err!("Unsupported DAG job schema");
        }
        #[cfg(not(feature = "lake"))]
        if self.lake {
            return plan_err!("This DAG job requires the lake feature");
        }
        self.dag.validate()?;
        let root = Location::parse(&self.output_root)?;
        let ctx = worker_context(
            self.lake,
            &self.input_stores,
            Some(self.dag.workers()),
            Location::store,
        )?;
        let mut origins = self.input_stores;
        root.register_input(&ctx, &mut origins)?;
        let store = root.dag_store(&ctx)?;
        let executor = DagExecutor::try_new(
            self.dag,
            &ctx.task_ctx(),
            store,
            root.store_path()?,
            &codecs()?,
        )?;
        Ok(LoadedDag { executor, root })
    }
}

pub(super) struct LoadedDag {
    pub(super) executor: DagExecutor,
    root: Location,
}

#[derive(Serialize)]
pub(super) struct Finalized {
    stage_id: usize,
    plan_fingerprint: String,
    output_root: String,
    shuffle_manifest_uri: Option<String>,
    parquet_manifest_uri: Option<String>,
    manifest: Option<StageManifest>,
}

impl LoadedDag {
    pub(super) async fn finalize(&self, stage_id: usize) -> Result<Finalized> {
        let result = self.executor.finalize(stage_id).await?;
        let shuffle_path = match &result.shuffle {
            Some(reference) => {
                Some(Path::parse(&reference.path).map_err(object_store::Error::from)?)
            }
            None => None,
        };
        let output = result
            .parquet_path
            .as_ref()
            .or(shuffle_path.as_ref())
            .expect("every DAG stage writes a manifest");
        let output = Path::from_iter(output.parts().take(output.parts().count() - 1));
        let output_root = self.root.child_directory(&output)?.as_str().into();
        let manifest_uri = |path: &Path| {
            self.root
                .child(path)
                .map(|location| location.as_str().to_owned())
        };
        Ok(Finalized {
            stage_id,
            plan_fingerprint: result.plan_fingerprint,
            output_root,
            shuffle_manifest_uri: shuffle_path.as_ref().map(manifest_uri).transpose()?,
            parquet_manifest_uri: result
                .parquet_path
                .as_ref()
                .map(manifest_uri)
                .transpose()?,
            manifest: result.manifest,
        })
    }
}

pub(super) async fn plan_cli(mut args: Arguments) -> Result<()> {
    let output = args.required("--out")?;
    // --lake-table is the generic spelling for the existing Lance binding.
    if let Some(lance) = args.0.remove("--lake-table") {
        args.0
            .entry("--lance-table".into())
            .or_default()
            .extend(lance);
    }
    let planning = args.planning()?;
    let defaults = DagOptions::default();
    let limits = DagOptions {
        workers: args.number("--workers", Some(defaults.workers))?,
        read_concurrency: args
            .number("--read-concurrency", Some(defaults.read_concurrency))?,
        max_attempts: args.number("--max-attempts", Some(defaults.max_attempts))?,
        write: ShuffleWriteOptions {
            buffer_bytes: args
                .number("--buffer-bytes", Some(defaults.write.buffer_bytes))?,
            max_put_bytes: args
                .number("--max-put-bytes", Some(defaults.write.max_put_bytes))?,
            max_segment_bytes: args.number(
                "--max-segment-bytes",
                Some(defaults.write.max_segment_bytes),
            )?,
            ..ShuffleWriteOptions::default()
        },
    };
    args.finish()?;
    if limits.workers == 0 {
        return plan_err!("DAG workers must be positive");
    }
    let job = DagJob::plan(planning, limits).await?;
    write_json(File::create(output)?, &job)
}

pub(super) async fn execute_cli(command: &str, mut args: Arguments) -> Result<()> {
    let path = args.required("--job")?;
    let job: DagJob = read_json(BufReader::new(File::open(path)?))?;
    match command {
        "start-dag" => {
            args.finish()?;
            job.prepare()?.executor.start().await
        }
        "run-dag-task" => {
            let task = DagTask {
                stage_id: args.number("--stage-id", None)?,
                task_id: args.number("--task-id", None)?,
                attempt_id: args.number("--attempt-id", None)?,
            };
            args.finish()?;
            let mut failure_metrics: Option<SplitMetrics> = None;
            let run = async {
                job.prepare()?
                    .executor
                    .run_task(task, &mut failure_metrics)
                    .await
            }
            .await;
            match run {
                Ok(receipt) => write_json(io::stdout().lock(), &receipt),
                Err(error) => {
                    if std::env::var("DF_DIST_REPORT_ATTEMPT_FAILURE").as_deref()
                        == Ok("1")
                    {
                        let details = FailureDetails::new(
                            &error,
                            "command_failed",
                            failure_metrics,
                        );
                        write_json(
                            io::stdout().lock(),
                            &serde_json::json!({ "error": details }),
                        )?;
                    }
                    Err(error)
                }
            }
        }
        "commit-dag-task" => {
            let receipt = args.flag("--receipt")?;
            args.finish()?;
            let receipt: DagTaskReceipt = match receipt.as_deref() {
                Some(path) if path != "-" => {
                    read_json(BufReader::new(File::open(path)?))?
                }
                _ => read_json(io::stdin().lock())?,
            };
            job.prepare()?.executor.commit(receipt).await
        }
        "finalize-dag" => {
            let stage_id = args.number("--stage-id", None)?;
            args.finish()?;
            write_json(
                io::stdout().lock(),
                &job.prepare()?.finalize(stage_id).await?,
            )
        }
        "cleanup-dag" => {
            args.finish()?;
            job.prepare()?.executor.cleanup().await
        }
        _ => unreachable!("DAG command dispatch is handled by the caller"),
    }
}
