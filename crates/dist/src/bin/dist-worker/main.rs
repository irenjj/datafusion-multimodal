// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use datafusion::arrow::json::writer::{LineDelimited, WriterBuilder};
use datafusion::common::{
    DataFusionError, Result, exec_datafusion_err, plan_datafusion_err, plan_err,
};
use datafusion::prelude::SessionContext;
use datafusion_dist::{
    AttemptArtifact, InputDialect, LeaseConfig, ParquetSplitSink, PreparedStage,
    SinkOptions, Split, SplitMetrics, gc_stage,
};
use futures::TryStreamExt;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

mod business_udf;
mod dag;
mod job;
mod local;
mod replay;
#[cfg(feature = "lake")]
mod semantic;
mod serve;

use job::{PlanningOptions, StageJob};

const USAGE: &str = "\
dist-worker plan --sql SQL --out JOB [--table name=path] [--stage-table name=PATH] [--stage-dlq-table name=PATH] [--row-key COLUMN] [--output-root PATH]
dist-worker plan-dag --sql SQL --out JOB --output-root PATH [--table name=PATH] [--stage-table name=PATH] [--workers N] [--read-concurrency N] [--max-attempts N] [--buffer-bytes N] [--max-put-bytes N] [--max-segment-bytes N]
dist-worker start-dag --job JOB
dist-worker run-dag-task --job JOB --stage-id N --task-id N --attempt-id N
dist-worker commit-dag-task --job JOB [--receipt FILE|-]
dist-worker finalize-dag --job JOB --stage-id N
dist-worker cleanup-dag --job JOB
dist-worker run-split --job JOB --split-id N --attempt-id N [--output-root PATH]
dist-worker commit-split --job JOB [--artifact FILE|-] [--output-root PATH]
dist-worker finalize-stage --job JOB [--output-root PATH]
dist-worker query-stage --output-root PATH --sql SQL
dist-worker gc-stage --output-root PATH [--dry-run]
dist-worker replay-dlq --base-output-root BASE --output-root PATH --sql SQL --row-key COLUMN [--table name=path | --stage-table name=PATH] [--execution-mode local|actor|task] [--batch-size N] [--pool-size N] [--ray-address ADDRESS] [--secrets-stdin] [--max-rpm N] [--max-tpm N] [--adaptive-concurrency] [--adaptive-cooldown SECONDS] [--adaptive-increase-every N]
dist-worker serve
dist-worker run-local --sql SQL --table name=path --output-root PATH [--row-key COLUMN] [--timeout-secs N] [--max-attempts N]
SQL commands also accept --input-dialect ansi|spark|starrocks (default: ansi)";

fn usage() -> String {
    let usage = USAGE.to_owned();
    #[cfg(feature = "lake")]
    let usage = usage
        + "\nplan, plan-dag and run-local also accept repeatable --lance-table name=PATH_OR_URI and --paimon-table name=PATH_OR_URI"
        + "\ndist-worker backfill-lance --dataset PATH_OR_URI --stage-output-root ROOT"
        + "\ndist-worker prepare-lance-backfill --dataset PATH_OR_URI --stage-output-root ROOT --out JOB"
        + "\ndist-worker write-lance-backfill-unit --job JOB --fragment-id N --attempt-id N"
        + "\ndist-worker finalize-lance-backfill --job JOB [--receipts FILE|-]"
        + "\ndist-worker semantic-search  # reads df-lance-candidate-search-v1 JSON from stdin"
        + "\ndist-worker build-lance-index --dataset PATH_OR_URI --column COL --kind vector|fts [--num-partitions N] [--metric l2|cosine|dot] [--name NAME]";
    usage
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttemptReceipt {
    artifact: AttemptArtifact,
    metrics: SplitMetrics,
}

#[derive(Serialize)]
struct FailureDetails {
    code: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<SplitMetrics>,
}

impl FailureDetails {
    fn new(
        error: &DataFusionError,
        fallback: &'static str,
        metrics: Option<SplitMetrics>,
    ) -> Self {
        // OnError::Raise exposes the LLM backend error as an execution message.
        #[cfg(feature = "business-udf")]
        if let Some(code) = datafusion_dist::business_udf::worker_error_code(error) {
            return Self { code, metrics };
        }
        let code = match error.find_root() {
            DataFusionError::Execution(message)
                if message.starts_with("llm backend failed: rate limited: ") =>
            {
                "RATE_LIMITED"
            }
            _ => fallback,
        };
        Self { code, metrics }
    }
}

async fn run_attempt(
    stage: &PreparedStage,
    sink: &ParquetSplitSink,
    split: &Split,
    failure_metrics: &mut Option<SplitMetrics>,
) -> Result<AttemptReceipt> {
    let output = stage
        .execute_split_with_failure_metrics(split, failure_metrics)
        .await?;
    match sink.write_attempt(split, &output.batches).await {
        Ok(artifact) => Ok(AttemptReceipt {
            artifact,
            metrics: output.metrics,
        }),
        Err(error) => {
            *failure_metrics = Some(output.metrics);
            Err(error)
        }
    }
}

fn main() -> ExitCode {
    let mut argv = std::env::args().skip(1);
    let command = argv.next();
    if matches!(command.as_deref(), None | Some("--help" | "-h")) {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let args = Arguments::parse(argv);
    let result = match command.as_deref().unwrap() {
        "serve" => args.and_then(Arguments::finish).and_then(|()| serve::run()),
        command => run(command, args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn run(command: &str, args: Result<Arguments>) -> Result<()> {
    let mut args = args?;
    match command {
        "plan" => {
            let file = args.required("--out")?;
            let options = args.planning()?;
            args.finish()?;
            let job = StageJob::plan(options).await?;
            write_json(File::create(file)?, &job)
        }
        "plan-dag" => dag::plan_cli(args).await,
        "start-dag" | "run-dag-task" | "commit-dag-task" | "finalize-dag"
        | "cleanup-dag" => dag::execute_cli(command, args).await,
        "run-split" => {
            let path = args.required("--job")?;
            let root = args.flag("--output-root")?;
            let split_id = args.number("--split-id", None)?;
            let attempt_id = args.number("--attempt-id", None)?;
            args.finish()?;
            let job = read_job(&path)?;
            let split = job.split(split_id, attempt_id)?;
            let sink = job.sink(root.as_deref())?;
            let stage = job.worker()?.prepare_stage(job.stage())?;
            let mut failure_metrics = None;
            match run_attempt(&stage, &sink, &split, &mut failure_metrics).await {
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
        "commit-split" => {
            let path = args.required("--job")?;
            let root = args.flag("--output-root")?;
            let artifact = args.flag("--artifact")?;
            args.finish()?;
            let job = read_job(&path)?;
            let receipt: AttemptReceipt = match artifact.as_deref() {
                Some(file) if file != "-" => {
                    read_json(BufReader::new(File::open(file)?))?
                }
                _ => read_json(io::stdin().lock())?,
            };
            let split =
                job.split(receipt.artifact.split_id, receipt.artifact.attempt_id)?;
            job.sink(root.as_deref())?
                .commit_split_with_metrics(&split, receipt.artifact, receipt.metrics)
                .await
        }
        "finalize-stage" => {
            let path = args.required("--job")?;
            let root = args.flag("--output-root")?;
            args.finish()?;
            let job = read_job(&path)?;
            let manifest = job
                .sink(root.as_deref())?
                .finalize_stage(&job.splits)
                .await?;
            write_json(io::stdout().lock(), &manifest)
        }
        "query-stage" => {
            let root = args.required("--output-root")?;
            let sql = args.required("--sql")?;
            let input_dialect = args.input_dialect()?;
            args.finish()?;
            let mut stream = job::query_stage(&root, &sql, input_dialect)
                .await?
                .execute_stream()
                .await?;
            let mut writer = WriterBuilder::new()
                .with_explicit_nulls(true)
                .build::<_, LineDelimited>(io::stdout().lock());
            while let Some(batch) = stream.try_next().await? {
                writer.write(&batch)?;
            }
            writer.finish()?;
            writer.into_inner().flush()?;
            Ok(())
        }
        "gc-stage" => {
            let root = args.required("--output-root")?;
            let dry_run = args.switch("--dry-run")?;
            args.finish()?;
            let location = job::Location::parse(&root)?;
            let ctx = SessionContext::new();
            location.register_input(&ctx, &mut BTreeSet::new())?;
            let store = ctx.runtime_env().object_store(&location.store_url()?)?;
            let report = gc_stage(store, &location.store_path()?, dry_run).await?;
            write_json(io::stdout().lock(), &report)
        }
        #[cfg(feature = "lake")]
        "semantic-search" => {
            args.finish()?;
            semantic::run().await
        }
        #[cfg(feature = "lake")]
        "backfill-lance" => {
            let dataset = args.required("--dataset")?;
            let root = args.required("--stage-output-root")?;
            args.finish()?;
            let version = job::backfill_lance(&dataset, &root).await?;
            write_json(
                io::stdout().lock(),
                &serde_json::json!({"dataset_version": version}),
            )
        }
        #[cfg(feature = "lake")]
        "prepare-lance-backfill" => {
            let dataset = args.required("--dataset")?;
            let root = args.required("--stage-output-root")?;
            let path = args.required("--out")?;
            args.finish()?;
            let job = job::prepare_lance_backfill(&dataset, &root).await?;
            write_json(File::create(path)?, &job)
        }
        #[cfg(feature = "lake")]
        "write-lance-backfill-unit" => {
            let path = args.required("--job")?;
            let fragment = args.number("--fragment-id", None)?;
            let attempt = args.number("--attempt-id", None)?;
            args.finish()?;
            let job = read_json(BufReader::new(File::open(path)?))?;
            let receipt = job::write_lance_backfill_unit(&job, fragment, attempt).await?;
            write_json(io::stdout().lock(), &receipt)
        }
        #[cfg(feature = "lake")]
        "finalize-lance-backfill" => {
            let path = args.required("--job")?;
            let receipts = args.flag("--receipts")?;
            args.finish()?;
            let job = read_json(BufReader::new(File::open(path)?))?;
            let receipts: Vec<_> = match receipts.as_deref() {
                Some(path) if path != "-" => {
                    read_json(BufReader::new(File::open(path)?))?
                }
                _ => read_json(io::stdin().lock())?,
            };
            let version = job::finalize_lance_backfill(&job, &receipts).await?;
            write_json(
                io::stdout().lock(),
                &serde_json::json!({"dataset_version": version}),
            )
        }
        #[cfg(feature = "lake")]
        "build-lance-index" => {
            use datafusion_dist::LanceIndexKind;

            let dataset = args.required("--dataset")?;
            let column = args.required("--column")?;
            let kind = args.required("--kind")?;
            let num_partitions = args.flag("--num-partitions")?;
            let metric = args.flag("--metric")?;
            let name = args.flag("--name")?;
            args.finish()?;
            if column.trim().is_empty() {
                return plan_err!("--column cannot be empty");
            }
            if name.as_ref().is_some_and(|name| {
                name.trim().is_empty() || name.starts_with("__lance_")
            }) {
                return plan_err!("Invalid --name for a Lance index");
            }
            let kind = match kind.as_str() {
                "vector" => {
                    let metric = metric.as_deref().unwrap_or("l2");
                    if !matches!(metric, "l2" | "cosine" | "dot") {
                        return plan_err!("--metric must be l2, cosine, or dot");
                    }
                    let num_partitions = num_partitions
                        .as_deref()
                        .unwrap_or("1")
                        .parse::<u32>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            plan_datafusion_err!(
                                "--num-partitions must be a positive u32"
                            )
                        })?;
                    LanceIndexKind::Vector {
                        num_partitions,
                        metric,
                    }
                }
                "fts" if metric.is_none() && num_partitions.is_none() => {
                    LanceIndexKind::Fts
                }
                "fts" => {
                    return plan_err!(
                        "--metric and --num-partitions apply only to vector indexes"
                    );
                }
                _ => return plan_err!("--kind must be vector or fts"),
            };
            let (version, name) =
                job::build_lance_index(&dataset, &column, kind, name.as_deref()).await?;
            write_json(
                io::stdout().lock(),
                &serde_json::json!({"dataset_version": version, "index_name": name}),
            )
        }
        #[cfg(not(feature = "lake"))]
        "semantic-search"
        | "backfill-lance"
        | "prepare-lance-backfill"
        | "write-lance-backfill-unit"
        | "finalize-lance-backfill"
        | "build-lance-index" => {
            plan_err!("{command} requires the lake feature")
        }
        "run-local" => {
            let options = args.planning()?;
            if options.output_root.is_none() {
                return plan_err!("--output-root is required");
            }
            let config = LeaseConfig {
                lease_ttl: Duration::from_secs(args.number("--timeout-secs", Some(30))?),
                max_attempts: args.number(
                    "--max-attempts",
                    Some(LeaseConfig::default().max_attempts),
                )?,
                ..Default::default()
            };
            args.finish()?;
            config.validate()?;
            let job = StageJob::plan(options).await?;
            let manifest = local::run_with_timeout(&job, config).await?;
            write_json(io::stdout().lock(), &manifest)
        }
        "replay-dlq" => replay::cli(args).await,
        "plan-replay-dlq" => {
            let file = args.required("--out")?;
            let options = replay::ReplayOptions::from_args(&mut args)?;
            args.finish()?;
            let planned = match options.prepare().await? {
                replay::Preparation::Complete(result) => {
                    replay::PlannedReplay::Complete { result }
                }
                replay::Preparation::Pending(pending) => {
                    write_json(File::create(file)?, &pending.job)?;
                    replay::PlannedReplay::Pending {
                        attempt_id: pending.attempt_id,
                    }
                }
            };
            write_json(io::stdout().lock(), &planned)
        }
        "finalize-replay-dlq" => {
            let attempt_id = args.number("--attempt-id", None)?;
            let options = replay::ReplayOptions::from_args(&mut args)?;
            args.finish()?;
            write_json(io::stdout().lock(), &options.finalize(attempt_id).await?)
        }
        _ => plan_err!("Unknown command '{command}'.\n{}", usage()),
    }
}

fn read_job(path: &str) -> Result<StageJob> {
    let job: StageJob = read_json(BufReader::new(File::open(path)?))?;
    job.validate()?;
    Ok(job)
}

fn read_json<T: DeserializeOwned>(reader: impl Read) -> Result<T> {
    serde_json::from_reader(reader)
        .map_err(|error| exec_datafusion_err!("Invalid worker JSON: {error}"))
}

fn write_json(mut writer: impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| exec_datafusion_err!("Cannot write worker JSON: {error}"))?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

#[derive(Default)]
struct Arguments(BTreeMap<String, Vec<String>>);

impl Arguments {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut parsed = Self::default();
        while let Some(key) = args.next() {
            if !key.starts_with("--") {
                return plan_err!("Expected a flag beginning with --");
            }
            if matches!(
                key.as_str(),
                "--secrets-stdin" | "--dry-run" | "--adaptive-concurrency"
            ) {
                parsed.0.entry(key).or_default().push(String::new());
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| plan_datafusion_err!("{key} needs a value"))?;
            if value.starts_with("--") && key != "--sql" {
                return plan_err!("{key} needs a value");
            }
            let name = if key == "--df.split_row_key" {
                "--row-key".into()
            } else {
                key
            };
            parsed.0.entry(name).or_default().push(value);
        }
        Ok(parsed)
    }

    fn flag(&mut self, key: &str) -> Result<Option<String>> {
        match self.0.remove(key) {
            None => Ok(None),
            Some(mut values) if values.len() == 1 => Ok(values.pop()),
            Some(_) => plan_err!("{key} may be supplied only once"),
        }
    }

    fn required(&mut self, key: &str) -> Result<String> {
        self.flag(key)?
            .ok_or_else(|| plan_datafusion_err!("{key} is required"))
    }

    fn switch(&mut self, key: &str) -> Result<bool> {
        Ok(self.flag(key)?.is_some())
    }

    fn number<T: FromStr>(&mut self, key: &str, default: Option<T>) -> Result<T> {
        match self.flag(key)? {
            Some(value) => value
                .parse()
                .map_err(|_| plan_datafusion_err!("Invalid number for {key}")),
            None => default.ok_or_else(|| plan_datafusion_err!("{key} is required")),
        }
    }

    fn input_dialect(&mut self) -> Result<InputDialect> {
        self.flag("--input-dialect")?
            .map_or(Ok(InputDialect::default()), |value| value.parse())
    }

    fn planning(&mut self) -> Result<PlanningOptions> {
        let sql = self.required("--sql")?;
        let tables = self.0.remove("--table").unwrap_or_default();
        let stage_tables = self.0.remove("--stage-table").unwrap_or_default();
        let stage_dlq_tables = self.0.remove("--stage-dlq-table").unwrap_or_default();
        let lance_tables = self.0.remove("--lance-table").unwrap_or_default();
        let paimon_tables = self.0.remove("--paimon-table").unwrap_or_default();
        #[cfg(not(feature = "lake"))]
        if !lance_tables.is_empty() {
            return plan_err!("--lance-table requires the lake feature");
        }
        #[cfg(not(feature = "lake"))]
        if !paimon_tables.is_empty() {
            return plan_err!("--paimon-table requires the lake feature");
        }
        Ok(PlanningOptions {
            sql,
            input_dialect: self.input_dialect()?,
            tables,
            stage_tables,
            stage_dlq_tables,
            #[cfg(feature = "lake")]
            lance_tables,
            #[cfg(feature = "lake")]
            paimon_tables,
            sink: SinkOptions {
                row_key: self.flag("--row-key")?,
            },
            output_root: self.flag("--output-root")?,
        })
    }

    fn finish(self) -> Result<()> {
        if let Some(key) = self.0.keys().next() {
            return plan_err!("Unknown flag {key}");
        }
        Ok(())
    }
}
