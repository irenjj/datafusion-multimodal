// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::common::{Result, exec_datafusion_err, exec_err};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricValue;
use futures::TryStreamExt;

use crate::codec::DistExtensionRegistry;
use crate::plan::{
    DistCodecs, FileExtensionCodecRegistry, PreparedStage, ProviderUsage, Split,
    SplitMetrics, SplitOutput, StagePlan, bind_split_to_template,
    decode_stage_template_with_codecs,
};
use crate::scheduler::{LeaseToken, LeasedSplitQueue};
use crate::{AttemptArtifact, ParquetSplitSink};

/// A local worker with its own session and runtime by default.
pub struct LocalWorker {
    context: SessionContext,
    codecs: DistCodecs,
}

impl Default for LocalWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalWorker {
    /// Create a worker with its own session and runtime.
    pub fn new() -> Self {
        Self::with_context(SessionContext::new())
    }

    /// Use a caller-configured session and runtime for decoding and execution.
    pub fn with_context(context: SessionContext) -> Self {
        Self {
            context,
            codecs: DistCodecs::default(),
        }
    }

    /// Use the supplied [`DistCodecs`] for stage preparation and split binding.
    pub fn with_codecs(mut self, codecs: DistCodecs) -> Self {
        self.codecs = codecs;
        self
    }

    /// Use the supplied physical extension codecs when preparing stages.
    pub fn with_physical_codecs(
        mut self,
        physical_codecs: DistExtensionRegistry,
    ) -> Self {
        self.codecs.physical = physical_codecs;
        self
    }

    /// Use the supplied file extension codecs when binding splits on this worker.
    pub fn with_extension_codecs(
        mut self,
        extension_codecs: FileExtensionCodecRegistry,
    ) -> Self {
        self.codecs.file_extensions = extension_codecs;
        self
    }

    /// The session used by this worker.
    pub fn context(&self) -> &SessionContext {
        &self.context
    }

    /// Prepare a stage once to execute multiple splits in this worker's context.
    pub fn prepare_stage(&self, stage: &StagePlan) -> Result<PreparedStage> {
        decode_stage_template_with_codecs(stage, &self.context, &self.codecs)
    }

    /// Prepare the stage and execute one split.
    pub async fn execute_split(
        &self,
        stage: &StagePlan,
        split: &Split,
    ) -> Result<SplitOutput> {
        self.prepare_stage(stage)?.execute_split(split).await
    }
}

impl PreparedStage {
    /// Execute one split and write its Parquet attempt without retaining its output.
    ///
    /// # Public Only for Internal Use:
    ///
    /// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
    #[doc(hidden)]
    pub async fn execute_split_to_parquet(
        &self,
        split: &Split,
        sink: &ParquetSplitSink,
        failure_metrics: &mut Option<SplitMetrics>,
    ) -> Result<(AttemptArtifact, SplitMetrics)> {
        let plan = bind_split_to_template(self, split)?;
        let stream = plan.execute(0, Arc::clone(&self.task_ctx))?;
        let mut output_rows = 0_usize;
        let result = sink
            .write_attempt_stream(split, stream, |batch| {
                output_rows =
                    output_rows.checked_add(batch.num_rows()).ok_or_else(|| {
                        exec_datafusion_err!("Split output row count overflow")
                    })?;
                Ok(())
            })
            .await;
        match result {
            Ok(artifact) => Ok((artifact, split_metrics(plan.as_ref(), output_rows)?)),
            Err(error) => {
                *failure_metrics = split_metrics(plan.as_ref(), output_rows).ok();
                Err(error)
            }
        }
    }

    /// Drain the whole single-partition stream before reporting this attempt.
    pub async fn execute_split(&self, split: &Split) -> Result<SplitOutput> {
        let plan = bind_split_to_template(self, split)?;
        self.execute_bound_split(split, plan, None).await
    }

    /// Drain the split and capture available metrics if execution fails.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    ///
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub async fn execute_split_with_failure_metrics(
        &self,
        split: &Split,
        failure_metrics: &mut Option<SplitMetrics>,
    ) -> Result<SplitOutput> {
        let plan = bind_split_to_template(self, split)?;
        self.execute_bound_split(split, plan, Some(failure_metrics))
            .await
    }

    /// Verify a claimed split, start its lease, and drain its single partition.
    /// The caller publishes the output through [`LeasedSplitQueue::commit`].
    pub async fn execute_lease(
        &self,
        queue: &LeasedSplitQueue,
        split: &Split,
        token: &LeaseToken,
    ) -> Result<SplitOutput> {
        if (split.split_id, split.attempt_id) != (token.split_id, token.attempt_id) {
            return exec_err!("Split does not match lease token");
        }
        queue.verify_leased_split(split, token)?;
        let plan = bind_split_to_template(self, split)?;
        queue.validate_plan(plan.as_ref(), &self.codecs.physical)?;
        queue.start(token)?;
        self.execute_bound_split(split, plan, None).await
    }

    async fn execute_bound_split(
        &self,
        split: &Split,
        plan: Arc<dyn ExecutionPlan>,
        failure_metrics: Option<&mut Option<SplitMetrics>>,
    ) -> Result<SplitOutput> {
        let result = plan
            .execute(0, Arc::clone(&self.task_ctx))?
            .try_collect()
            .await;
        let batches: Vec<_> = match result {
            Ok(batches) => batches,
            Err(error) => {
                if let Some(failure_metrics) = failure_metrics {
                    let mut metrics = SplitMetrics::default();
                    if collect_metrics(plan.as_ref(), &mut metrics).is_ok() {
                        *failure_metrics = Some(metrics);
                    }
                }
                return Err(error);
            }
        };
        let metrics = split_metrics(
            plan.as_ref(),
            batches.iter().map(|batch| batch.num_rows()).sum(),
        )?;
        Ok(SplitOutput {
            split_id: split.split_id,
            attempt_id: split.attempt_id,
            batches,
            metrics,
        })
    }
}

fn split_metrics(plan: &dyn ExecutionPlan, output_rows: usize) -> Result<SplitMetrics> {
    let mut metrics = SplitMetrics {
        output_rows,
        ..Default::default()
    };
    collect_metrics(plan, &mut metrics)?;
    Ok(metrics)
}

fn collect_metrics(plan: &dyn ExecutionPlan, output: &mut SplitMetrics) -> Result<()> {
    if let Some(metrics) = plan.metrics() {
        for metric in metrics.iter() {
            let MetricValue::Count { name, count } = metric.value() else {
                continue;
            };
            let total = match name.as_ref() {
                "submitted_prompts" => &mut output.submitted_prompts,
                "input_tokens" => &mut output.input_tokens,
                "output_tokens" => &mut output.output_tokens,
                "llm_requests" => &mut output.llm_requests,
                "llm_retries" => &mut output.llm_retries,
                _ => {
                    let Some((kind, provider)) = name.split_once("::") else {
                        continue;
                    };
                    let field: fn(&mut ProviderUsage) -> &mut usize = match kind {
                        "input_tokens" => |usage| &mut usage.input_tokens,
                        "output_tokens" => |usage| &mut usage.output_tokens,
                        "llm_requests" => |usage| &mut usage.requests,
                        _ => continue,
                    };
                    field(
                        output
                            .llm_usage_by_provider
                            .entry(provider.into())
                            .or_default(),
                    )
                }
            };
            *total = total
                .checked_add(count.value())
                .ok_or_else(|| exec_datafusion_err!("Split {name} count overflow"))?;
        }
        if plan.is::<DataSourceExec>()
            && let Some(MetricValue::PruningMetrics {
                pruning_metrics, ..
            }) = metrics.sum(|metric| {
                matches!(metric.value(), MetricValue::PruningMetrics { name, .. } if name == "row_groups_pruned_statistics")
            })
        {
            output.row_groups_pruned_statistics += pruning_metrics.pruned();
            output.row_groups_matched_statistics += pruning_metrics.matched();
        }
    }
    for child in plan.children() {
        collect_metrics(child.as_ref(), output)?;
    }
    Ok(())
}
