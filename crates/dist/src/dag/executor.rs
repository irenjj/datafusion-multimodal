// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{
    Result, exec_datafusion_err, exec_err, plan_datafusion_err, plan_err,
};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning,
    stream::RecordBatchStreamAdapter,
};
use datafusion_proto::physical_plan::{
    DefaultPhysicalExtensionCodec, PhysicalPlanDecodeContext,
    PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::PhysicalPlanNode;
use futures::{TryStreamExt, stream};
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use serde::{Deserialize, Serialize};
use tokio::sync::OnceCell;

use crate::fingerprint::split_fingerprint;
use crate::shuffle::{
    ConsolidatedShuffleSink, ShuffleManifestRef, ShufflePartitioning,
    ShuffleSplitCheckpoint, ShuffleStageCoordinator, ShuffleStageReader, leaf_properties,
};
use crate::sink::{
    MANIFEST_FILE, checksum, json_bytes, put_create, read_json, write_immutable,
};
use crate::{
    AttemptArtifact, DistCodecs, DistExtensionRegistry, DistPhysicalCodec,
    ParquetSplitSink, SinkOptions, Split, SplitMetrics, StageManifest,
};

use super::cleanup::retire_shuffle;
use super::input::{DagInput, DagInputCodec, InputMode};
use super::metrics::task_metrics;
use super::proto::DagProtoConverter;
use super::wire::{
    ShuffleMapping, WireInput, WireStage, decode_partitioning, decode_proto,
};
use super::{DagOptions, DagPlan, StageId};

pub(super) const SHUFFLE_MANIFEST: &str = "SHUFFLE_MANIFEST.json";

/// Coordinates transportable tasks against a single job's immutable stage roots.
/// Construct a separate executor in each worker process with the same plan and store.
///
/// # Public Only for Internal Use:
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct DagExecutor {
    ctx: Arc<TaskContext>,
    registry: DistExtensionRegistry,
    output_root: Path,
    store: Arc<dyn ObjectStore>,
    fingerprint: String,
    root_stage: usize,
    stages: Vec<PreparedDagStage>,
    options: DagOptions,
    sink_options: SinkOptions,
    started: OnceCell<()>,
}

#[derive(Debug)]
struct PreparedDagStage {
    wire: WireStage,
    schema: SchemaRef,
    partitioning: Partitioning,
    ordering: Option<LexOrdering>,
    shuffle: Option<ConsolidatedShuffleSink>,
    parquet: Option<ParquetSplitSink>,
    reader: OnceCell<ShuffleStageReader>,
}

/// Stage and partition coordinates for an independently executed DAG attempt.
/// Each input leaf resolves these coordinates using its own source stage and mapping.
///
/// # Public Only for Internal Use:
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct DagTask {
    /// ID of the stage whose physical template will execute.
    pub stage_id: usize,
    /// Physical output partition of that template.
    pub task_id: usize,
    /// Zero-based execution attempt within the task's fixed budget.
    pub attempt_id: u32,
}

/// Attempt evidence. The coordinator must elect a winner before publication.
///
/// # Public Only for Internal Use:
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct DagTaskReceipt {
    job_fingerprint: String,
    stage_id: usize,
    artifact: DagArtifact,
    metrics: SplitMetrics,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct DagArtifact {
    split_id: u64,
    attempt_id: u32,
    shuffle: Option<ShuffleSplitCheckpoint>,
    parquet: Option<AttemptArtifact>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Publication {
    job_fingerprint: String,
    shuffle: Option<ShuffleManifestRef>,
}

/// Committed paths and optional standard Parquet manifest for one DAG stage.
///
/// # Public Only for Internal Use:
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct DagStageResult {
    /// Physical plan fingerprint of the publishing stage.
    pub plan_fingerprint: String,
    /// Immutable shuffle publication when the stage feeds downstream tasks.
    pub shuffle: Option<ShuffleManifestRef>,
    /// Store-relative standard Parquet manifest path when this is a checkpoint boundary.
    pub parquet_path: Option<Path>,
    /// Standard Parquet inventory, including any DLQ entries.
    pub manifest: Option<StageManifest>,
}

impl DagExecutor {
    /// Prepare worker context and sinks. Store connections and credentials are process-local.
    pub fn try_new(
        plan: DagPlan,
        ctx: &TaskContext,
        store: Arc<dyn ObjectStore>,
        output_root: Path,
        codecs: &DistCodecs,
    ) -> Result<Self> {
        plan.validate()?;
        let ctx = isolated_context(ctx);
        let registry = with_dag_codecs(codecs.physical.clone())?;
        let fingerprint = checksum(&json_bytes(&(output_root.as_ref(), &plan))?);
        let options: DagOptions = plan.options.into();
        let mut stages = Vec::with_capacity(plan.stages.len());
        let default_codec = DefaultPhysicalExtensionCodec {};
        let decode_ctx = PhysicalPlanDecodeContext::new(&ctx, &default_codec);
        for wire in plan.stages {
            let schema = wire.schema()?;
            let partitioning = wire.write_partitioning.decode(&decode_ctx, &schema)?;
            let ordering = wire.ordering(&decode_ctx, &schema)?;
            let workspace = stage_workspace(&output_root, wire.stage_id);
            let shuffle = (wire.stage_id != plan.root_stage)
                .then(|| {
                    ConsolidatedShuffleSink::try_new(
                        Arc::clone(&store),
                        workspace.clone().join("shuffle"),
                        Arc::clone(&schema),
                        partitioning.clone(),
                        options.write,
                    )
                })
                .transpose()?;
            let parquet = (!wire.retryable || wire.stage_id == plan.root_stage)
                .then(|| {
                    ParquetSplitSink::try_new(
                        Arc::clone(&store),
                        if wire.stage_id == plan.root_stage {
                            &output_root
                        } else {
                            &workspace
                        },
                        &wire.parquet_plan(Arc::clone(&schema)),
                        &plan.sink,
                    )
                })
                .transpose()?;
            stages.push(PreparedDagStage {
                wire,
                schema,
                partitioning,
                ordering,
                shuffle,
                parquet,
                reader: OnceCell::new(),
            });
        }
        Ok(Self {
            ctx,
            registry,
            output_root,
            store,
            fingerprint,
            root_stage: plan.root_stage,
            stages,
            options,
            sink_options: plan.sink,
            started: OnceCell::new(),
        })
    }

    /// Reserve a fresh output root. An existing run, including a partial run, is never restarted.
    pub async fn start(&self) -> Result<()> {
        let marker = self.marker();
        if self
            .store
            .list(Some(&self.output_root))
            .try_next()
            .await?
            .is_some()
            || !put_create(self.store.as_ref(), &marker, self.fingerprint.clone()).await?
        {
            return exec_err!(
                "DAG output root was already used or is nonempty: {}",
                self.output_root
            );
        }
        Ok(())
    }

    /// Run one stage task and write attempt artifacts.
    ///
    /// A non-retryable task claims a durable, create-only execution marker before
    /// polling its physical stream. Even another process with the same attempt ID
    /// cannot repeat its inference calls.
    pub async fn run_task(
        &self,
        task: DagTask,
        failure_metrics: &mut Option<SplitMetrics>,
    ) -> Result<DagTaskReceipt> {
        self.require_started().await?;
        let (stage, split) = self.task(task)?;
        if read_json::<Publication>(
            self.store.as_ref(),
            &self.publication_path(task.stage_id),
        )
        .await?
        .is_some()
        {
            return exec_err!("DAG stage {} is already published", task.stage_id);
        }
        let plan = self.bind(stage).await?;
        if stage.parquet.is_some() {
            self.sink_options.validate_plan(plan.as_ref())?;
        }
        if !stage.wire.retryable {
            let path = stage_workspace(&self.output_root, task.stage_id)
                .join(format!("effect-{:016x}.started", task.task_id));
            if !put_create(self.store.as_ref(), &path, self.fingerprint.clone()).await? {
                return exec_err!(
                    "Non-retryable DAG task {}:{} was already started",
                    task.stage_id,
                    task.task_id
                );
            }
        }

        match self.write_attempt(stage, task, &split, &plan).await {
            Ok(receipt) => Ok(receipt),
            Err(error) => {
                *failure_metrics = task_metrics(&plan, 0).ok();
                Err(error)
            }
        }
    }

    async fn write_attempt(
        &self,
        stage: &PreparedDagStage,
        task: DagTask,
        split: &Split,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<DagTaskReceipt> {
        let mut stream = plan.execute(task.task_id, Arc::clone(&self.ctx))?;
        let mut output_rows = 0;
        let mut parquet = None;
        if let Some(sink) = &stage.parquet {
            let batches: Vec<_> = stream.try_collect().await?;
            output_rows = batches.iter().map(|batch| batch.num_rows()).sum();
            parquet = Some(sink.write_attempt(split, &batches).await?);
            // DLQ routing unwraps envelopes and removes failed rows. Downstream
            // SQL reads the original batches, including any envelopes it uses.
            stream = Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&stage.schema),
                stream::iter(batches.into_iter().map(Ok)),
            ));
        }
        let mut shuffle = None;
        if let Some(sink) = &stage.shuffle {
            let checkpoint = sink
                .write_partition(
                    split.split_id,
                    split.attempt_id,
                    task.task_id,
                    stage.wire.task_count,
                    stream,
                )
                .await?;
            output_rows = checkpoint
                .partitions
                .iter()
                .try_fold(0_usize, |sum, range| {
                    sum.checked_add(usize::try_from(range.rows).ok()?)
                })
                .ok_or_else(|| exec_datafusion_err!("DAG output row count overflow"))?;
            shuffle = Some(checkpoint);
        }
        Ok(DagTaskReceipt {
            job_fingerprint: self.fingerprint.clone(),
            stage_id: task.stage_id,
            artifact: DagArtifact {
                split_id: split.split_id,
                attempt_id: split.attempt_id,
                shuffle,
                parquet,
            },
            metrics: task_metrics(plan, output_rows)?,
        })
    }

    /// Elect a task receipt supplied by the coordinator. Exact receipt replay is idempotent.
    pub async fn commit(&self, receipt: DagTaskReceipt) -> Result<()> {
        self.require_started().await?;
        let task = DagTask {
            stage_id: receipt.stage_id,
            task_id: usize::try_from(receipt.artifact.split_id)
                .map_err(|_| plan_datafusion_err!("Invalid DAG receipt task ID"))?,
            attempt_id: receipt.artifact.attempt_id,
        };
        let (stage, split) = self.task(task)?;
        let DagArtifact {
            shuffle, parquet, ..
        } = receipt.artifact;
        if receipt.job_fingerprint != self.fingerprint
            || shuffle.is_some() != stage.shuffle.is_some()
            || parquet.is_some() != stage.parquet.is_some()
            || shuffle.as_ref().is_some_and(|checkpoint| {
                (checkpoint.split_id, checkpoint.attempt_id)
                    != (split.split_id, split.attempt_id)
            })
        {
            return plan_err!("DAG receipt does not match its stage, task, or job");
        }
        if let Some((sink, artifact)) = stage.parquet.as_ref().zip(parquet) {
            sink.commit_split_with_metrics(&split, artifact, receipt.metrics)
                .await?;
        }
        if let Some(checkpoint) = shuffle {
            // Publication verifies the bytes of every accepted shuffle object.
            self.put_json(
                &self.checkpoint_path(task.stage_id, split.split_id),
                &checkpoint,
            )
            .await?;
        }
        Ok(())
    }

    /// Publish a completed stage and unlock its downstream dependencies.
    pub async fn finalize(&self, stage_id: usize) -> Result<DagStageResult> {
        self.require_started().await?;
        let stage = self.stage(stage_id)?;
        for input in &stage.wire.inputs {
            self.publication(input.source()).await?;
        }

        let mut manifest = None;
        if let Some(sink) = &stage.parquet {
            let splits: Vec<_> = (0..stage.wire.task_count as u64)
                .map(|id| stage.split(id, 0))
                .collect();
            manifest = Some(sink.finalize_stage(&splits).await?);
        }

        let mut shuffle = None;
        if stage.shuffle.is_some() {
            let mut coordinator = self.coordinator(stage)?;
            for id in 0..stage.wire.task_count as u64 {
                let path = self.checkpoint_path(stage_id, id);
                let checkpoint: ShuffleSplitCheckpoint =
                    read_json(self.store.as_ref(), &path)
                        .await?
                        .ok_or_else(|| {
                            exec_datafusion_err!(
                                "DAG stage {stage_id} task {id} is not committed"
                            )
                        })?;
                if checkpoint.split_id != id || !coordinator.submit(checkpoint).await? {
                    return exec_err!(
                        "Invalid winning checkpoint for DAG stage {stage_id} task {id}"
                    );
                }
            }
            shuffle = Some(coordinator.publish().await?);
        }
        self.put_json(
            &self.publication_path(stage_id),
            &Publication {
                job_fingerprint: self.fingerprint.clone(),
                shuffle: shuffle.clone(),
            },
        )
        .await?;
        Ok(DagStageResult {
            plan_fingerprint: stage.wire.plan_fingerprint.clone(),
            shuffle,
            parquet_path: stage
                .parquet
                .as_ref()
                .map(|_| self.parquet_path(stage_id, stage)),
            manifest,
        })
    }

    /// Run the shared shuffle GC on intermediate pure exchanges after final publication.
    pub async fn cleanup(&self) -> Result<()> {
        self.require_started().await?;
        self.publication(self.root_stage).await?;
        let final_stage = self.stage(self.root_stage)?;
        let path = self.parquet_path(self.root_stage, final_stage);
        crate::manifest_table::load_manifest(
            self.store.as_ref(),
            &path.parent().unwrap(),
        )
        .await?;
        for stage in &self.stages {
            if stage.parquet.is_none() {
                let id = stage.wire.stage_id;
                let root = self.shuffle_root(id);
                let marker = stage_workspace(&self.output_root, id).join("RETIRING.json");
                retire_shuffle(
                    &self.store,
                    &root,
                    &marker,
                    stage.wire.task_count,
                    async || Ok(self.reader(id).await?.clone()),
                    || self.coordinator(stage),
                )
                .await?;
            }
        }
        Ok(())
    }

    fn coordinator(&self, stage: &PreparedDagStage) -> Result<ShuffleStageCoordinator> {
        ShuffleStageCoordinator::try_new(
            Arc::clone(&self.store),
            self.shuffle_root(stage.wire.stage_id),
            stage.wire.plan_fingerprint.clone(),
            Arc::clone(&stage.schema),
            &stage.partitioning,
            0..stage.wire.task_count as u64,
            stage.ordering.as_ref(),
        )
    }

    async fn bind(&self, stage: &PreparedDagStage) -> Result<Arc<dyn ExecutionPlan>> {
        let mut bindings = BTreeMap::new();
        let default_codec = DefaultPhysicalExtensionCodec {};
        let decode_ctx = PhysicalPlanDecodeContext::new(&self.ctx, &default_codec);
        for input in &stage.wire.inputs {
            let source = input.source();
            let upstream = self.stage(source)?;
            let reader = self.reader(source).await?;
            let (mode, partitioning, ordering) = match input {
                WireInput::Broadcast { .. } => (
                    InputMode::Broadcast,
                    Partitioning::UnknownPartitioning(1),
                    None,
                ),
                WireInput::Shuffle {
                    partition_mapping,
                    partitioning,
                    ..
                } => {
                    let partitioning =
                        decode_partitioning(partitioning, &decode_ctx, &upstream.schema)?;
                    let mode = match partition_mapping {
                        // DataFusion treats even identical unknown partitioning
                        // as unequal. A gather still has exactly one legal bucket.
                        ShuffleMapping::SameBucket
                            if partitioning == upstream.partitioning
                                || matches!(
                                    (&partitioning, &upstream.partitioning),
                                    (
                                        Partitioning::UnknownPartitioning(1),
                                        Partitioning::UnknownPartitioning(1)
                                    )
                                ) =>
                        {
                            InputMode::Buckets
                        }
                        ShuffleMapping::SameTask
                            if upstream.wire.write_partitioning.kind
                                == ShufflePartitioning::Gather
                                && partitioning.partition_count()
                                    == upstream.wire.task_count =>
                        {
                            InputMode::Winners
                        }
                        _ => {
                            return plan_err!(
                                "Invalid DAG partition mapping for input from stage {source}"
                            );
                        }
                    };
                    (mode, partitioning, upstream.ordering.clone())
                }
            };
            let properties =
                leaf_properties(Arc::clone(&upstream.schema), partitioning, ordering);
            let leaf = DagInput::new(StageId(source), mode, properties);
            bindings.insert(StageId(source), leaf.bind(reader, &self.ctx)?);
        }
        let mut registry = self.registry.clone();
        registry.register(Arc::new(DagInputCodec(bindings)))?;
        let plan = decode_template(&stage.wire.plan_bytes, &self.ctx, registry)?;
        if plan.name() != stage.wire.root_operator
            && stage.wire.root_operator != "DagInput"
            || plan.schema() != stage.schema
            || plan.output_partitioning().partition_count() != stage.wire.task_count
        {
            return plan_err!(
                "Decoded plan differs from DAG stage {}",
                stage.wire.stage_id
            );
        }
        self.validate_effects(stage, &plan)?;
        Ok(plan)
    }

    fn validate_effects(
        &self,
        stage: &PreparedDagStage,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<()> {
        use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
        let mut has_effects = false;
        plan.apply(|node| {
            has_effects |= self
                .registry
                .policy_for(node.as_ref())?
                .is_some_and(|policy| !policy.speculation_allowed);
            Ok(TreeNodeRecursion::Continue)
        })?;
        if has_effects == stage.wire.retryable {
            return plan_err!(
                "DAG stage {} has an invalid retry policy",
                stage.wire.stage_id
            );
        }
        Ok(())
    }

    async fn reader(&self, stage_id: usize) -> Result<&ShuffleStageReader> {
        let stage = self.stage(stage_id)?;
        stage
            .reader
            .get_or_try_init(|| async {
                let reference = self
                    .publication(stage_id)
                    .await?
                    .shuffle
                    .filter(|reference| {
                        reference.path
                            == self.shuffle_root(stage_id).join(SHUFFLE_MANIFEST).as_ref()
                    })
                    .ok_or_else(|| {
                        exec_datafusion_err!(
                            "Invalid shuffle publication for DAG stage {stage_id}"
                        )
                    })?;
                let reader = ShuffleStageReader::load(
                    Arc::clone(&self.store),
                    reference,
                    self.options.read_concurrency,
                )
                .await?;
                let manifest = reader.manifest();
                if manifest.upstream_plan_fingerprint != stage.wire.plan_fingerprint
                    || manifest.schema != stage.schema
                    || manifest.partitioning != stage.wire.write_partitioning.kind
                    || manifest.partitions != stage.partitioning.partition_count()
                    || manifest.ordering != stage.wire.write_ordering
                    || manifest.winners.len() != stage.wire.task_count
                    || manifest.winners.iter().enumerate().any(|(index, winner)| {
                        winner.split_id != index as u64
                            || winner.attempt_id >= self.max_attempts(stage)
                    })
                {
                    return exec_err!(
                        "Published shuffle differs from DAG stage {stage_id}"
                    );
                }
                Ok(reader)
            })
            .await
    }

    fn max_attempts(&self, stage: &PreparedDagStage) -> u32 {
        if stage.wire.retryable {
            self.options.max_attempts
        } else {
            1
        }
    }

    fn stage(&self, id: usize) -> Result<&PreparedDagStage> {
        self.stages
            .get(id)
            .ok_or_else(|| plan_datafusion_err!("Unknown DAG stage {id}"))
    }

    fn task(&self, task: DagTask) -> Result<(&PreparedDagStage, Split)> {
        let stage = self.stage(task.stage_id)?;
        if task.task_id >= stage.wire.task_count
            || task.attempt_id >= self.max_attempts(stage)
        {
            return plan_err!(
                "Unknown DAG task or attempt {}:{}:{}",
                task.stage_id,
                task.task_id,
                task.attempt_id
            );
        }
        Ok((stage, stage.split(task.task_id as u64, task.attempt_id)))
    }

    fn marker(&self) -> Path {
        self.output_root.clone().join("_dag").join("RUN")
    }

    fn publication_path(&self, id: usize) -> Path {
        stage_workspace(&self.output_root, id).join("PUBLISHED.json")
    }

    fn checkpoint_path(&self, id: usize, split_id: u64) -> Path {
        stage_workspace(&self.output_root, id)
            .join("commits")
            .join(format!("{split_id:016x}.json"))
    }

    fn shuffle_root(&self, id: usize) -> Path {
        stage_workspace(&self.output_root, id).join("shuffle")
    }

    fn parquet_path(&self, id: usize, stage: &PreparedDagStage) -> Path {
        let root = if id == self.root_stage {
            self.output_root.clone()
        } else {
            stage_workspace(&self.output_root, id)
        };
        root.join("stages")
            .join(stage.wire.plan_fingerprint.as_str())
            .join(MANIFEST_FILE)
    }

    async fn publication(&self, id: usize) -> Result<Publication> {
        let publication: Publication =
            read_json(self.store.as_ref(), &self.publication_path(id))
                .await?
                .ok_or_else(|| exec_datafusion_err!("DAG stage {id} is not published"))?;
        if publication.job_fingerprint != self.fingerprint {
            return exec_err!("DAG stage {id} publication is for a different job");
        }
        Ok(publication)
    }

    async fn put_json(&self, path: &Path, document: &impl Serialize) -> Result<()> {
        let bytes = json_bytes(document)?;
        let digest = checksum(&bytes);
        write_immutable(self.store.as_ref(), path, bytes, &digest).await
    }

    async fn require_started(&self) -> Result<()> {
        self.started
            .get_or_try_init(|| async {
                let marker = self.store.get(&self.marker()).await?.bytes().await?;
                if marker.as_ref() != self.fingerprint.as_bytes() {
                    return exec_err!("DAG output root belongs to a different job");
                }
                Ok(())
            })
            .await
            .map(|_| ())
    }
}

impl PreparedDagStage {
    fn split(&self, split_id: u64, attempt_id: u32) -> Split {
        let file_proto = split_id.to_le_bytes().to_vec();
        Split {
            split_id,
            attempt_id,
            fingerprint: split_fingerprint(&self.wire.plan_fingerprint, &file_proto),
            file_proto,
        }
    }
}

fn stage_workspace(root: &Path, id: usize) -> Path {
    root.clone().join("_dag").join(format!("stage-{id:016x}"))
}

pub(super) fn with_dag_codecs(
    registry: DistExtensionRegistry,
) -> Result<DistExtensionRegistry> {
    #[cfg(feature = "lake")]
    let registry = {
        let mut registry = registry;
        registry.register(Arc::new(super::lake::DagLakeScanCodec))?;
        registry
    };
    Ok(registry)
}

pub(super) fn decode_template(
    bytes: &[u8],
    ctx: &TaskContext,
    registry: DistExtensionRegistry,
) -> Result<Arc<dyn ExecutionPlan>> {
    let proto = decode_proto::<PhysicalPlanNode>(bytes, "physical template")?;
    let codec = DistPhysicalCodec::new(registry);
    DagProtoConverter
        .proto_to_execution_plan(&proto, &PhysicalPlanDecodeContext::new(ctx, &codec))
}

pub(super) fn isolated_context(ctx: &TaskContext) -> Arc<TaskContext> {
    // Fresh plans own their file groups and cannot wait for detached filter producers.
    let config = ctx
        .session_config()
        .clone()
        .set_bool(
            "datafusion.execution.enable_file_stream_work_stealing",
            false,
        )
        .set_bool("datafusion.optimizer.enable_dynamic_filter_pushdown", false);
    Arc::new(TaskContext::new(
        ctx.task_id(),
        ctx.session_id(),
        config,
        ctx.scalar_functions().clone(),
        ctx.higher_order_functions().clone(),
        ctx.aggregate_functions().clone(),
        ctx.window_functions().clone(),
        ctx.runtime_env(),
    ))
}
