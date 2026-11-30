// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Map-only physical plan transport and local execution of file splits.

#[cfg(feature = "ai")]
mod ai;
#[cfg(feature = "business-udf")]
#[doc(hidden)]
pub mod business_udf;
mod codec;
mod dag;
mod fingerprint;
mod gc;
#[cfg(feature = "lake")]
mod lake;
mod manifest_table;
mod plan;
mod replay;
mod runner;
#[cfg(feature = "s3")]
mod s3_create_copy;
mod scheduler;
mod shuffle;
mod sink;
mod sql;

#[cfg(feature = "ai")]
pub use ai::LlmExecCodec;
pub use codec::{
    DistExtensionRegistry, DistPhysicalCodec, ExtensionOperatorPolicy,
    NamedPhysicalExtensionCodec,
};
pub use dag::{
    DagExecutor, DagFaults, DagOptions, DagPlan, DagRunResult, DagStage, DagStageResult,
    DagTask, DagTaskReceipt, ExecutionDag, LocalDagRunner, StageId, plan_dag,
};
pub use gc::{GcReport, gc_stage};
#[cfg(feature = "lake")]
pub use lake::{
    LanceBackfillJob, LanceIndexKind, backfill_lance, build_lance_index,
    finalize_lance_backfill, prepare_lance_backfill, write_lance_backfill_unit,
};
pub use manifest_table::StageOutputReader;
pub use plan::{
    DistCodecs, FileExtensionCodec, FileExtensionCodecRegistry, PreparedStage,
    ProviderUsage, Split, SplitMetrics, SplitOutput, StagePlan, bind_split_to_plan,
    bind_split_to_plan_with_codecs, bind_split_to_plan_with_extensions,
    bind_split_to_template, bind_split_to_template_with_extensions,
    decode_stage_template, decode_stage_template_with_codecs,
    decode_stage_template_with_extensions, split_plan_for_distribution,
    split_plan_for_distribution_with_codecs, split_plan_for_distribution_with_extensions,
};
pub use replay::{DlqReplay, ReplaySummary};
pub use runner::LocalWorker;
#[cfg(feature = "s3")]
pub use s3_create_copy::build_dist_s3_store;
pub use scheduler::{
    CommitOutcome, LeaseConfig, LeaseError, LeaseToken, LeasedSplitQueue, ManualClock,
    MonotonicClock, MonotonicTime, SplitState, SplitTransition, SystemClock,
};
pub use shuffle::{
    BroadcastReadCodec, BroadcastStageExec, ConsolidatedShuffleSink, ShuffleCompression,
    ShuffleManifest, ShuffleManifestRef, ShufflePartitionExec, ShufflePartitionRange,
    ShufflePartitionSlice, ShufflePartitioning, ShuffleReadCodec, ShuffleSegment,
    ShuffleSplitCheckpoint, ShuffleStageCoordinator, ShuffleStageReader,
    ShuffleWriteOptions,
};
pub use sink::{AttemptArtifact, ParquetSplitSink, SinkOptions, StageManifest};
pub use sql::{InputDialect, sql_with_input_dialect};
