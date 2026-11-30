// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod cleanup;
mod executor;
mod input;
mod join;
#[cfg(feature = "lake")]
mod lake;
mod metrics;
mod planner;
mod proto;
mod runner;
mod wire;

use std::collections::BTreeMap;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_plan::Partitioning;

use crate::DistExtensionRegistry;
use crate::shuffle::ShuffleWriteOptions;
use input::DagInput;

pub use executor::{DagExecutor, DagStageResult, DagTask, DagTaskReceipt};
pub use planner::plan_dag;
pub use runner::{DagFaults, DagRunResult, LocalDagRunner};
pub use wire::DagPlan;

/// Zero-based, topologically ordered stage ID within one DAG.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[doc(hidden)]
pub struct StageId(pub usize);

/// Limits for planning and running a local stage DAG.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct DagOptions {
    /// Maximum number of concurrent tasks in each stage.
    pub workers: usize,
    /// Maximum concurrent range reads from each published stage.
    pub read_concurrency: usize,
    /// Total attempts for a retryable task.
    pub max_attempts: u32,
    /// Per-attempt shuffle write limits and encoding.
    pub write: ShuffleWriteOptions,
}

impl Default for DagOptions {
    fn default() -> Self {
        Self {
            workers: 4,
            read_concurrency: 4,
            max_attempts: 3,
            write: ShuffleWriteOptions::default(),
        }
    }
}

/// A topologically ordered set of locally executable stages.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct ExecutionDag {
    stages: Vec<DagStage>,
    registry: DistExtensionRegistry,
    options: DagOptions,
}

impl ExecutionDag {
    /// Stages in dependency order. The last stage contains the query result.
    pub fn stages(&self) -> &[DagStage] {
        &self.stages
    }
}

/// Template and exchange for one stage. Each task runs one root partition.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct DagStage {
    id: StageId,
    root_operator: String,
    tasks: usize,
    inputs: BTreeMap<StageId, DagInput>,
    plan_bytes: Vec<u8>,
    fingerprint: String,
    schema: SchemaRef,
    write_partitioning: Partitioning,
    write_ordering: Option<LexOrdering>,
    retryable: bool,
}

impl DagStage {
    /// Topological stage identifier.
    pub fn id(&self) -> StageId {
        self.id
    }

    /// Number of independently leased output partitions.
    pub fn task_count(&self) -> usize {
        self.tasks
    }

    /// Producing stages required before this stage can run.
    pub fn dependencies(&self) -> impl ExactSizeIterator<Item = StageId> + '_ {
        self.inputs.keys().copied()
    }

    /// Physical operator at the stage root.
    pub fn root_operator(&self) -> &str {
        &self.root_operator
    }

    /// Whether the runner can retry this stage's tasks.
    pub fn retryable(&self) -> bool {
        self.retryable
    }
}
