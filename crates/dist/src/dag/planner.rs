// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod relations;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{
    JoinType, Result, not_impl_datafusion_err, not_impl_err, plan_err,
};
use datafusion::datasource::{
    physical_plan::{
        FileGroup, FileSource, ParquetSource,
        parquet::{CachedParquetFileReaderFactory, DefaultParquetFileReaderFactory},
    },
    source::DataSourceExec,
};
use datafusion::physical_expr::{
    LexOrdering, PhysicalExpr,
    expressions::DynamicFilterPhysicalExpr,
    utils::{conjunction, split_conjunction},
};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    ReplaceChildrenOptions,
    aggregates::AggregateExec,
    coalesce_partitions::CoalescePartitionsExec,
    empty::EmptyExec,
    execution_plan::{Boundedness, InvariantLevel},
    filter::{FilterExec, FilterExecBuilder},
    joins::{HashJoinExec, NestedLoopJoinExec, PartitionMode},
    limit::{GlobalLimitExec, LocalLimitExec},
    projection::ProjectionExec,
    repartition::RepartitionExec,
    sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
    union::{InterleaveExec, UnionExec},
    windows::{BoundedWindowAggExec, WindowAggExec},
};
#[cfg(feature = "lake")]
use datafusion_lake::search::{SearchCandidatesExec, SearchMergeExec};
use datafusion_proto::physical_plan::PhysicalProtoConverterExtension;

use crate::fingerprint::plan_fingerprint;
use crate::shuffle::{ShufflePartitioning, leaf_properties};
use crate::{DistCodecs, DistExtensionRegistry, DistPhysicalCodec};

use super::input::{DagInput, DagInputCodec, InputMode};
use super::proto::{DagProtoConverter, encode_stage_plan};
use super::{DagOptions, DagStage, ExecutionDag, StageId};

/// Cut an optimized, bounded physical plan into shuffle stages.
///
/// The worker context must provide the original scalar and aggregate functions,
/// input object stores, and extension runtime configuration.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[doc(hidden)]
pub fn plan_dag(
    plan: &Arc<dyn ExecutionPlan>,
    codecs: &DistCodecs,
    options: DagOptions,
) -> Result<ExecutionDag> {
    validate_limits(options)?;
    let mut registry = codecs.physical.clone();
    registry.register(Arc::new(DagInputCodec::default()))?;
    let dynamic_filter_ids = collect_runtime_filters(plan)?;
    let mut planner = Planner {
        stages: Vec::new(),
        workers: options.workers,
        registry: &codecs.physical,
        wire_codec: DistPhysicalCodec::new(registry),
        dynamic_filter_ids,
        fences: HashMap::new(),
    };
    let root = planner.lower(plan)?;
    planner.materialize(&root, Partitioning::UnknownPartitioning(1), None, true)?;
    Ok(ExecutionDag {
        stages: planner.stages,
        registry: codecs.physical.clone(),
        options,
    })
}

pub(super) fn validate_limits(options: DagOptions) -> Result<()> {
    if options.workers == 0
        || !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&options.read_concurrency)
        || !(1..=u32::from(u16::MAX) + 1).contains(&options.max_attempts)
    {
        return plan_err!(
            "DAG requires positive workers, bounded read concurrency and at most 65536 attempts"
        );
    }
    if !(1..=5 * 1024 * 1024 * 1024).contains(&options.write.max_put_bytes) {
        return plan_err!("DAG maximum PUT bytes must be in 1..=5368709120");
    }
    options.write.validate_segment_limit()
}

struct Planner<'a> {
    stages: Vec<DagStage>,
    workers: usize,
    registry: &'a DistExtensionRegistry,
    wire_codec: DistPhysicalCodec,
    dynamic_filter_ids: HashSet<u64>,
    fences: HashMap<*const (), Arc<dyn ExecutionPlan>>,
}

impl Planner<'_> {
    fn lower(&mut self, plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let name = plan.name();
        if plan.downcast_delegate().is_some() || plan.boundedness().is_unbounded() {
            return not_impl_err!("DAG does not support wrapped or unbounded {name}");
        }

        if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
            return self.repartition(repartition);
        }
        if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
            let input = self.lower(coalesce.input())?;
            let bucket = self.gather(&input, InputMode::Buckets)?;
            return Ok(match coalesce.fetch() {
                Some(fetch) => Arc::new(GlobalLimitExec::new(bucket, 0, Some(fetch))),
                None => bucket,
            });
        }
        if let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() {
            if partitions(merge) != 1 {
                return not_impl_err!(
                    "DAG does not support SortPreservingMergeExec with round-robin output"
                );
            }
            let input = self.lower(merge.input())?;
            let ordering = merge.expr().clone();
            if !input
                .equivalence_properties()
                .ordering_satisfy(ordering.iter().cloned())?
            {
                return not_impl_err!(
                    "SortPreservingMergeExec input ordering is unavailable at the DAG boundary"
                );
            }
            let ordered = self.winners(&input, Some(ordering.clone()), true)?;
            return Ok(Arc::new(
                SortPreservingMergeExec::new(ordering, ordered).with_fetch(merge.fetch()),
            ));
        }
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            return self.join(plan, join);
        }

        if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
            return self.nested_loop_join(plan, join);
        }
        if let Some(window) = plan.downcast_ref::<BoundedWindowAggExec>() {
            if window.state_observer().is_some() {
                return not_impl_err!("DAG cannot transport a window state observer");
            }
            return self.window(window.input(), window.window_expr(), true);
        }
        if let Some(window) = plan.downcast_ref::<WindowAggExec>() {
            return self.window(window.input(), window.window_expr(), false);
        }
        if plan.is::<UnionExec>() || plan.is::<InterleaveExec>() {
            return self.union(plan);
        }

        #[cfg(feature = "lake")]
        {
            if plan.is::<SearchCandidatesExec>() {
                return Ok(Arc::clone(plan));
            }
            if let Some(search) = plan.downcast_ref::<SearchMergeExec>() {
                let input = self.lower(search.children()[0])?;
                let input = if partitions(input.as_ref()) > 1 {
                    self.gather(&input, InputMode::Buckets)?
                } else {
                    input
                };
                return Arc::clone(plan).replace_children(
                    vec![input],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                );
            }
        }

        if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
            return self.scan(plan, source);
        }
        if plan.is::<EmptyExec>() {
            return Ok(Arc::clone(plan));
        }
        let policy = self.registry.policy_for(plan.as_ref())?;
        if !is_unary_builtin(plan.as_ref())
            && !policy.is_some_and(|policy| policy.map_only)
        {
            return not_impl_err!("Unsupported DAG operator {name}");
        }
        let [child] = plan.children()[..] else {
            return not_impl_err!("DAG requires one input for {name}");
        };

        let fence = policy.is_some_and(|policy| !policy.speculation_allowed);
        // Multiple references to the same effectful plan share one materialization.
        let source_key = Arc::as_ptr(plan).cast::<()>();
        if fence && let Some(input) = self.fences.get(&source_key) {
            return Ok(Arc::clone(input));
        }
        let input = self.lower(child)?;
        let original_producers = plan.dynamic_expressions_produced();
        let mut replaced = None;
        if let Some(filter) = plan.downcast_ref::<FilterExec>()
            && let Some(predicate) = self.remove_pushdown(filter.predicate(), name)?
        {
            replaced = Some(Arc::new(
                FilterExecBuilder::from(filter)
                    .with_input(Arc::clone(&input))
                    .with_predicate(predicate)
                    .build()?,
            ) as Arc<dyn ExecutionPlan>);
        }
        let lowered = match replaced {
            Some(plan) => plan,
            None if Arc::ptr_eq(child, &input) => Arc::clone(plan),
            None => Arc::clone(plan).replace_children(
                vec![input],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?,
        };
        check_expressions(lowered.as_ref(), &original_producers)?;
        validate_inputs(lowered.as_ref())?;

        if fence {
            let binding =
                self.winners(&lowered, lowered.output_ordering().cloned(), false)?;
            self.fences.insert(source_key, Arc::clone(&binding));
            return Ok(binding);
        }
        Ok(lowered)
    }

    fn repartition(
        &mut self,
        repartition: &RepartitionExec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let partitioning = repartition.partitioning().clone();
        ShufflePartitioning::try_from(&partitioning).map_err(|error| {
            not_impl_datafusion_err!("Unsupported RepartitionExec in DAG: {error}")
        })?;
        let input = self.lower(repartition.input())?;
        let ordering = if repartition.preserve_order() {
            repartition.properties().output_ordering().cloned()
        } else {
            None
        };
        if let Some(ordering) = &ordering
            && !input
                .equivalence_properties()
                .ordering_satisfy(ordering.iter().cloned())?
        {
            return not_impl_err!(
                "RepartitionExec input ordering is unavailable at the DAG boundary"
            );
        }
        self.exchange(&input, partitioning, ordering, InputMode::Buckets)
    }

    fn join(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        join: &HashJoinExec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (left, right) = match join.partition_mode() {
            PartitionMode::CollectLeft => {
                let build = match join.left().downcast_ref::<CoalescePartitionsExec>() {
                    Some(merge)
                        if merge.fetch().is_none()
                            && join.left().downcast_delegate().is_none() =>
                    {
                        merge.input()
                    }
                    _ => join.left(),
                };
                let build = self.lower(build)?;
                let broadcast = self.gather(&build, InputMode::Broadcast)?;
                let mut probe = self.lower(join.right())?;
                // DataFusion emits deferred build rows only after all probes.
                // Use one probe task for these modes, so attempts never share a
                // mutable visited-bitmap or emit unmatched build rows twice.
                if partitions(probe.as_ref()) > 1
                    && matches!(
                        join.join_type(),
                        JoinType::Left
                            | JoinType::LeftAnti
                            | JoinType::LeftSemi
                            | JoinType::LeftMark
                            | JoinType::Full
                    )
                {
                    probe = self.gather(&probe, InputMode::Buckets)?;
                }
                (broadcast, probe)
            }
            PartitionMode::Partitioned if !join.null_aware => {
                let count = partitions(join.left().as_ref());
                if count == 0 || count != partitions(join.right().as_ref()) {
                    return not_impl_err!(
                        "HashJoinExec has incompatible co-partitioned input counts"
                    );
                }
                let (left_keys, right_keys) = join.on().iter().cloned().unzip();
                (
                    self.join_side(join.left(), Partitioning::Hash(left_keys, count))?,
                    self.join_side(join.right(), Partitioning::Hash(right_keys, count))?,
                )
            }
            other => {
                return not_impl_err!(
                    "HashJoinExec has unsupported DAG mode {other:?} (null_aware={})",
                    join.null_aware
                );
            }
        };
        let lowered = Arc::clone(plan)
            .replace_children(
                vec![left, right],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
            .map_err(|error| {
                not_impl_datafusion_err!("Unsupported HashJoinExec template: {error}")
            })?;
        check_expressions(lowered.as_ref(), &plan.dynamic_expressions_produced())?;
        validate_inputs(lowered.as_ref())?;
        Ok(lowered)
    }

    fn join_side(
        &mut self,
        child: &Arc<dyn ExecutionPlan>,
        partitioning: Partitioning,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input = self.lower(child)?;
        if let Some(exchange) = input.downcast_ref::<DagInput>()
            && exchange.mode == InputMode::Buckets
            && exchange.properties.output_partitioning() == &partitioning
        {
            return Ok(input);
        }
        self.exchange(&input, partitioning, None, InputMode::Buckets)
    }

    fn gather(
        &mut self,
        child: &Arc<dyn ExecutionPlan>,
        mode: InputMode,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let ordering = if mode == InputMode::Buckets && partitions(child.as_ref()) == 1 {
            child.output_ordering().cloned()
        } else {
            None
        };
        self.exchange(child, Partitioning::UnknownPartitioning(1), ordering, mode)
    }

    fn exchange(
        &mut self,
        child: &Arc<dyn ExecutionPlan>,
        partitioning: Partitioning,
        ordering: Option<LexOrdering>,
        mode: InputMode,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let stage =
            self.materialize(child, partitioning.clone(), ordering.clone(), true)?;
        let properties = leaf_properties(child.schema(), partitioning, ordering);
        Ok(Arc::new(DagInput::new(stage, mode, properties)))
    }

    fn winners(
        &mut self,
        child: &Arc<dyn ExecutionPlan>,
        ordering: Option<LexOrdering>,
        retryable: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let properties = Arc::new(
            child
                .properties()
                .as_ref()
                .clone()
                .with_boundedness(Boundedness::Bounded)
                .with_emission_type(
                    datafusion::physical_plan::execution_plan::EmissionType::Incremental,
                ),
        );
        let stage = self.materialize(
            child,
            Partitioning::UnknownPartitioning(1),
            ordering.clone(),
            retryable,
        )?;
        let properties = if properties.output_ordering() == ordering.as_ref() {
            properties
        } else {
            leaf_properties(
                child.schema(),
                child.output_partitioning().clone(),
                ordering,
            )
        };
        Ok(Arc::new(DagInput::new(
            stage,
            InputMode::Winners,
            properties,
        )))
    }

    fn materialize(
        &mut self,
        root: &Arc<dyn ExecutionPlan>,
        write_partitioning: Partitioning,
        write_ordering: Option<LexOrdering>,
        retryable: bool,
    ) -> Result<StageId> {
        let id = StageId(self.stages.len());
        let tasks = partitions(root.as_ref());
        if tasks == 0 {
            return not_impl_err!(
                "DAG operator {} has no output partitions",
                root.name()
            );
        }
        let schema = root.schema();
        let mut inputs = BTreeMap::new();
        root.apply(|node| {
            if let Some(input) = node.downcast_ref::<DagInput>() {
                inputs.insert(input.source, input.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let proto = DagProtoConverter
            .execution_plan_to_proto(root, &self.wire_codec)
            .map_err(|error| {
                not_impl_datafusion_err!(
                    "Cannot encode DAG stage rooted at {}: {error}",
                    root.name()
                )
            })?;
        let plan_bytes = encode_stage_plan(proto);
        let fingerprint = plan_fingerprint(&plan_bytes, &schema)?;

        self.stages.push(DagStage {
            id,
            root_operator: root.name().to_owned(),
            tasks,
            inputs,
            plan_bytes,
            fingerprint,
            schema,
            write_partitioning,
            write_ordering,
            retryable,
        });
        Ok(id)
    }

    fn scan(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        source: &DataSourceExec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some((scan, parquet)) = source.downcast_to_file_source::<ParquetSource>()
        else {
            #[cfg(feature = "lake")]
            if self
                .registry
                .policy_for(plan.as_ref())?
                .is_some_and(|policy| policy.map_only && policy.speculation_allowed)
            {
                return Ok(Arc::clone(plan));
            }
            return not_impl_err!(
                "DAG DataSourceExec requires a Parquet or supported Lake file scan"
            );
        };
        if scan.expr_adapter_factory.is_some()
            || parquet.uses_encryption()
            || !parquet.table_schema().virtual_columns().is_empty()
            || parquet
                .parquet_file_reader_factory()
                .is_some_and(|factory| {
                    !factory.is::<CachedParquetFileReaderFactory>()
                        && !factory.is::<DefaultParquetFileReaderFactory>()
                })
            || scan
                .file_groups
                .iter()
                .flat_map(FileGroup::files)
                .any(|file| !file.extensions.is_empty())
        {
            return not_impl_err!(
                "DAG DataSourceExec cannot transport Parquet scan extensions, encryption, virtual columns or custom factories"
            );
        }
        if let Some(predicate) = parquet.filter()
            && let Some(predicate) = self.remove_pushdown(&predicate, plan.name())?
        {
            if scan.limit.is_some() {
                return not_impl_err!(
                    "DAG DataSourceExec does not support combining dynamic pruning with a scan limit"
                );
            }
            let mut scan = scan.clone();
            scan.file_source = Arc::new(parquet.with_predicate(predicate));
            return Ok(DataSourceExec::from_data_source(scan));
        }
        Ok(Arc::clone(plan))
    }

    fn remove_pushdown(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        operator: &str,
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        let mut kept = Vec::new();
        let conjuncts = split_conjunction(predicate);
        for expr in &conjuncts {
            if expr.is::<DynamicFilterPhysicalExpr>()
                && expr
                    .expression_id()
                    .is_some_and(|id| self.dynamic_filter_ids.contains(&id))
            {
                continue;
            }
            reject_dynamic(expr, operator)?;
            kept.push(Arc::clone(expr));
        }
        Ok((kept.len() != conjuncts.len()).then(|| conjunction(kept)))
    }
}

fn partitions(plan: &dyn ExecutionPlan) -> usize {
    plan.output_partitioning().partition_count()
}

#[expect(
    deprecated,
    reason = "Older optimized plans can include CoalesceBatchesExec"
)]
fn is_unary_builtin(plan: &dyn ExecutionPlan) -> bool {
    plan.is::<AggregateExec>()
        || plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<SortExec>()
        || plan.is::<GlobalLimitExec>()
        || plan.is::<LocalLimitExec>()
        || plan.is::<datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec>()
}

fn validate_inputs(plan: &dyn ExecutionPlan) -> Result<()> {
    plan.check_invariants(InvariantLevel::Executable)?;
    for ((child, requirement), ordering) in plan
        .children()
        .into_iter()
        .zip(
            plan.input_distribution_requirements()
                .per_child_distributions(),
        )
        .zip(plan.required_input_ordering())
    {
        if !child
            .output_partitioning()
            .satisfaction(requirement, child.equivalence_properties(), false)
            .is_satisfied()
        {
            return not_impl_err!(
                "DAG cannot satisfy {} input distribution",
                plan.name()
            );
        }
        if let Some(requirements) = ordering {
            let (alternatives, soft) = requirements.into_alternatives();
            if soft {
                continue;
            }
            let mut satisfied = false;
            for ordering in alternatives {
                satisfied |= child
                    .equivalence_properties()
                    .ordering_satisfy_requirement(ordering)?;
            }
            if !satisfied {
                return not_impl_err!(
                    "DAG cannot satisfy {} input ordering",
                    plan.name()
                );
            }
        }
    }
    Ok(())
}

fn collect_runtime_filters(plan: &Arc<dyn ExecutionPlan>) -> Result<HashSet<u64>> {
    let mut ids = HashSet::new();
    plan.apply(|node| {
        if node.is::<HashJoinExec>()
            || node.is::<SortExec>()
            || node.is::<AggregateExec>()
        {
            ids.extend(
                node.dynamic_expressions_produced()
                    .iter()
                    .filter_map(|expr| expr.expression_id()),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(ids)
}

fn check_expressions(
    plan: &dyn ExecutionPlan,
    original_producers: &[Arc<dyn PhysicalExpr>],
) -> Result<()> {
    let producers = plan.dynamic_expressions_produced();
    plan.apply_expressions(&mut |expr| {
        if producers
            .iter()
            .chain(original_producers)
            .any(|producer| Arc::ptr_eq(producer, expr))
        {
            return Ok(TreeNodeRecursion::Continue);
        }
        reject_dynamic(expr, plan.name())?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

fn reject_dynamic(expr: &Arc<dyn PhysicalExpr>, operator: &str) -> Result<()> {
    expr.apply(|expr| {
        if expr.is::<DynamicFilterPhysicalExpr>() {
            return not_impl_err!("DAG cannot transport a dynamic filter in {operator} outside an optimizer-pushed conjunction");
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}
