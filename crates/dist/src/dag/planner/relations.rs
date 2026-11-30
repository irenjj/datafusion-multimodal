// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::compute::SortOptions;
use datafusion::common::{JoinType, Result, not_impl_err, plan_err};
use datafusion::physical_expr::{Distribution, LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, InputOrderMode,
    Partitioning, ReplaceChildrenOptions, WindowExpr,
    coalesce_partitions::CoalescePartitionsExec,
    joins::NestedLoopJoinExec,
    sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
    union::{InterleaveExec, UnionExec, can_interleave},
    windows::{BoundedWindowAggExec, WindowAggExec, get_window_mode},
};

use crate::dag::input::{DagInput, InputMode};
use crate::dag::join::{can_broadcast, parallel_probes};
use crate::shuffle::leaf_properties;

use super::{Planner, check_expressions, partitions, validate_inputs};

impl Planner<'_> {
    pub(super) fn nested_loop_join(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        join: &NestedLoopJoinExec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let left = without_coalesce(join.left());
        let right = without_coalesce(join.right());
        // A LEFT join can partition the preserved side once it becomes the
        // probe. DataFusion's swap also remaps the filter and output columns.
        if matches!(
            join.join_type(),
            JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti
        ) && parallel_probes(partitions(left.as_ref()))
        {
            return self.lower(&join.swap_inputs()?);
        }
        let left = self.lower(left)?;
        let right = self.lower(right)?;
        let gather = Partitioning::UnknownPartitioning(1);
        let build = self.exchange(&left, gather.clone(), None, InputMode::Buckets)?;
        let count = partitions(right.as_ref());
        let probe = if can_broadcast(*join.join_type()) && parallel_probes(count) {
            // Every probe task writes one gather bucket. At bind time the join
            // can then read either one winner or the whole relation. Advertise
            // no hash/order guarantee because a gather may move every row.
            let stage = self.materialize(&right, gather, None, true)?;
            Arc::new(DagInput::new(
                stage,
                InputMode::Winners,
                leaf_properties(
                    right.schema(),
                    Partitioning::UnknownPartitioning(count),
                    None,
                ),
            ))
        } else {
            self.exchange(&right, gather, None, InputMode::Buckets)?
        };
        let lowered = Arc::clone(plan).replace_children(
            vec![build, probe],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        check_expressions(lowered.as_ref(), &[])?;
        validate_inputs(lowered.as_ref())?;

        // A gather fallback breaks any hash layout inherited from the probe.
        // Rebuild that layout if consumers were optimized against it.
        if let Partitioning::Hash(..) = plan.output_partitioning() {
            return self.exchange(
                &lowered,
                plan.output_partitioning().clone(),
                None,
                InputMode::Buckets,
            );
        }
        Ok(lowered)
    }

    pub(super) fn window(
        &mut self,
        child: &Arc<dyn ExecutionPlan>,
        expressions: &[Arc<dyn WindowExpr>],
        bounded: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [first, ..] = expressions else {
            return plan_err!("A DAG window requires at least one expression");
        };
        let keys = first.partition_by();
        let original_ordering = child.output_ordering().cloned();
        let child = if keys.is_empty() {
            child
        } else {
            // The window sorts its own input. Drop an optimizer-inserted
            // unfetched sort/gather so a partitioned window can use the maps.
            let child = match child.downcast_ref::<SortExec>() {
                Some(sort)
                    if sort.fetch().is_none() && child.downcast_delegate().is_none() =>
                {
                    sort.input()
                }
                _ => match child.downcast_ref::<SortPreservingMergeExec>() {
                    Some(merge)
                        if merge.fetch().is_none()
                            && child.downcast_delegate().is_none() =>
                    {
                        merge.input()
                    }
                    _ => child,
                },
            };
            without_coalesce(child)
        };
        let mut input = self.lower(child)?;
        if keys.is_empty() {
            if partitions(input.as_ref()) != 1 {
                input = self.gather(&input, InputMode::Buckets)?;
            }
        } else if !matches!(input.output_partitioning(), Partitioning::Hash(..))
            || !input
                .output_partitioning()
                .satisfaction(
                    &Distribution::KeyPartitioned(keys.to_vec()),
                    input.equivalence_properties(),
                    false,
                )
                .is_satisfied()
        {
            input = self.exchange(
                &input,
                Partitioning::Hash(keys.to_vec(), self.workers),
                None,
                InputMode::Buckets,
            )?;
        }

        let input = sort_window(input, expressions, original_ordering)?;
        let window: Arc<dyn ExecutionPlan> = if bounded {
            Arc::new(BoundedWindowAggExec::try_new(
                expressions.to_vec(),
                input,
                InputOrderMode::Sorted,
                !keys.is_empty(),
            )?)
        } else {
            Arc::new(WindowAggExec::try_new(
                expressions.to_vec(),
                input,
                !keys.is_empty(),
            )?)
        };
        check_expressions(window.as_ref(), &[])?;
        validate_inputs(window.as_ref())?;
        Ok(window)
    }

    pub(super) fn union(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut inputs = plan
            .children()
            .into_iter()
            .map(|child| self.lower(child))
            .collect::<Result<Vec<_>>>()?;
        if plan.is::<UnionExec>() {
            // UNION DISTINCT is a separate aggregate above this bag union.
            return UnionExec::try_new(inputs);
        }
        if !can_interleave(inputs.iter()) {
            // A rewrite such as a join gather can remove the layout that the
            // original Interleave and its consumers use.
            for input in &mut inputs {
                *input = self.exchange(
                    input,
                    plan.output_partitioning().clone(),
                    None,
                    InputMode::Buckets,
                )?;
            }
        }
        Ok(Arc::new(InterleaveExec::try_new(inputs)?))
    }
}

fn without_coalesce(plan: &Arc<dyn ExecutionPlan>) -> &Arc<dyn ExecutionPlan> {
    match plan.downcast_ref::<CoalescePartitionsExec>() {
        Some(coalesce)
            if coalesce.fetch().is_none() && plan.downcast_delegate().is_none() =>
        {
            coalesce.input()
        }
        _ => plan,
    }
}

fn sort_window(
    input: Arc<dyn ExecutionPlan>,
    expressions: &[Arc<dyn WindowExpr>],
    original_ordering: Option<LexOrdering>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let sorted = |plan: &Arc<dyn ExecutionPlan>| -> Result<bool> {
        for expr in expressions {
            let keys = expr.partition_by();
            let distribution = if keys.is_empty() {
                Distribution::SinglePartition
            } else {
                Distribution::KeyPartitioned(keys.to_vec())
            };
            if !plan
                .output_partitioning()
                .satisfaction(&distribution, plan.equivalence_properties(), false)
                .is_satisfied()
                || get_window_mode(keys, expr.order_by(), plan)?
                    != Some((false, InputOrderMode::Sorted))
            {
                return Ok(false);
            }
        }
        Ok(true)
    };
    let input_sorted = sorted(&input)?;
    let sort = |ordering| -> Arc<dyn ExecutionPlan> {
        Arc::new(
            SortExec::new(ordering, Arc::clone(&input)).with_preserve_partitioning(true),
        )
    };
    if let Some(ordering) = original_ordering {
        // Preserve a stronger ordering used by consumers of this window.
        if !input_sorted
            || !input
                .equivalence_properties()
                .ordering_satisfy(ordering.iter().cloned())?
        {
            let plan = sort(ordering);
            if sorted(&plan)? {
                return Ok(plan);
            }
        }
    }
    if input_sorted {
        return Ok(input);
    }
    let first = &expressions[0];
    let order = LexOrdering::new(
        first
            .partition_by()
            .iter()
            .map(|expr| {
                PhysicalSortExpr::new(Arc::clone(expr), SortOptions::new(false, false))
            })
            .chain(first.order_by().iter().cloned()),
    );
    if let Some(order) = order {
        let plan = sort(order);
        if sorted(&plan)? {
            return Ok(plan);
        }
    }
    not_impl_err!("DAG window cannot satisfy its partition and ordering requirements")
}
