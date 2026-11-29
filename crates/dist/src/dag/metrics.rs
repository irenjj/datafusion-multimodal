// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::common::{
    Result, exec_datafusion_err,
    tree_node::{TreeNode, TreeNodeRecursion},
};
use datafusion::physical_plan::{ExecutionPlan, metrics::MetricValue};
use std::sync::Arc;

use crate::{ProviderUsage, SplitMetrics};

pub(super) fn task_metrics(
    plan: &Arc<dyn ExecutionPlan>,
    output_rows: usize,
) -> Result<SplitMetrics> {
    let mut output = SplitMetrics {
        output_rows,
        ..Default::default()
    };
    plan.apply(|node| {
        let Some(metrics) = node.metrics() else {
            return Ok(TreeNodeRecursion::Continue);
        };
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
                name => {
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
                .ok_or_else(|| exec_datafusion_err!("DAG {name} count overflow"))?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(output)
}
