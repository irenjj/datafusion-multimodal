// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal, NotExpr,
};
use datafusion::physical_expr::utils::{conjunction, split_conjunction};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::async_func::AsyncFuncExec;
use datafusion::physical_plan::filter::{FilterExec, FilterExecBuilder};

use super::BusinessUdfRegistry;
use super::exec::{BusinessUdfExec, Call};
#[cfg(feature = "lake")]
use super::late_read::LateBinaryRead;

#[derive(Debug)]
pub(super) struct PlanBusinessUdfs(pub Arc<BusinessUdfRegistry>);

impl PhysicalOptimizerRule for PlanBusinessUdfs {
    fn name(&self) -> &str {
        "plan_business_udfs"
    }

    fn schema_check(&self) -> bool {
        true
    }

    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = plan.transform_up(|plan| self.lower(plan)).data()?;
        #[cfg(feature = "lake")]
        if self.0.late_materialize {
            return plan.transform_up(defer_lance_binary).data();
        }
        Ok(plan)
    }
}

impl PlanBusinessUdfs {
    fn lower(
        &self,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        if let Some(filter) = plan.downcast_ref::<FilterExec>()
            && let Some(udf) = filter.input().downcast_ref::<BusinessUdfExec>()
        {
            return Ok(push_cheap_conjuncts(filter, udf)?
                .map_or_else(|| Transformed::no(plan), Transformed::yes));
        }
        let Some(native) = plan.downcast_ref::<AsyncFuncExec>() else {
            return Ok(Transformed::no(plan));
        };
        #[expect(
            deprecated,
            reason = "The business codec must identify the native planner's async expressions"
        )]
        let exprs = native.async_exprs();
        let mut calls = Vec::with_capacity(exprs.len());
        for expr in exprs {
            let Some(scalar) = expr.func.downcast_ref::<ScalarFunctionExpr>() else {
                continue;
            };
            if let Some(function) = self.0.functions.get(scalar.fun().name())
                && scalar.fun() == &function.scalar()
            {
                calls.push(Call {
                    output_name: expr.name.clone(),
                    function: Arc::clone(function),
                    args: scalar.args().to_vec(),
                });
            }
        }
        if calls.is_empty() {
            return Ok(Transformed::no(plan));
        }
        if calls.len() != exprs.len() {
            return plan_err!(
                "Mixing business UDFs with other async scalars in one operator is unsupported"
            );
        }
        let lowered = BusinessUdfExec::try_new(
            Arc::clone(native.input()),
            Arc::new(calls),
            Arc::clone(&self.0.endpoint),
            None,
        )?;
        if plan.schema() != lowered.schema() {
            return plan_err!("Business UDF replacement changed the SQL output schema");
        }
        Ok(Transformed::yes(Arc::new(lowered)))
    }
}

fn push_cheap_conjuncts(
    filter: &FilterExec,
    udf: &BusinessUdfExec,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let input = udf.input();
    let schema = input.schema();
    let (cheap, residual): (Vec<_>, Vec<_>) = split_conjunction(filter.predicate())
        .into_iter()
        .cloned()
        .partition(|expr| cheap_expr(expr, &schema));
    if cheap.is_empty() {
        return Ok(None);
    }
    let early = FilterExecBuilder::new(conjunction(cheap), Arc::clone(input)).build()?;
    let udf = BusinessUdfExec::try_new(
        Arc::new(early),
        Arc::clone(&udf.calls),
        Arc::clone(&udf.endpoint),
        None,
    )?;
    Ok(Some(Arc::new(
        FilterExecBuilder::from(filter)
            .with_input(Arc::new(udf))
            .with_predicate(conjunction(residual))
            .build()?,
    )))
}

fn cheap_expr(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return schema.fields().get(column.index()).is_some_and(|field| {
            field.name() == column.name()
                && matches!(
                    field.data_type(),
                    DataType::Boolean
                        | DataType::Int8
                        | DataType::Int16
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::UInt8
                        | DataType::UInt16
                        | DataType::UInt32
                        | DataType::UInt64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Date32
                        | DataType::Date64
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                )
        });
    }
    let allowed = expr.is::<Literal>()
        || expr.is::<IsNullExpr>()
        || expr.is::<IsNotNullExpr>()
        || expr.is::<NotExpr>()
        || expr.is::<InListExpr>()
        || expr.is::<LikeExpr>()
        || expr.downcast_ref::<BinaryExpr>().is_some_and(|binary| {
            matches!(
                binary.op(),
                Operator::And
                    | Operator::Or
                    | Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
                    | Operator::IsDistinctFrom
                    | Operator::IsNotDistinctFrom
            )
        });
    allowed
        && expr
            .children()
            .iter()
            .all(|child| cheap_expr(child, schema))
}

#[cfg(feature = "lake")]
fn defer_lance_binary(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(udf) = plan.downcast_ref::<BusinessUdfExec>() else {
        return Ok(Transformed::no(plan));
    };
    let Some((spec, input)) = LateBinaryRead::try_plan(udf.input(), &udf.calls)? else {
        return Ok(Transformed::no(plan));
    };
    Ok(Transformed::yes(Arc::new(BusinessUdfExec::try_new(
        input,
        Arc::clone(&udf.calls),
        Arc::clone(&udf.endpoint),
        Some(spec),
    )?)))
}
