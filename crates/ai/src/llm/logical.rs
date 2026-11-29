// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use super::options::{CandidateType, ParsedOptions};
use super::transform;
use super::{LlmOptions, LlmProviderRegistry, OnError, TaskKind};
use crate::{AiErrorType, MediaRefType};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, Result, ScalarValue, internal_err, plan_err,
};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::expr_rewriter::NamePreserver;
use datafusion_expr::planner::{ExprPlanner, PlannerResult, RawScalarExpr};
use datafusion_expr::simplify::SimplifyContext;
use datafusion_expr::{
    ColumnarValue, Expr, ExprSchemable, Extension, LogicalPlan, Projection,
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, TypeSignature,
    UserDefinedLogicalNodeCore, Volatility,
};
use datafusion_optimizer::simplify_expressions::ExprSimplifier;
use datafusion_optimizer::{AnalyzerRule, ApplyOrder, OptimizerConfig, OptimizerRule};

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct LlmMarkerUdf {
    kind: TaskKind,
    signature: Signature,
}

impl LlmMarkerUdf {
    pub(super) fn new(kind: TaskKind) -> Self {
        let signature = match kind {
            TaskKind::Vision => Signature::user_defined(Volatility::Volatile),
            TaskKind::Rerank => {
                Signature::one_of(vec![TypeSignature::UserDefined], Volatility::Volatile)
            }
            TaskKind::Chat | TaskKind::Embed => {
                let mut signatures: Vec<_> =
                    [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View]
                        .into_iter()
                        .map(|prompt| {
                            TypeSignature::Exact(vec![
                                prompt,
                                DataType::Utf8,
                                DataType::Utf8,
                            ])
                        })
                        .collect();
                if kind == TaskKind::Embed {
                    signatures.push(TypeSignature::UserDefined);
                }
                Signature::one_of(signatures, Volatility::Volatile)
            }
        };
        Self { kind, signature }
    }
}

impl ScalarUDFImpl for LlmMarkerUdf {
    fn name(&self) -> &str {
        self.kind.function()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if self.kind == TaskKind::Vision
            && let [prompt, media, _] = arg_types
        {
            return Ok(vec![
                vision_prompt_type(prompt),
                vision_media_type(media),
                DataType::Utf8,
            ]);
        }
        let [prompt, second, _, _] = arg_types else {
            if self.kind == TaskKind::Vision {
                return plan_err!(
                    "vlm() requires prompt, media, model, and optional options_json"
                );
            }
            return plan_err!(
                "{}() requires four arguments for this signature",
                self.name()
            );
        };
        let prompt = vision_prompt_type(prompt);
        // Candidate and media validation need the original type and field metadata.
        let second = vision_media_type(second);
        Ok(vec![prompt, second, DataType::Utf8, DataType::Utf8])
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        match self.kind {
            TaskKind::Embed => {
                plan_err!("embed() requires a dimension in constant options_json")
            }
            TaskKind::Rerank => Ok(DataType::Float32),
            _ => Ok(DataType::Utf8),
        }
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        if self.kind == TaskKind::Vision
            && let Some(media) = args.arg_fields.get(1)
        {
            validate_media_field(media, self.kind)?;
        }
        let [(model_index, model_name), (options_index, options_name)] =
            config_args(self.kind, args.arg_fields.len());
        if let Some(Some(value)) = args.scalar_arguments.get(model_index) {
            required_string(value, self.kind, model_name)?;
        }
        let parsed = match args.scalar_arguments.get(options_index) {
            Some(Some(value)) => LlmOptions::parse(
                required_string(value, self.kind, options_name)?,
                self.kind,
            )?,
            _ => ParsedOptions::default(),
        };
        let has_media = match self.kind {
            TaskKind::Vision => true,
            TaskKind::Embed if args.arg_fields.len() == 4 => {
                validate_media_field(&args.arg_fields[1], self.kind)?;
                true
            }
            TaskKind::Rerank if args.arg_fields.len() == 4 => {
                is_rerank_media(&args.arg_fields[1], parsed.candidate_type)?
            }
            _ => false,
        };
        parsed.options.output_field(
            self.kind,
            has_media,
            self.name(),
            parsed.schema.as_ref(),
        )
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!(
            "{}() can only be used in a projection and must be planned as a LlmNode operator",
            self.name()
        )
    }
}

fn vision_prompt_type(prompt: &DataType) -> DataType {
    if prompt.is_string() {
        prompt.clone()
    } else {
        DataType::Utf8
    }
}

fn vision_media_type(media: &DataType) -> DataType {
    if media.is_null() {
        DataType::Utf8
    } else {
        media.clone()
    }
}

fn config_args(kind: TaskKind, arity: usize) -> [(usize, &'static str); 2] {
    let model = if arity == 4 || kind == TaskKind::Vision {
        2
    } else {
        1
    };
    [(model, "model"), (model + 1, "options_json")]
}

fn required_string<'a>(
    value: &'a ScalarValue,
    kind: TaskKind,
    name: &str,
) -> Result<&'a str> {
    match value {
        ScalarValue::Utf8(Some(value)) if !value.trim().is_empty() => Ok(value),
        _ => constant_string_error(kind, name),
    }
}

fn constant_string_error<T>(kind: TaskKind, name: &str) -> Result<T> {
    plan_err!(
        "{}() {name} must be a non-empty, non-NULL constant Utf8 string",
        kind.function()
    )
}

pub(super) fn media_item(field: &Field) -> &Field {
    match field.data_type() {
        DataType::List(item)
        | DataType::LargeList(item)
        | DataType::FixedSizeList(item, _) => item,
        _ => field,
    }
}

pub(super) fn is_media_ref(field: &Field) -> bool {
    matches!(field.data_type(), DataType::Struct(_))
        && field.try_extension_type::<MediaRefType>().is_ok()
}

pub(super) fn is_binary(kind: &DataType) -> bool {
    matches!(
        kind,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

pub(super) fn is_binary_media_envelope(field: &Field) -> bool {
    matches!(field.data_type(), DataType::Struct(fields)
        if fields.first().is_some_and(|value| is_binary(value.data_type())))
        && field.try_extension_type::<AiErrorType>().is_ok()
}

pub(super) fn validate_media_field(field: &Field, kind: TaskKind) -> Result<()> {
    let item = media_item(field);
    let accepts_inline = matches!(kind, TaskKind::Vision | TaskKind::Embed);
    if item.data_type().is_string()
        || is_media_ref(item)
        || accepts_inline
            && (is_binary(item.data_type()) || is_binary_media_envelope(field))
    {
        return Ok(());
    }
    let binary = if accepts_inline { ", or Binary" } else { "" };
    plan_err!(
        "{}() media must be a string URI or a df.media_ref v1 field{binary}, or a List, LargeList, or FixedSizeList of those types, got {}",
        kind.function(),
        field.data_type()
    )
}

fn is_rerank_media(field: &Field, candidate_type: CandidateType) -> Result<bool> {
    if candidate_type == CandidateType::Media || is_media_ref(media_item(field)) {
        validate_media_field(field, TaskKind::Rerank)?;
        return Ok(true);
    }
    if field.data_type().is_string() || field.data_type().is_null() {
        return Ok(false);
    }
    plan_err!(
        "rerank() candidate must be text or df.media_ref, or use candidate_type \"media\" for URI lists, got {}",
        field.data_type()
    )
}

#[derive(Debug)]
pub(super) struct MarkerExprPlanner;

impl ExprPlanner for MarkerExprPlanner {
    fn plan_scalar(
        &self,
        mut expr: RawScalarExpr,
        schema: &DFSchema,
    ) -> Result<PlannerResult<RawScalarExpr>> {
        let kind = expr
            .func
            .inner()
            .downcast_ref::<LlmMarkerUdf>()
            .map(|marker| marker.kind);
        let options_index = kind
            .map(|kind| config_args(kind, expr.args.len())[1].0)
            .or_else(|| {
                expr.func
                    .inner()
                    .downcast_ref::<transform::TransformMarker>()?
                    .options_index(expr.args.len())
            });
        if let Some(options) = options_index.and_then(|index| expr.args.get_mut(index))
            && !matches!(options, Expr::Literal(..))
            && !options.any_column_refs()
            && !options.contains_outer()
            && !options.exists(|expr| {
                Ok(matches!(expr, Expr::ScalarFunction(function)
                if function.func.signature().volatility != Volatility::Immutable))
            })?
        {
            // The SQL planner needs the output type before the optimizer folds arguments.
            let simplifier = ExprSimplifier::new(
                SimplifyContext::builder()
                    .with_schema(Arc::new(schema.clone()))
                    .build(),
            );
            if let Ok(folded @ Expr::Literal(..)) = simplifier
                .coerce(options.clone(), schema)
                .and_then(|expr| simplifier.simplify(expr))
                && (kind != Some(TaskKind::Chat)
                    || literal_string(&folded, TaskKind::Chat, "options_json")
                        .and_then(|json| LlmOptions::parse(json, TaskKind::Chat))
                        .is_ok_and(
                            |ParsedOptions {
                                 options, schema, ..
                             }| {
                                options.on_error == OnError::Envelope || schema.is_some()
                            },
                        ))
            {
                *options = folded;
            }
        }
        Ok(PlannerResult::Original(expr))
    }
}

/// Logical extension that appends an LLM inference result to each input row.
#[derive(Debug, Eq, PartialEq, Hash)]
pub struct LlmNode {
    input: LogicalPlan,
    prompt_expr: Expr,
    secondary: Option<SecondaryExpr>,
    kind: TaskKind,
    model: String,
    options_json: String,
    output_col: String,
    schema: DFSchemaRef,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash, PartialOrd)]
enum SecondaryExpr {
    Media(Expr),
    Candidate(Expr),
}

impl SecondaryExpr {
    fn expr(&self) -> &Expr {
        match self {
            Self::Media(expr) | Self::Candidate(expr) => expr,
        }
    }

    fn with_expr(&self, expr: Expr) -> Self {
        match self {
            Self::Media(_) => Self::Media(expr),
            Self::Candidate(_) => Self::Candidate(expr),
        }
    }
}

impl PartialOrd for LlmNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (
            &self.input,
            &self.prompt_expr,
            &self.secondary,
            self.kind,
            &self.model,
            &self.options_json,
            &self.output_col,
        )
            .partial_cmp(&(
                &other.input,
                &other.prompt_expr,
                &other.secondary,
                other.kind,
                &other.model,
                &other.options_json,
                &other.output_col,
            ))
            .filter(|ordering| *ordering != Ordering::Equal || self == other)
    }
}

impl LlmNode {
    /// Returns the input plan.
    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    /// Returns the expression that produces the prompt for each row.
    pub fn prompt_expr(&self) -> &Expr {
        &self.prompt_expr
    }

    /// Returns the model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the validated, canonical JSON options.
    pub fn options_json(&self) -> &str {
        &self.options_json
    }

    /// Returns the name of the appended result column.
    pub fn output_col(&self) -> &str {
        &self.output_col
    }

    pub(super) fn task_kind(&self) -> TaskKind {
        self.kind
    }

    pub(super) fn media_expr(&self) -> Option<&Expr> {
        match &self.secondary {
            Some(SecondaryExpr::Media(expr)) => Some(expr),
            _ => None,
        }
    }

    pub(super) fn candidate_expr(&self) -> Option<&Expr> {
        match &self.secondary {
            Some(SecondaryExpr::Candidate(expr)) => Some(expr),
            _ => None,
        }
    }

    fn try_new(
        input: LogicalPlan,
        prompt_expr: Expr,
        secondary: Option<SecondaryExpr>,
        kind: TaskKind,
        model: String,
        options_json: String,
        output_field: FieldRef,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let output_col = output_field.name().clone();
        let output_schema =
            DFSchema::from_unqualified_fields(vec![output_field].into(), HashMap::new())?;
        let schema = input_schema
            .join(&output_schema)?
            .with_functional_dependencies(
                input_schema.functional_dependencies().clone(),
            )?;
        Ok(Self {
            input,
            prompt_expr,
            secondary,
            kind,
            model,
            options_json,
            output_col,
            schema: Arc::new(schema),
        })
    }
}

impl UserDefinedLogicalNodeCore for LlmNode {
    fn name(&self) -> &str {
        "LlmProject"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        std::iter::once(self.prompt_expr.clone())
            .chain(self.secondary.as_ref().map(|input| input.expr().clone()))
            .collect()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LlmProject: model={}, output={}",
            self.model, self.output_col
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        let mut exprs = exprs.into_iter();
        let inputs: Result<[_; 1], _> = inputs.try_into();
        let (Some(prompt_expr), Ok([input])) = (exprs.next(), inputs) else {
            return internal_err!(
                "LlmProject requires one prompt expression and one input"
            );
        };
        let second = exprs.next();
        if second.is_some() != self.secondary.is_some() || exprs.next().is_some() {
            return internal_err!(
                "LlmProject received an unexpected number of expressions"
            );
        }
        Self::try_new(
            input,
            prompt_expr,
            self.secondary
                .as_ref()
                .zip(second)
                .map(|(input, expr)| input.with_expr(expr)),
            self.kind,
            self.model.clone(),
            self.options_json.clone(),
            Arc::clone(self.schema.fields().last().unwrap()),
        )
    }

    fn prevent_predicate_push_down_columns(&self) -> HashSet<String> {
        HashSet::from([self.output_col.clone()])
    }

    fn necessary_children_exprs(
        &self,
        output_columns: &[usize],
    ) -> Option<Vec<Vec<usize>>> {
        let schema = self.input.schema();
        let mut required = output_columns
            .iter()
            .copied()
            .filter(|index| *index < schema.fields().len())
            .collect::<BTreeSet<_>>();
        for expr in std::iter::once(&self.prompt_expr)
            .chain(self.secondary.as_ref().map(SecondaryExpr::expr))
        {
            for column in expr.column_refs() {
                required.insert(schema.index_of_column(column).ok()?);
            }
        }
        Some(vec![required.into_iter().collect()])
    }

    fn bypass_if_unused(&self, required_columns: &[usize]) -> Option<&LogicalPlan> {
        // An unused output skips inference and evaluation of its prompt,
        // including any volatile subexpressions.
        let output_index = self.input.schema().fields().len();
        (!required_columns.contains(&output_index)).then_some(&self.input)
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }
}

fn marker(expr: &Expr) -> Option<(&ScalarFunction, TaskKind)> {
    match expr {
        Expr::ScalarFunction(call) => call
            .func
            .inner()
            .downcast_ref::<LlmMarkerUdf>()
            .map(|marker| (call, marker.kind)),
        _ => None,
    }
}

fn validate_usage(plan: &LogicalPlan) -> Result<bool> {
    let projection = matches!(plan, LogicalPlan::Projection(_));
    let mut found = false;
    plan.apply_expressions(|root| {
        root.apply(|expr| {
            if expr.short_circuits() {
                let mut function = None;
                if expr.exists(|child| {
                    function = match child {
                        Expr::ScalarFunction(call) if marker(child).is_some()
                            || transform::marker(call).is_some() => Some(call.func.name().to_owned()),
                        _ => None,
                    };
                    Ok(function.is_some())
                })? {
                    return plan_err!("{}() is not supported inside CASE, AND/OR, or COALESCE short-circuit expressions", function.unwrap());
                }
                return Ok(TreeNodeRecursion::Jump);
            }
            if let Some((call, kind)) = marker(expr) {
                if !projection {
                    return plan_err!("{}() can only be used in a projection", kind.function());
                }
                for (index, name) in config_args(kind, call.args.len()) {
                    if call.args.get(index).is_some_and(|arg| {
                        arg.any_column_refs() || arg.contains_outer() || arg.is_volatile()
                    }) {
                        return constant_string_error(kind, name);
                    }
                }
                found = true;
            } else if let Expr::ScalarFunction(call) = expr
                && let Some(marker) = transform::marker(call)
            {
                if !projection {
                    return plan_err!("{}() can only be used in a projection", call.func.name());
                }
                if let Some(index) = marker.options_index(call.args.len())
                    && (call.args[index].any_column_refs()
                        || call.args[index].contains_outer()
                        || call.args[index].is_volatile())
                {
                    return marker.options_error();
                }
                found = true;
            }
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(found)
}

// Validate before simplification can erase a dead CASE/AND/OR branch or fold away
// other evidence of an unsupported context. Extraction still runs after folding.
#[derive(Debug)]
pub(super) struct ValidateLlm;

impl AnalyzerRule for ValidateLlm {
    fn name(&self) -> &str {
        "validate_llm_usage"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.apply_with_subqueries(|plan| {
            validate_usage(plan)?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(plan)
    }
}

#[derive(Debug)]
pub(super) struct LlmProjectRule {
    next_column: AtomicU64,
    registry: LlmProviderRegistry,
}

impl LlmProjectRule {
    pub(super) fn new(registry: LlmProviderRegistry) -> Self {
        Self {
            next_column: AtomicU64::new(0),
            registry,
        }
    }
}

impl OptimizerRule for LlmProjectRule {
    fn name(&self) -> &str {
        "extract_llm_project"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if !validate_usage(&plan)? {
            return Ok(Transformed::no(plan));
        }
        let names = NamePreserver::new_for_projection();
        let LogicalPlan::Projection(projection) = plan else {
            return internal_err!("Validated llm() call outside a projection");
        };

        let mut input = projection.input;
        // Match by expression equality without storing Expr as a map key. The
        // cache is scoped to the inference calls in this projection.
        let mut extracted = Vec::new();
        let mut exprs = Vec::with_capacity(projection.expr.len());
        for expr in projection.expr {
            let name = names.save(&expr);
            let rewritten = expr.transform_up(|expr| {
                if let Expr::ScalarFunction(call) = &expr
                    && transform::marker(call).is_some()
                {
                    let output = transform::extract(
                        call,
                        &mut input,
                        &projection.schema,
                        &self.next_column,
                    )?;
                    return Ok(Transformed::yes(output));
                }
                let Some((_, kind)) = marker(&expr) else {
                    return Ok(Transformed::no(expr));
                };
                let Expr::ScalarFunction(ScalarFunction { args, .. }) = expr else {
                    unreachable!("marker is a scalar function")
                };
                let (prompt, second, model, options) = match (kind, args.len()) {
                    (TaskKind::Vision | TaskKind::Rerank | TaskKind::Embed, 4) => {
                        let Ok([prompt, media, model, options]): Result<[_; 4], _> =
                            args.try_into()
                        else {
                            unreachable!("arity was checked")
                        };
                        (prompt, Some(media), model, options)
                    }
                    (TaskKind::Vision, 3) => {
                        let Ok([prompt, media, model]): Result<[_; 3], _> =
                            args.try_into()
                        else {
                            unreachable!("arity was checked")
                        };
                        (
                            prompt,
                            Some(media),
                            model,
                            Expr::Literal(ScalarValue::from("{}"), None),
                        )
                    }
                    (TaskKind::Chat | TaskKind::Embed, 3) => {
                        let Ok([prompt, model, options]): Result<[_; 3], _> =
                            args.try_into()
                        else {
                            unreachable!("arity was checked")
                        };
                        (prompt, None, model, options)
                    }
                    _ => {
                        return plan_err!(
                            "Incorrect number of arguments for {}()",
                            kind.function()
                        );
                    }
                };
                let model = literal_string(&model, kind, "model")?.to_owned();
                let ParsedOptions {
                    options: typed_options,
                    canonical: options,
                    schema,
                    candidate_type,
                } = LlmOptions::parse(
                    literal_string(&options, kind, "options_json")?,
                    kind,
                )?;
                let secondary = match second {
                    Some(expr) if kind == TaskKind::Rerank => {
                        let (_, field) = expr.to_field(input.schema().as_ref())?;
                        if is_rerank_media(field.as_ref(), candidate_type)? {
                            Some(SecondaryExpr::Media(expr))
                        } else {
                            Some(SecondaryExpr::Candidate(expr))
                        }
                    }
                    Some(expr) => Some(SecondaryExpr::Media(expr)),
                    None => None,
                };
                self.registry.resolve(typed_options.provider.as_deref())?;
                let reusable = typed_options.deduplicate.unwrap_or(true)
                    && !prompt.is_volatile()
                    && !secondary
                        .as_ref()
                        .is_some_and(|input| input.expr().is_volatile());
                if reusable
                    && let Some((_, _, _, _, _, output)) = extracted.iter().find(
                        |(
                            prior_kind,
                            prior_prompt,
                            prior_secondary,
                            prior_model,
                            prior_options,
                            _,
                        )| {
                            prior_kind == &kind
                                && prior_prompt == &prompt
                                && prior_secondary == &secondary
                                && prior_model == &model
                                && prior_options == &options
                        },
                    )
                {
                    return Ok(Transformed::yes(Expr::Column(Column::from_name(output))));
                }

                let output = loop {
                    let id = self.next_column.fetch_add(1, AtomicOrdering::Relaxed);
                    let candidate = format!("__df_llm_{id}");
                    if input
                        .schema()
                        .fields()
                        .iter()
                        .chain(projection.schema.fields())
                        .all(|field| field.name() != &candidate)
                    {
                        break candidate;
                    }
                };
                if reusable {
                    extracted.push((
                        kind,
                        prompt.clone(),
                        secondary.clone(),
                        model.clone(),
                        options.clone(),
                        output.clone(),
                    ));
                }
                let has_media = matches!(secondary, Some(SecondaryExpr::Media(_)));
                input = Arc::new(LogicalPlan::Extension(Extension {
                    node: Arc::new(LlmNode::try_new(
                        input.as_ref().clone(),
                        prompt,
                        secondary,
                        kind,
                        model,
                        options,
                        typed_options.output_field(
                            kind,
                            has_media,
                            &output,
                            schema.as_ref(),
                        )?,
                    )?),
                }));
                Ok(Transformed::yes(Expr::Column(Column::from_name(output))))
            })?;
            exprs.push(name.restore(rewritten.data));
        }

        Ok(Transformed::yes(LogicalPlan::Projection(
            Projection::try_new_with_schema(exprs, input, projection.schema)?,
        )))
    }
}

fn literal_string<'a>(expr: &'a Expr, kind: TaskKind, name: &str) -> Result<&'a str> {
    match expr {
        Expr::Literal(value, _) => required_string(value, kind, name),
        _ => constant_string_error(kind, name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_common::DataFusionError;

    fn result_field(kind: TaskKind, json: &str) -> Result<FieldRef> {
        let udf = LlmMarkerUdf::new(kind);
        let model = ScalarValue::from("model");
        let options = ScalarValue::from(json);
        let mut names = vec!["text", "model", "options"];
        let mut scalars = vec![None, Some(&model), Some(&options)];
        if kind == TaskKind::Vision {
            names.insert(1, "media");
            scalars.insert(1, None);
        }
        let arg_fields: Vec<_> = names
            .into_iter()
            .map(|name| Arc::new(Field::new(name, DataType::Utf8, true)))
            .collect();
        udf.return_field_from_args(ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &scalars,
        })
    }

    #[test]
    fn response_schema_derives_nested_arrow_types_in_declaration_order() {
        let schema = r#"{"response_schema":{
            "type":"object",
            "properties":{
                "total":{"type":"integer"},
                "state":{"enum":["on","off"],"type":"string"},
                "flag":{"type":["null","boolean"]},
                "events":{"type":"array","items":{
                    "type":"object",
                    "properties":{"when":{"type":"number"},"label":{"type":"string"}},
                    "required":["label"]
                }}
            },
            "required":["events","flag","total"],
            "additionalProperties":false
        }}"#;
        let events = DataType::Struct(
            vec![
                Field::new("when", DataType::Float64, true),
                Field::new("label", DataType::Utf8, false),
            ]
            .into(),
        );
        let expected = DataType::Struct(
            vec![
                Field::new("total", DataType::Int64, false),
                Field::new("state", DataType::Utf8, true),
                Field::new("flag", DataType::Boolean, true),
                Field::new(
                    "events",
                    DataType::List(Arc::new(Field::new_list_field(events, false))),
                    false,
                ),
            ]
            .into(),
        );
        for kind in [TaskKind::Chat, TaskKind::Vision] {
            let field = result_field(kind, schema).unwrap();
            assert_eq!(field.data_type(), &expected);
            assert!(field.is_nullable());
        }
    }

    #[test]
    fn response_schema_rejects_unsupported_or_malformed_schemas() {
        for (property, keyword) in [
            (r#"{"type":"string","anyOf":[]}"#, "anyOf"),
            (r#"{"type":"string","oneOf":[]}"#, "oneOf"),
            (r#"{"type":"string","allOf":[]}"#, "allOf"),
            (r##"{"$ref":"#/$defs/type"}"##, "$ref"),
            (
                r#"{"type":"object","patternProperties":{}}"#,
                "patternProperties",
            ),
            (r#"{"type":"null"}"#, "null"),
            (r#"{"type":["string","integer"]}"#, "type"),
            (
                r#"{"type":"array","items":[{"type":"string"}]}"#,
                "response_schema",
            ),
            (
                r#"{"type":"object","properties":{},"additionalProperties":true}"#,
                "additionalProperties",
            ),
            (r#"{"type":"boolean","enum":["x"]}"#, "enum"),
            (r#"{"type":"string","required":["other"]}"#, "required"),
            (
                r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["unknown"]}"#,
                "required",
            ),
        ] {
            let json = format!(
                r#"{{"response_schema":{{"type":"object","properties":{{"field":{property}}}}}}}"#,
            );
            let error = result_field(TaskKind::Chat, &json).unwrap_err();
            assert!(
                matches!(error, DataFusionError::Plan(ref message) if message.contains(keyword)),
                "{error} for {property}"
            );
        }
        for schema in [
            "null",
            r#"{"type":"object","properties":{}}"#,
            r#"{"type":["object","null"],"properties":{"a":{"type":"integer"}}}"#,
            r#"{"type":"string"}"#,
        ] {
            let error = result_field(
                TaskKind::Chat,
                &format!(r#"{{"response_schema":{schema}}}"#),
            )
            .unwrap_err();
            assert!(
                matches!(error, DataFusionError::Plan(ref message) if message.contains("response_schema")),
                "{error} for {schema}"
            );
        }
    }

    #[test]
    fn embed_rejects_response_schema_at_planning() {
        let error = result_field(
            TaskKind::Embed,
            r#"{"dimension":2,"response_schema":{"type":"object","properties":{"x":{"type":"string"}}}}"#,
        )
        .unwrap_err();
        assert!(
            matches!(error, DataFusionError::Plan(message) if message.contains("embed()") && message.contains("response_schema"))
        );
    }

    #[test]
    fn response_schema_bounds_depth_and_total_properties() {
        let object = |children: &str| {
            format!(r#"{{"type":"object","properties":{{{children}}}}}"#)
        };
        let depth = (0..16).fold(r#"{"type":"string"}"#.to_owned(), |schema, _| {
            object(&format!(r#""nested":{schema}"#))
        });
        let wide = (0..513)
            .map(|i| format!(r#""f{i}":{{"type":"boolean"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        for (schema, limit) in [
            (depth, "16"),
            (object(&wide), ""), // A single object at this width remains valid.
            (
                object(&format!(
                    r#""left":{},"right":{}"#,
                    object(&wide),
                    object(&wide)
                )),
                "1024",
            ),
        ] {
            let result = result_field(
                TaskKind::Chat,
                &format!(r#"{{"response_schema":{schema}}}"#),
            );
            if limit.is_empty() {
                result.unwrap();
            } else {
                assert!(
                    matches!(result, Err(DataFusionError::Plan(message)) if message.contains(limit)),
                    "expected a planning limit of {limit}"
                );
            }
        }
    }

    #[test]
    fn embedding_result_requires_an_explicit_bounded_dimension() {
        let udf = LlmMarkerUdf::new(TaskKind::Embed);
        let model = ScalarValue::from("model");
        let arg_fields = ["text", "model", "options"]
            .map(|name| Arc::new(Field::new(name, DataType::Utf8, true)));
        for json in ["{}", r#"{"dimension":0}"#, r#"{"dimension":1048577}"#] {
            let options = ScalarValue::from(json);
            let error = udf
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &arg_fields,
                    scalar_arguments: &[None, Some(&model), Some(&options)],
                })
                .unwrap_err();
            assert!(
                matches!(error, DataFusionError::Plan(message) if message.contains("dimension"))
            );
        }
        let options = ScalarValue::from(r#"{"dimension":1024}"#);
        let field = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, Some(&model), Some(&options)],
            })
            .unwrap();
        assert_eq!(
            field.data_type(),
            &DataType::FixedSizeList(
                Arc::new(Field::new_list_field(DataType::Float32, false)),
                1024,
            )
        );
    }
}
