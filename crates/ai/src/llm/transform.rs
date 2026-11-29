// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{self, Debug};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, LazyLock};

use arrow::array::{ArrayRef, BinaryBuilder};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::stats::{ColumnStatistics, Precision};
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, DataFusionError, Result, ScalarValue, Statistics,
    exec_err, internal_err, plan_err,
};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{
    ColumnarValue, Expr, ExprSchemable, Extension, LogicalPlan, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, UserDefinedLogicalNode,
    UserDefinedLogicalNodeCore, Volatility,
};
use datafusion_physical_expr::expressions::Column as PhysicalColumn;
use datafusion_physical_expr::{
    EquivalenceProperties, PhysicalExpr, create_physical_expr,
};
use datafusion_physical_plan::execution_plan::CardinalityEffect;
use datafusion_physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{
    ChildStats, ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
    LimitBehavior, PlanProperties, ReplaceChildrenOptions, StatisticsArgs,
    apply_expression_roots,
};
use datafusion_session::Session;
use futures::stream::{StreamExt, TryStreamExt, iter, try_unfold};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use tokio::sync::Semaphore;

use super::image_ops::{ImageCrop, ImageGrid, ImageTranscode};
use super::logical::{is_binary, is_media_ref, media_item};
use super::stream::{
    MediaSource, configured_media_resolver, has_value, media_list_at, output_envelope,
};
use super::{CancellationToken, LlmBackendError, OnError};
use crate::mp4::clip_op::Mp4Clip;
use crate::{
    AiErrorType, CheckpointOutputColumn, CheckpointableTarget, MediaResolver,
    ResolvedMedia,
};

const MAX_ITEM_BYTES: u64 = 32 << 20;
const MAX_ROW_BYTES: u64 = 128 << 20;
const MAX_MEDIA_SLOTS: usize = 4096;
// Bound retained results and keep Binary offsets below i32::MAX even for worst-case rows.
const OUTPUT_BATCH_ROWS: usize = 16;
const DEFAULT_INFLIGHT: usize = 4;

pub(super) const OUTPUT_MIME_KEY: &str = "df.media.mime";

#[derive(Debug, Clone, Copy)]
pub(crate) enum ScalarArgument {
    Integer,
    Number,
}

pub(crate) struct OpOptions {
    pub(crate) arguments: Vec<ScalarValue>,
    // Null media slots are excluded from the bytes passed to the op. Retain
    // their original positions for operations such as a camera grid.
    pub(super) media_positions: Vec<usize>,
    pub(super) media_slots: usize,
    pub(super) cancel: CancellationToken,
}

impl OpOptions {
    #[cfg(test)]
    pub(super) fn for_test(
        arguments: Vec<ScalarValue>,
        media_slots: usize,
        media_positions: Vec<usize>,
    ) -> Self {
        Self {
            arguments,
            media_positions,
            media_slots,
            cancel: CancellationToken::new(),
        }
    }

    pub(super) fn check_cancelled(&self) -> Result<()> {
        check_cancelled(&self.cancel)
    }
}

pub(super) fn check_cancelled(token: &CancellationToken) -> Result<()> {
    if token.is_cancelled() {
        return exec_err!("media transform cancelled");
    }
    Ok(())
}

pub(crate) trait MediaTransformOp: Debug + Send + Sync {
    fn name(&self) -> &'static str;
    fn output_mime(&self, inputs: &[ResolvedMedia]) -> &'static str;

    /// A MIME type that can be carried on the output field before any rows run.
    fn fixed_output_mime(&self) -> Option<&'static str> {
        None
    }

    /// Pure synchronous CPU work. The executor calls this in a blocking task.
    fn apply(
        &self,
        inputs: Vec<ResolvedMedia>,
        options: &OpOptions,
    ) -> Result<ResolvedMedia>;

    /// The media argument is first, followed by these per-row scalar arguments.
    fn scalar_arguments(&self) -> &'static [ScalarArgument] {
        &[]
    }

    fn accepts_list(&self) -> bool {
        false
    }

    fn null_options_use_default(&self) -> bool {
        false
    }

    /// Validate constant SQL options and return an operator configured with them.
    fn configure(&self, options: Value) -> Result<Arc<dyn MediaTransformOp>>;
}

fn builtin_ops() -> Vec<Arc<dyn MediaTransformOp>> {
    vec![
        Arc::new(ImageCrop::default()),
        Arc::new(ImageGrid::default()),
        Arc::new(ImageTranscode::default()),
        Arc::new(Mp4Clip::default()),
    ]
}

static BUILTIN_OPS: LazyLock<Vec<Arc<dyn MediaTransformOp>>> = LazyLock::new(builtin_ops);

pub(crate) fn deserialize_options<T: DeserializeOwned>(
    name: &str,
    options: Value,
) -> Result<T> {
    serde_json::from_value(options).map_err(|error| {
        DataFusionError::Plan(format!("invalid {name}() options_json: {error}"))
    })
}

#[derive(Debug)]
struct TransformConfig {
    op: Arc<dyn MediaTransformOp>,
    on_error: OnError,
    inflight_limit: usize,
}

impl TransformConfig {
    fn parse(op: &dyn MediaTransformOp, json: &str) -> Result<Self> {
        let name = op.name();
        let mut options: Map<String, Value> =
            serde_json::from_str(json).map_err(|error| {
                DataFusionError::Plan(format!("invalid {name}() options_json: {error}"))
            })?;
        let on_error = match options.remove("on_error") {
            Some(value) if value == "fail" => OnError::Raise,
            Some(value) if value == "null" => OnError::Ignore,
            Some(value) => deserialize_options(name, value)?,
            None => OnError::default(),
        };
        let inflight_limit = match options.remove("inflight_limit") {
            Some(value) => deserialize_options(name, value)?,
            None => DEFAULT_INFLIGHT,
        };
        if !(1..=Semaphore::MAX_PERMITS).contains(&inflight_limit) {
            return plan_err!(
                "{name}() inflight_limit must be between 1 and Semaphore::MAX_PERMITS"
            );
        }
        Ok(Self {
            op: op.configure(Value::Object(options))?,
            on_error,
            inflight_limit,
        })
    }

    fn output_field(&self, name: &str) -> Result<FieldRef> {
        let mut field = if self.on_error == OnError::Envelope {
            AiErrorType::new(DataType::Binary).field(name, false)?
        } else {
            Field::new(name, DataType::Binary, true)
        };
        if let Some(mime) = self.op.fixed_output_mime() {
            field.metadata_mut().insert(OUTPUT_MIME_KEY, mime);
        }
        Ok(Arc::new(field))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct TransformMarker {
    name: &'static str,
    signature: Signature,
}

pub(super) fn marker_udfs() -> impl Iterator<Item = Arc<ScalarUDF>> {
    BUILTIN_OPS.iter().map(|op| {
        Arc::new(ScalarUDF::from(TransformMarker {
            name: op.name(),
            signature: Signature::user_defined(Volatility::Volatile),
        }))
    })
}

pub(super) fn marker(call: &ScalarFunction) -> Option<&TransformMarker> {
    call.func.inner().downcast_ref()
}

fn builtin_op(name: &str) -> &dyn MediaTransformOp {
    BUILTIN_OPS
        .iter()
        .find(|op| op.name() == name)
        .expect("markers are only registered for built-in operations")
        .as_ref()
}

impl TransformMarker {
    fn op(&self) -> &dyn MediaTransformOp {
        builtin_op(self.name)
    }

    pub(super) fn options_index(&self, arg_count: usize) -> Option<usize> {
        let index = 1 + self.op().scalar_arguments().len();
        (arg_count == index + 1).then_some(index)
    }

    fn check_arity(&self, arg_count: usize) -> Result<()> {
        let required = 1 + self.op().scalar_arguments().len();
        if arg_count != required && arg_count != required + 1 {
            return plan_err!(
                "{}() requires {required} arguments and optional options_json",
                self.name
            );
        }
        Ok(())
    }

    fn validate_media(&self, field: &Field) -> Result<()> {
        let item = media_item(field);
        let valid_shape = self.op().accepts_list() != std::ptr::eq(item, field);
        let kind = item.data_type();
        if field.data_type().is_null()
            || valid_shape
                && (is_binary(kind)
                    || kind.is_string()
                    || kind.is_null()
                    || is_media_ref(item))
        {
            return Ok(());
        }
        let expected = if self.op().accepts_list() {
            "a List, LargeList, or FixedSizeList of Binary, URI or df.media_ref v1"
        } else {
            "a Binary, string URI or df.media_ref v1 field"
        };
        plan_err!(
            "{}() media must be {expected}, got {}",
            self.name,
            field.data_type()
        )
    }

    pub(super) fn options_error<T>(&self) -> Result<T> {
        plan_err!(
            "{}() options_json must be a non-NULL constant string",
            self.name
        )
    }

    fn literal_options<'a>(&self, value: &'a ScalarValue) -> Result<&'a str> {
        match value {
            ScalarValue::Utf8(Some(json))
            | ScalarValue::LargeUtf8(Some(json))
            | ScalarValue::Utf8View(Some(json)) => Ok(json),
            value if value.is_null() && self.op().null_options_use_default() => Ok("{}"),
            _ => self.options_error(),
        }
    }
}

impl ScalarUDFImpl for TransformMarker {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        self.check_arity(types.len())?;
        // Preserve the original media type and Arrow extension metadata.
        let mut coerced = types.to_vec();
        for (kind, expected) in coerced[1..].iter_mut().zip(self.op().scalar_arguments())
        {
            if kind.is_integer() {
                *kind = DataType::Int64;
            } else if kind.is_numeric() && matches!(expected, ScalarArgument::Number) {
                *kind = DataType::Float64;
            } else if !kind.is_null() {
                return plan_err!(
                    "{}() requires {:?} scalar arguments, got {kind}",
                    self.name,
                    expected
                );
            }
        }
        if let Some(index) = self.options_index(types.len())
            && !types[index].is_string()
            && !types[index].is_null()
        {
            return self.options_error();
        }
        Ok(coerced)
    }

    fn return_type(&self, _types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Binary)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        self.check_arity(args.arg_fields.len())?;
        self.validate_media(&args.arg_fields[0])?;
        let json = self
            .options_index(args.arg_fields.len())
            .and_then(|index| args.scalar_arguments.get(index).copied().flatten())
            .map(|value| self.literal_options(value))
            .transpose()?
            .unwrap_or("{}");
        TransformConfig::parse(self.op(), json)?.output_field(self.name)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!(
            "{}() must be planned as a MediaTransform operator",
            self.name
        )
    }
}

#[derive(Debug, Eq, PartialEq, Hash)]
pub(super) struct MediaTransformNode {
    input: LogicalPlan,
    op: &'static str,
    inputs: Vec<Expr>,
    options_json: String,
    output_col: String,
    schema: DFSchemaRef,
}

impl MediaTransformNode {
    fn try_new(
        input: LogicalPlan,
        op: &'static str,
        inputs: Vec<Expr>,
        options_json: String,
        output: FieldRef,
    ) -> Result<Self> {
        let output_col = output.name().clone();
        let output =
            DFSchema::from_unqualified_fields(vec![output].into(), HashMap::new())?;
        let schema = input.schema().join(&output)?.with_functional_dependencies(
            input.schema().functional_dependencies().clone(),
        )?;
        Ok(Self {
            input,
            op,
            inputs,
            options_json,
            output_col,
            schema: Arc::new(schema),
        })
    }
}

impl PartialOrd for MediaTransformNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (
            &self.input,
            &self.op,
            &self.inputs,
            &self.options_json,
            &self.output_col,
        )
            .partial_cmp(&(
                &other.input,
                &other.op,
                &other.inputs,
                &other.options_json,
                &other.output_col,
            ))
            .filter(|ordering| *ordering != Ordering::Equal || self == other)
    }
}

impl UserDefinedLogicalNodeCore for MediaTransformNode {
    fn name(&self) -> &str {
        "MediaTransform"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        self.inputs.clone()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MediaTransform: op={}, output={}",
            self.op, self.output_col
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        let Ok([input]): Result<[_; 1], _> = inputs.try_into() else {
            return internal_err!("MediaTransform requires one input plan");
        };
        if exprs.len() != self.inputs.len() {
            return internal_err!(
                "MediaTransform received an unexpected number of expressions"
            );
        }
        Self::try_new(
            input,
            self.op,
            exprs,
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
        for expr in &self.inputs {
            for column in expr.column_refs() {
                required.insert(schema.index_of_column(column).ok()?);
            }
        }
        Some(vec![required.into_iter().collect()])
    }

    fn bypass_if_unused(&self, required_columns: &[usize]) -> Option<&LogicalPlan> {
        (!required_columns.contains(&self.input.schema().fields().len()))
            .then_some(&self.input)
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }
}

/// Extracts one transform when the shared AI projection rewrite visits it.
pub(super) fn extract(
    call: &ScalarFunction,
    input: &mut Arc<LogicalPlan>,
    projection_schema: &DFSchema,
    next_column: &AtomicU64,
) -> Result<Expr> {
    let marker = marker(call).expect("extract only receives a transform marker");
    let op = marker.op();
    let name = op.name();
    marker.check_arity(call.args.len())?;
    let required = 1 + op.scalar_arguments().len();
    let json = match call.args.get(required) {
        Some(Expr::Literal(value, _)) => marker.literal_options(value)?,
        Some(_) => return marker.options_error(),
        None => "{}",
    };
    let config = TransformConfig::parse(op, json)?;
    let (_, field) = call.args[0].to_field(input.schema())?;
    marker.validate_media(&field)?;

    let output_col = loop {
        let id = next_column.fetch_add(1, AtomicOrdering::Relaxed);
        let candidate = format!("__df_media_transform_{id}");
        if input
            .schema()
            .fields()
            .iter()
            .chain(projection_schema.fields())
            .all(|field| field.name() != &candidate)
        {
            break candidate;
        }
    };
    let output = config.output_field(&output_col)?;
    *input = Arc::new(LogicalPlan::Extension(Extension {
        node: Arc::new(MediaTransformNode::try_new(
            input.as_ref().clone(),
            name,
            call.args[..required].to_vec(),
            json.to_owned(),
            output,
        )?),
    }));
    Ok(Expr::Column(Column::from_name(output_col)))
}

/// Plans the media transform nodes emitted by the AI projection optimizer.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn plan_media_transform(
    node: &dyn UserDefinedLogicalNode,
    logical_inputs: &[&LogicalPlan],
    physical_inputs: &[Arc<dyn ExecutionPlan>],
    session: &dyn Session,
    planning_context: &PhysicalPlanningContext,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(node) = node.as_any().downcast_ref::<MediaTransformNode>() else {
        return Ok(None);
    };
    let ([logical_input], [input]) = (logical_inputs, physical_inputs) else {
        return internal_err!("MediaTransform requires one input plan");
    };
    let expressions = node
        .inputs
        .iter()
        .map(|expr| {
            create_physical_expr(
                expr,
                logical_input.schema(),
                session.execution_props(),
                planning_context,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let config = TransformConfig::parse(builtin_op(node.op), &node.options_json)?;
    let slots = Arc::new(Semaphore::new(config.inflight_limit));
    Ok(Some(Arc::new(MediaTransformExec::new(
        Arc::clone(input),
        expressions.into(),
        Arc::new(config),
        slots,
        Arc::clone(node.schema.fields().last().unwrap()),
    ))))
}

#[derive(Debug)]
pub(super) struct MediaTransformExec {
    input: Arc<dyn ExecutionPlan>,
    expressions: Arc<[Arc<dyn PhysicalExpr>]>,
    config: Arc<TransformConfig>,
    slots: Arc<Semaphore>,
    output_field: FieldRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl MediaTransformExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        expressions: Arc<[Arc<dyn PhysicalExpr>]>,
        config: Arc<TransformConfig>,
        slots: Arc<Semaphore>,
        output_field: FieldRef,
    ) -> Self {
        let input_schema = input.schema();
        let fields = input_schema
            .fields()
            .iter()
            .cloned()
            .chain(std::iter::once(Arc::clone(&output_field)))
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            input_schema.metadata().clone(),
        ));
        let child = input.properties();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new_with_orderings(
                schema,
                child.output_ordering().cloned(),
            ),
            child.output_partitioning().clone(),
            child.emission_type,
            child.boundedness,
        ));
        Self {
            input,
            expressions,
            config,
            slots,
            output_field,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for MediaTransformExec {
    fn fmt_as(
        &self,
        _kind: DisplayFormatType,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(
            f,
            "MediaTransformExec: op={}, output={}",
            self.config.op.name(),
            self.output_field.name()
        )
    }
}

impl CheckpointableTarget for MediaTransformExec {
    fn passthrough_column_count(&self) -> usize {
        self.input.schema().fields().len()
    }

    fn ai_output_columns(&self) -> Vec<CheckpointOutputColumn> {
        vec![CheckpointOutputColumn {
            index: self.passthrough_column_count(),
            name: self.output_field.name().clone(),
            is_error_envelope: self.config.on_error == OnError::Envelope,
        }]
    }

    fn preserves_input_order(&self) -> bool {
        true
    }
}

impl ExecutionPlan for MediaTransformExec {
    fn name(&self) -> &str {
        "MediaTransformExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.expressions.iter(), f)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok([input]): Result<[_; 1], _> = children.try_into() else {
            return internal_err!("MediaTransformExec requires one input plan");
        };
        let old = self.input.schema();
        let new = input.schema();
        let expressions = if Arc::ptr_eq(&old, &new) {
            Arc::clone(&self.expressions)
        } else {
            self.expressions
                .iter()
                .map(|expr| rebind_columns(Arc::clone(expr), &old, &new))
                .collect::<Result<Vec<_>>>()?
                .into()
        };
        Ok(Arc::new(Self::new(
            input,
            expressions,
            Arc::clone(&self.config),
            Arc::clone(&self.slots),
            Arc::clone(&self.output_field),
        )))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn limit_behavior(&self) -> LimitBehavior {
        LimitBehavior::MoveToInput
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let mut stats = input_stats[0].as_ref().clone();
        stats.total_byte_size = Precision::Absent;
        stats
            .column_statistics
            .push(ColumnStatistics::new_unknown());
        Ok(Arc::new(stats))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let resolver = configured_media_resolver(context.session_config());
        let input = self.input.execute(partition, context)?;
        let batches =
            input
                .map_ok(|rows| {
                    iter((0..rows.num_rows()).step_by(OUTPUT_BATCH_ROWS).map(
                        move |start| {
                            let len = OUTPUT_BATCH_ROWS.min(rows.num_rows() - start);
                            Ok::<_, DataFusionError>(rows.slice(start, len))
                        },
                    ))
                })
                .try_flatten();
        let schema = self.schema();
        let work = TransformWork {
            schema: Arc::clone(&schema),
            expressions: Arc::clone(&self.expressions),
            config: Arc::clone(&self.config),
            slots: Arc::clone(&self.slots),
            resolver,
            cancel: CancellationToken::new(),
            baseline: BaselineMetrics::new(&self.metrics, partition),
            media_reads: MetricBuilder::new(&self.metrics)
                .counter("media_reads", partition),
            transform_errors: MetricBuilder::new(&self.metrics)
                .counter("transform_errors", partition),
            failed_rows: MetricBuilder::new(&self.metrics)
                .counter("failed_rows", partition),
        };
        let guard = work.cancel.clone().drop_guard();
        let stream = try_unfold(
            (batches, work, guard),
            |(mut batches, work, guard)| async move {
                let Some(rows) = batches.try_next().await? else {
                    return Ok(None);
                };
                let output = work.transform_batch(rows).await?;
                work.baseline.record_output(output.num_rows());
                Ok(Some((output, (batches, work, guard))))
            },
        );
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

fn rebind_columns(
    expr: Arc<dyn PhysicalExpr>,
    old: &SchemaRef,
    new: &SchemaRef,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_up(|expr| {
        let Some(column) = expr.downcast_ref::<PhysicalColumn>() else {
            return Ok(Transformed::no(expr));
        };
        let source = &old.fields()[column.index()];
        // The input projection may preserve field identity even when names are
        // ambiguous, as with the two sides of a join.
        let identity = |field: &FieldRef| Arc::ptr_eq(source, field);
        let equal = |field: &FieldRef| source == field;
        let index = unique_index(old, identity)
            .and_then(|_| unique_index(new, identity))
            .or_else(|| unique_index(old, equal).and_then(|_| unique_index(new, equal)));
        match index {
            Some(index) if index == column.index() => Ok(Transformed::no(expr)),
            Some(index) => Ok(Transformed::yes(Arc::new(PhysicalColumn::new(
                source.name(),
                index,
            )) as _)),
            None => plan_err!(
                "MediaTransformExec cannot rebind column '{}' to the replacement input",
                column.name()
            ),
        }
    })
    .data()
}

fn unique_index(schema: &Schema, matches: impl Fn(&FieldRef) -> bool) -> Option<usize> {
    let mut indices = schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(index, field)| matches(field).then_some(index));
    let index = indices.next()?;
    indices.next().is_none().then_some(index)
}

struct TransformWork {
    schema: SchemaRef,
    expressions: Arc<[Arc<dyn PhysicalExpr>]>,
    config: Arc<TransformConfig>,
    slots: Arc<Semaphore>,
    resolver: Option<Arc<dyn MediaResolver>>,
    cancel: CancellationToken,
    baseline: BaselineMetrics,
    media_reads: Count,
    transform_errors: Count,
    failed_rows: Count,
}

impl TransformWork {
    async fn transform_batch(&self, rows: RecordBatch) -> Result<RecordBatch> {
        let mut values = BinaryBuilder::new();
        let mut errors = Vec::with_capacity(rows.num_rows());
        let max_inflight = self.config.inflight_limit.min(OUTPUT_BATCH_ROWS);
        {
            let mut results = iter(0..rows.num_rows())
                .map(|row| self.transform_row(&rows, row))
                .buffered(max_inflight);
            while let Some(result) = results.next().await {
                match result {
                    Ok(Some(resolved)) => {
                        values.append_value(resolved.bytes);
                        errors.push(None);
                    }
                    Ok(None) => {
                        values.append_null();
                        errors.push(None);
                    }
                    Err(error) => {
                        self.failed_rows.add(1);
                        match self.config.on_error {
                            OnError::Raise => {
                                return exec_err!(
                                    "{}() failed: {error}",
                                    self.config.op.name()
                                );
                            }
                            OnError::Log => {
                                log::warn!("{}() failed: {error}", self.config.op.name())
                            }
                            OnError::Ignore | OnError::Envelope => {}
                        }
                        values.append_null();
                        errors.push(Some(error));
                    }
                }
            }
        }
        let mut output: ArrayRef = Arc::new(values.finish());
        if self.config.on_error == OnError::Envelope {
            let DataType::Struct(fields) =
                self.schema.fields().last().unwrap().data_type()
            else {
                return internal_err!(
                    "MediaTransformExec envelope output must be a struct"
                );
            };
            output = output_envelope(fields, output, errors.iter().map(Option::as_ref))?;
        }
        let mut columns = rows.columns().to_vec();
        columns.push(output);
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }

    async fn transform_row(
        &self,
        rows: &RecordBatch,
        row: usize,
    ) -> std::result::Result<Option<ResolvedMedia>, LlmBackendError> {
        tokio::select! {
            biased;
            () = self.cancel.cancelled() => Err(LlmBackendError::Cancelled),
            result = self.process_row(rows.slice(row, 1)) => result.map_err(|error| LlmBackendError::media_error(&error)),
        }
    }

    async fn process_row(&self, row: RecordBatch) -> Result<Option<ResolvedMedia>> {
        // Evaluate one row at a time, including casts, so a bad coordinate
        // expression cannot invalidate otherwise usable neighboring rows.
        let media = self.expressions[0].evaluate(&row)?.into_array(1)?;
        if !has_value(media.as_ref(), 0) {
            return Ok(None);
        }
        let list = media_list_at(media.as_ref(), 0);
        let values = list.as_ref().unwrap_or(&media);
        if values.len() > MAX_MEDIA_SLOTS {
            return exec_err!("media list exceeds {MAX_MEDIA_SLOTS} items");
        }
        let positions = (0..values.len())
            .filter(|&index| has_value(values.as_ref(), index))
            .collect::<Vec<_>>();
        if positions.is_empty() {
            return Ok(None);
        }
        let mut arguments = Vec::with_capacity(self.expressions.len() - 1);
        for expr in &self.expressions[1..] {
            let argument = match expr.evaluate(&row)? {
                ColumnarValue::Scalar(value) => value,
                ColumnarValue::Array(values) => ScalarValue::try_from_array(&values, 0)?,
            };
            if argument.is_null() {
                return Ok(None);
            }
            arguments.push(argument);
        }

        let sources = positions
            .iter()
            .map(|&index| MediaSource::at(values.as_ref(), index, list.is_some()))
            .collect::<Result<Vec<_>>>()?;
        let permit = Arc::clone(&self.slots).acquire_owned().await.map_err(|_| {
            DataFusionError::Execution("media transform semaphore closed".into())
        })?;
        let mut inputs = Vec::with_capacity(sources.len());
        let mut remaining = MAX_ROW_BYTES;
        for source in sources {
            if matches!(source, MediaSource::Reference(_)) && self.resolver.is_some() {
                self.media_reads.add(1);
            }
            let limit = remaining.min(MAX_ITEM_BYTES);
            let resolved = source.resolve(self.resolver.as_deref(), limit).await?;
            if resolved.bytes.len() as u64 > limit {
                return exec_err!(
                    "resolved media exceeds the remaining byte limit {limit}"
                );
            }
            remaining -= resolved.bytes.len() as u64;
            inputs.push(resolved);
        }

        let options = OpOptions {
            arguments,
            media_positions: positions,
            media_slots: values.len(),
            cancel: self.cancel.clone(),
        };
        let op = Arc::clone(&self.config.op);
        let errors = self.transform_errors.clone();
        SpawnedTask::spawn_blocking(move || {
            // A queued task is abortable. A started codec keeps its permit
            // until it exits, even if the input stream has already gone away.
            let _permit = permit;
            options.check_cancelled()?;
            let mime = op.output_mime(&inputs);
            let mut result = op.apply(inputs, &options)?;
            options.check_cancelled()?;
            if result.bytes.len() as u64 > MAX_ITEM_BYTES {
                return exec_err!("transformed media exceeds {MAX_ITEM_BYTES} bytes");
            }
            result.mime = Some(mime.into());
            Ok(Some(result))
        })
        .await
        .unwrap_or_else(|_| exec_err!("media transform task failed"))
        .inspect_err(|_| errors.add(1))
    }
}

#[cfg(all(test, feature = "session"))]
mod tests {
    use arrow::array::{Array, AsArray, BinaryArray};
    use datafusion_physical_plan::collect;

    use super::*;
    use crate::llm::image::panicking_jpeg_fixture;
    use crate::{session_context_with_ai_config, validate_checkpoint_target};

    fn transform_exec(plan: &dyn ExecutionPlan) -> Option<&MediaTransformExec> {
        plan.downcast_ref::<MediaTransformExec>().or_else(|| {
            plan.children()
                .into_iter()
                .find_map(|child| transform_exec(child.as_ref()))
        })
    }

    #[tokio::test]
    async fn decoder_panic_is_a_row_error_and_checkpoint_alignment_is_preserved()
    -> Result<()> {
        const JPEG: &[u8] = include_bytes!("../../tests/fixtures/vision.jpeg");
        let bad = panicking_jpeg_fixture();
        let ctx = session_context_with_ai_config(
            datafusion_execution::config::SessionConfig::new().with_target_partitions(1),
        );
        ctx.register_batch(
            "pictures",
            RecordBatch::try_from_iter([(
                "media",
                Arc::new(BinaryArray::from(vec![JPEG, bad.as_slice(), JPEG])) as ArrayRef,
            )])?,
        )?;
        let plan = ctx
            .sql(r#"SELECT image_transcode(media, '{"on_error":"envelope","inflight_limit":1}') FROM pictures"#)
            .await?.create_physical_plan().await?;
        let exec = transform_exec(plan.as_ref()).unwrap();
        validate_checkpoint_target(exec, exec.schema().as_ref())?;
        assert!(exec.preserves_input_order() && exec.preserves_row_cardinality());

        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let result = batches[0].column(0).as_struct();
        assert_eq!(
            result
                .column(0)
                .as_binary::<i32>()
                .iter()
                .collect::<Vec<_>>(),
            [Some(JPEG), None, Some(JPEG)]
        );
        assert_eq!(
            result.column(1).as_string::<i32>().value(1),
            "PERMANENT_HTTP"
        );
        assert!(
            result
                .column(2)
                .as_string::<i32>()
                .value(1)
                .contains("media transform task failed")
        );
        assert!(result.column(1).is_null(0) && result.column(1).is_null(2));
        assert_eq!(exec.slots.available_permits(), 1);
        Ok(())
    }
}
