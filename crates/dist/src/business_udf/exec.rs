// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::{self, Debug};
use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::common::{Result, plan_err, tree_node::TreeNodeRecursion};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::projection::ProjectionMapping;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, Gauge, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    apply_expression_roots,
};
use futures::{TryStreamExt, stream};

use super::{Endpoint, Function, permanent, transient, transport};

#[derive(Clone, Debug)]
pub(super) struct Call {
    pub output_name: String,
    pub function: Arc<Function>,
    pub args: Vec<Arc<dyn PhysicalExpr>>,
}

#[derive(Clone, Debug)]
pub(super) struct DeferredProjection {
    pub schema: SchemaRef,
    pub indices: Vec<usize>,
}

pub(super) struct BusinessUdfExec {
    input: Arc<dyn ExecutionPlan>,
    pub calls: Arc<Vec<Call>>,
    pub endpoint: Arc<Endpoint>,
    pub deferred: Option<DeferredProjection>,
    #[cfg(feature = "lake")]
    late_reader: Option<Arc<super::late_read::LateBinaryRead>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl BusinessUdfExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        calls: Arc<Vec<Call>>,
        endpoint: Arc<Endpoint>,
        deferred: Option<DeferredProjection>,
    ) -> Result<Self> {
        if calls.is_empty() {
            return plan_err!("Business UDF operator requires at least one call");
        }
        #[cfg(feature = "lake")]
        let late_reader = deferred
            .as_ref()
            .map(|spec| {
                super::late_read::LateBinaryRead::try_rebuild(
                    Arc::clone(&spec.schema),
                    spec.indices.clone(),
                    input.as_ref(),
                )
                .map(Arc::new)
            })
            .transpose()?;
        #[cfg(not(feature = "lake"))]
        if deferred.is_some() {
            return plan_err!("Business UDF late read requires the lake feature");
        }
        let logical_schema = deferred
            .as_ref()
            .map_or_else(|| input.schema(), |read| Arc::clone(&read.schema));
        for call in calls.iter() {
            let expected = &call.function.definition.input_types;
            if call.args.len() != expected.len() || call.output_name.is_empty() {
                return plan_err!("Invalid business UDF call shape");
            }
            for (arg, expected) in call.args.iter().zip(expected) {
                if arg.data_type(&logical_schema)? != expected.sql_input_type() {
                    return plan_err!(
                        "Business UDF argument does not match the pinned type"
                    );
                }
            }
        }
        let fields = logical_schema
            .fields()
            .iter()
            .cloned()
            .chain(calls.iter().map(|call| {
                Arc::new(Field::new(
                    &call.output_name,
                    call.function.definition.return_type.into(),
                    true,
                ))
            }))
            .collect::<Vec<_>>();
        // Native AsyncFuncExec also drops schema-level metadata.
        let output_schema = Arc::new(Schema::new(fields));
        let properties = if deferred.is_some() {
            PlanProperties::new(
                EquivalenceProperties::new(output_schema),
                Partitioning::UnknownPartitioning(
                    input.output_partitioning().partition_count(),
                ),
                input.pipeline_behavior(),
                input.boundedness(),
            )
        } else {
            let mapping = ProjectionMapping::from_indices(
                &(0..logical_schema.fields().len()).collect::<Vec<_>>(),
                &logical_schema,
            )?;
            input.properties().as_ref().clone().with_eq_properties(
                input
                    .equivalence_properties()
                    .project(&mapping, output_schema),
            )
        };
        Ok(Self {
            input,
            calls,
            endpoint,
            deferred,
            #[cfg(feature = "lake")]
            late_reader,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
}

impl Debug for BusinessUdfExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl DisplayAs for BusinessUdfExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self
            .calls
            .iter()
            .map(|call| &call.function.definition.name)
            .collect();
        write!(
            f,
            "BusinessUdfExec: functions={names:?}, lance_late_read={}",
            self.deferred.is_some()
        )
    }
}

impl ExecutionPlan for BusinessUdfExec {
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        super::codec::encode_operator(self, ctx).map(Some)
    }

    fn name(&self) -> &str {
        "BusinessUdfExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children
            .try_into()
            .ok()
            .ok_or_else(|| permanent("business UDF requires exactly one input"))?;
        Ok(Arc::new(Self::try_new(
            input,
            Arc::clone(&self.calls),
            Arc::clone(&self.endpoint),
            self.deferred.clone(),
        )?))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.calls.iter().flat_map(|call| &call.args), f)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let max_rows = self.endpoint.max_rows;
        let endpoint = Arc::clone(&self.endpoint);
        let calls = Arc::clone(&self.calls);
        let schema = self.schema();
        let metrics = BatchMetrics {
            requests: MetricBuilder::new(&self.metrics)
                .counter("business_udf_requests", partition),
            rows: MetricBuilder::new(&self.metrics)
                .counter("business_udf_rows", partition),
            request_peak: MetricBuilder::new(&self.metrics)
                .gauge("business_udf_peak_request_bytes", partition),
        };
        let slices = self
            .input
            .execute(partition, ctx)?
            .map_ok(move |batch| {
                stream::iter((0..batch.num_rows()).step_by(max_rows).map(move |start| {
                    Ok::<_, datafusion::common::DataFusionError>(
                        batch.slice(start, max_rows.min(batch.num_rows() - start)),
                    )
                }))
            })
            .try_flatten();
        #[cfg(feature = "lake")]
        let slices = {
            let late_reader = self.late_reader.clone();
            let rows = MetricBuilder::new(&self.metrics)
                .counter("lance_late_read_rows", partition);
            let bytes = MetricBuilder::new(&self.metrics)
                .counter("lance_late_read_bytes", partition);
            let peak = MetricBuilder::new(&self.metrics)
                .gauge("lance_late_read_peak_batch_bytes", partition);
            slices.and_then(move |batch| {
                let late_reader = late_reader.clone();
                let (rows, bytes, peak) = (rows.clone(), bytes.clone(), peak.clone());
                async move {
                    if let Some(reader) = late_reader {
                        let (batch, size) = reader.materialize(&batch).await?;
                        rows.add(batch.num_rows());
                        bytes.add(size);
                        peak.set_max(size);
                        Ok(batch)
                    } else {
                        Ok(batch)
                    }
                }
            })
        };
        let output_schema = Arc::clone(&schema);
        let output = slices
            .map_ok(move |batch| {
                stream::try_unfold(
                    BatchState {
                        batch,
                        args: None,
                        offset: 0,
                        endpoint: Arc::clone(&endpoint),
                        calls: Arc::clone(&calls),
                        schema: Arc::clone(&output_schema),
                        metrics: metrics.clone(),
                    },
                    BatchState::next,
                )
            })
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
    }
}

#[derive(Clone)]
struct BatchMetrics {
    requests: Count,
    rows: Count,
    request_peak: Gauge,
}

struct BatchState {
    batch: RecordBatch,
    args: Option<Vec<Vec<ColumnarValue>>>,
    offset: usize,
    endpoint: Arc<Endpoint>,
    calls: Arc<Vec<Call>>,
    schema: SchemaRef,
    metrics: BatchMetrics,
}

impl BatchState {
    async fn next(mut self) -> Result<Option<(RecordBatch, Self)>> {
        let remaining = self.batch.num_rows() - self.offset;
        if remaining == 0 {
            return Ok(None);
        }
        let endpoint = Arc::clone(&self.endpoint);
        let _permit = tokio::time::timeout(endpoint.timeout, endpoint.permits.acquire())
            .await
            .map_err(|_| transient("sidecar admission timed out"))?
            .map_err(|_| transient("sidecar is unavailable"))?;
        // Keep evaluated arguments across byte-driven subdivisions of this input slice.
        if self.args.is_none() {
            self.args = Some(
                self.calls
                    .iter()
                    .map(|call| {
                        call.args
                            .iter()
                            .map(|arg| arg.evaluate(&self.batch))
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let (width, frames) = bounded_frames(
            self.args
                .as_deref()
                .ok_or_else(|| permanent("missing UDF arguments"))?,
            &self.calls,
            self.offset,
            remaining,
            endpoint.max_frame_bytes,
        )?;

        let mut columns = self.batch.slice(self.offset, width).columns().to_vec();
        for (call, frame) in self.calls.iter().zip(frames) {
            self.metrics.requests.add(1);
            self.metrics.request_peak.set_max(frame.len());
            columns.push(endpoint.evaluate(&call.function, width, &frame).await?);
        }
        self.metrics.rows.add(width);
        let output = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
        self.offset += width;
        Ok(Some((output, self)))
    }
}

fn bounded_frames(
    args: &[Vec<ColumnarValue>],
    calls: &[Call],
    offset: usize,
    mut width: usize,
    limit: usize,
) -> Result<(usize, Vec<Vec<u8>>)> {
    loop {
        let mut spare = limit;
        let mut frames = Vec::with_capacity(args.len());
        for (args, call) in args.iter().zip(calls) {
            let args = args
                .iter()
                .map(|arg| match arg {
                    ColumnarValue::Array(array) => {
                        ColumnarValue::Array(array.slice(offset, width))
                    }
                    ColumnarValue::Scalar(value) => ColumnarValue::Scalar(value.clone()),
                })
                .collect();
            let Some(frame) = transport::encode_request(
                args,
                &call.function.definition.input_types,
                width,
                spare,
            )?
            else {
                break;
            };
            spare -= frame.len();
            frames.push(frame);
        }
        if frames.len() == args.len() {
            return Ok((width, frames));
        }
        if width == 1 {
            return Err(permanent("one UDF row exceeds the request byte budget"));
        }
        width = width.div_ceil(2);
    }
}
