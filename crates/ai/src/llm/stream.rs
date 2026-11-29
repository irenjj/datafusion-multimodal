// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanBuilder, FixedSizeListArray, FixedSizeListBuilder,
    Float32Array, Float32Builder, StringArray, StringBuilder, StructArray, UInt64Array,
    new_null_array,
};
use arrow::compute::{interleave, is_not_null, nullif, take};
use arrow::datatypes::{DataType, Fields, SchemaRef, UInt64Type};
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::stream::{
    FuturesUnordered, Stream, StreamExt, TryStreamExt, once, try_unfold,
};
use tokio::sync::{Semaphore, mpsc};
use url::Url;

use datafusion_common::{
    DataFusionError, Result, exec_datafusion_err, exec_err, internal_err, plan_err,
};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::config::SessionConfig;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::RecordBatchStream;
use datafusion_physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricValue,
};
use datafusion_physical_plan::stream::{
    RecordBatchReceiverStream, RecordBatchStreamAdapter,
};

use super::backend::RegisteredProvider;
use super::physical::SecondaryInput;
use super::schema::ResponseSchema;
use super::{
    CancellationToken, LlmBackendError, LlmBatchResponse, LlmEmbedInput,
    LlmEmbeddingResponse, LlmMultimodalEmbedRequest, LlmOptions, LlmRequest,
    LlmRerankDocument, LlmRerankRequest, LlmResponse, LlmUsage, MediaPlan, OnError,
    SchemaMode, TaskKind,
};
use crate::{MediaRef, MediaResolver, ObjectStoreMediaResolver, ResolvedMedia};

// Bound time spent holding concurrency slots at the provider's request.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

#[derive(Debug)]
pub(super) struct Dispatch {
    pub(super) model: String,
    pub(super) options: Arc<LlmOptions>,
    pub(super) kind: TaskKind,
    pub(super) provider_name: String,
    response_schema: Option<ResponseSchema>,
    dimension: Option<i32>,
    provider: RegisteredProvider,
    slots: Arc<Semaphore>,
    inflight_limit: usize,
    batch_size: usize,
}

impl Dispatch {
    pub(super) fn try_new(
        model: String,
        options: LlmOptions,
        response_schema: Option<ResponseSchema>,
        kind: TaskKind,
        provider: RegisteredProvider,
        provider_name: String,
    ) -> Result<Self> {
        let mut batch_size = options
            .batch_size
            .unwrap_or_else(|| provider.backend.default_batch_size_for(kind));
        if batch_size == 0 {
            return plan_err!("llm provider default batch_size must be at least 1");
        }
        if let Some(max) = provider.backend.max_batch_size_for(kind)
            && batch_size > max
        {
            if kind == TaskKind::Rerank {
                batch_size = max;
            } else {
                return plan_err!(
                    "llm provider accepts at most {max} prompt(s) per request, but batch_size is {batch_size}"
                );
            }
        }
        if batch_size == 0 {
            return plan_err!("rerank provider max_batch_size must be at least 1");
        }
        let inflight_limit = options.inflight_limit.unwrap_or(64);
        Ok(Self {
            model,
            kind,
            response_schema,
            dimension: (kind == TaskKind::Embed)
                .then(|| options.embedding_dimension())
                .transpose()?,
            options: Arc::new(options),
            provider,
            provider_name,
            slots: Arc::new(Semaphore::new(inflight_limit)),
            inflight_limit,
            batch_size,
        })
    }

    async fn generate(
        &self,
        request: &Request,
        metrics: &LlmMetrics,
        cancel: &CancellationToken,
        schema_retry: bool,
    ) -> std::result::Result<Outputs, LlmBackendError> {
        // Both limits count requests. One request reserves one slot from each
        // semaphore, in the same order, across all of its attempts and backoff.
        let _slot = self
            .slots
            .acquire()
            .await
            .expect("operator semaphore stays open");
        let _provider_slot = match &self.provider.limit {
            Some(limit) => Some(
                limit
                    .acquire()
                    .await
                    .expect("provider semaphore stays open"),
            ),
            None => None,
        };
        let timeout = Duration::from_millis(self.options.timeout_ms.unwrap_or(30_000));
        let max_retries = self.options.max_retries.unwrap_or(3);
        let mut delay = Duration::from_millis(100);
        for attempt in 0..=max_retries {
            if cancel.is_cancelled() {
                return Err(LlmBackendError::Cancelled);
            }
            if attempt == 0 && !schema_retry {
                metrics.submitted.add(request.len());
            } else {
                metrics.retries.add(1);
            }
            metrics.attempts.add(1);
            let attempt_cancel = cancel.child_token();
            let response = {
                let _cancel_on_drop = attempt_cancel.clone().drop_guard();
                tokio::time::timeout(
                    timeout,
                    self.attempt(request.clone(), attempt_cancel),
                )
                .await
                .unwrap_or_else(|_| {
                    Err(LlmBackendError::Transient {
                        status: None,
                        message: "inference attempt timed out".into(),
                    })
                })
            };
            let error = match response {
                Ok(response) => return Ok(response),
                Err(error) => error,
            };
            let retry_after = match &error {
                LlmBackendError::RateLimited { retry_after, .. } => {
                    retry_after.unwrap_or(delay).min(MAX_RETRY_AFTER)
                }
                LlmBackendError::Transient { .. } => delay,
                _ => return Err(error),
            };
            if attempt == max_retries {
                return Err(error);
            }
            tokio::time::sleep(retry_after).await;
            delay = (delay * 2).min(Duration::from_secs(5));
        }
        unreachable!("the attempt loop returns on success or exhaustion")
    }

    async fn attempt(
        &self,
        request: Request,
        cancel: CancellationToken,
    ) -> std::result::Result<Outputs, LlmBackendError> {
        let count = request.len();
        let backend = &self.provider.backend;
        match request {
            Request::Prompts(request) => {
                if let Some(dimension) = self.dimension {
                    let response = backend.embed(request, cancel).await?;
                    response.validate(count, dimension as usize)?;
                    Ok(Outputs::Embeddings(response))
                } else {
                    let response = backend.generate(request, cancel).await?;
                    if response.outputs.len() != count {
                        return Err(LlmBackendError::InvalidResponse {
                            status: None,
                            message: format!(
                                "backend returned {} outputs for {count} prompts",
                                response.outputs.len()
                            ),
                        });
                    }
                    Ok(Outputs::Completions(response))
                }
            }
            Request::MultimodalEmbeddings(request) => {
                let mut response = backend.embed_multimodal(request, cancel).await?;
                validate_count(response.outputs.len(), count, "embeddings")?;
                let dimension =
                    self.dimension.expect("embedding dimension was validated") as usize;
                for output in &mut response.outputs {
                    if let Ok(vector) = output
                        && vector.len() != dimension
                    {
                        *output = Err(LlmBackendError::SchemaMismatch {
                            message: format!(
                                "backend returned an embedding of dimension {}, expected {dimension}",
                                vector.len()
                            ),
                        });
                    }
                }
                Ok(Outputs::MultimodalEmbeddings(response))
            }
            Request::Rerank(request) => {
                let mut response = backend.rerank(request, cancel).await?;
                validate_count(response.outputs.len(), count, "rerank scores")?;
                for output in &mut response.outputs {
                    if let Ok(score) = output
                        && !score.is_finite()
                    {
                        *output = Err(LlmBackendError::SchemaMismatch {
                            message: "backend returned a non-finite relevance score"
                                .into(),
                        });
                    }
                }
                Ok(Outputs::Scores(response))
            }
        }
    }
}

fn validate_count(
    actual: usize,
    expected: usize,
    kind: &str,
) -> std::result::Result<(), LlmBackendError> {
    if actual != expected {
        return Err(LlmBackendError::SchemaMismatch {
            message: format!("backend returned {actual} {kind} for {expected} inputs"),
        });
    }
    Ok(())
}

#[derive(Clone)]
enum Request {
    Prompts(LlmRequest),
    MultimodalEmbeddings(LlmMultimodalEmbedRequest),
    Rerank(LlmRerankRequest),
}

impl Request {
    fn len(&self) -> usize {
        match self {
            Self::Prompts(request) => request.prompts.len(),
            Self::MultimodalEmbeddings(request) => request.inputs.len(),
            Self::Rerank(request) => request.documents.len(),
        }
    }
}

enum Outputs {
    Completions(LlmResponse),
    Embeddings(LlmEmbeddingResponse),
    MultimodalEmbeddings(LlmBatchResponse<Vec<f32>>),
    Scores(LlmBatchResponse<f32>),
}

struct DecodedOutputs {
    values: ArrayRef,
    row_errors: Vec<(usize, LlmBackendError)>,
}

impl Outputs {
    fn into_array(
        self,
        value_type: &DataType,
        schema: Option<&ResponseSchema>,
        output_rows: impl Iterator<Item = usize>,
        schema_mode: SchemaMode,
    ) -> Result<DecodedOutputs> {
        match self {
            Self::Completions(response) => {
                let (values, row_errors) = if let Some(schema) = schema {
                    schema.decode_array(response.outputs, output_rows, schema_mode)?
                } else {
                    (
                        Arc::new(StringArray::from(response.outputs)) as ArrayRef,
                        Vec::new(),
                    )
                };
                Ok(DecodedOutputs { values, row_errors })
            }
            Self::Embeddings(response) => {
                let DataType::FixedSizeList(item, dimension) = value_type else {
                    return internal_err!(
                        "LlmExec expected a fixed-size list for embeddings"
                    );
                };
                let values = Float32Array::from_iter_values(
                    response.outputs.into_iter().flatten(),
                );
                let list = FixedSizeListArray::try_new(
                    Arc::clone(item),
                    *dimension,
                    Arc::new(values),
                    None,
                )?;
                Ok(DecodedOutputs {
                    values: Arc::new(list),
                    row_errors: Vec::new(),
                })
            }
            Self::MultimodalEmbeddings(response) => {
                let DataType::FixedSizeList(item, dimension) = value_type else {
                    return internal_err!(
                        "LlmExec expected a fixed-size list for embeddings"
                    );
                };
                let mut builder = FixedSizeListBuilder::with_capacity(
                    Float32Builder::new(),
                    *dimension,
                    response.outputs.len(),
                )
                .with_field(Arc::clone(item));
                let (values, row_errors) = row_values(response, output_rows);
                for value in values {
                    if let Some(vector) = value {
                        builder.values().append_slice(&vector);
                        builder.append(true);
                    } else {
                        builder.values().append_nulls(*dimension as usize);
                        builder.append(false);
                    }
                }
                Ok(DecodedOutputs {
                    values: Arc::new(builder.finish()),
                    row_errors,
                })
            }
            Self::Scores(response) => {
                let (values, row_errors) = row_values(response, output_rows);
                Ok(DecodedOutputs {
                    values: Arc::new(Float32Array::from(values)),
                    row_errors,
                })
            }
        }
    }
}

type RowErrors = Vec<(usize, LlmBackendError)>;

fn row_values<T>(
    response: LlmBatchResponse<T>,
    output_rows: impl Iterator<Item = usize>,
) -> (Vec<Option<T>>, RowErrors) {
    let mut errors = Vec::new();
    let values = output_rows
        .zip(response.outputs)
        .map(|(row, result)| match result {
            Ok(value) => Some(value),
            Err(error) => {
                errors.push((row, error));
                None
            }
        })
        .collect();
    (values, errors)
}

pub(super) struct LlmMetrics {
    submitted: Count,
    attempts: Count,
    retries: Count,
    failed_rows: Count,
    cancelled_requests: Count,
    input_tokens: Count,
    output_tokens: Count,
}

impl LlmMetrics {
    pub(super) fn new(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        provider_name: &str,
    ) -> Self {
        let counter = |name| MetricBuilder::new(metrics).counter(name, partition);
        let alias = |name: Cow<'static, str>, count: &Count| {
            MetricBuilder::new(metrics).with_partition(partition).build(
                MetricValue::Count {
                    name,
                    count: count.clone(),
                },
            );
        };
        let with_provider = |name| {
            let count = counter(name);
            alias(format!("{name}::{provider_name}").into(), &count);
            count
        };
        let attempts = with_provider("llm_requests");
        alias("backend_attempts".into(), &attempts);
        let retries = counter("llm_retries");
        alias("retries".into(), &retries);
        Self {
            submitted: counter("submitted_prompts"),
            attempts,
            retries,
            failed_rows: counter("failed_rows"),
            cancelled_requests: counter("cancelled_requests"),
            input_tokens: with_provider("input_tokens"),
            output_tokens: with_provider("output_tokens"),
        }
    }

    fn record_usage(&self, usage: LlmUsage) -> Result<()> {
        for (name, counter, tokens) in [
            ("input_tokens", &self.input_tokens, usage.input_tokens),
            ("output_tokens", &self.output_tokens, usage.output_tokens),
        ] {
            let tokens = usize::try_from(tokens)
                .ok()
                .filter(|&tokens| counter.value().checked_add(tokens).is_some())
                .ok_or_else(|| exec_datafusion_err!("LLM {name} counter overflow"))?;
            counter.add(tokens);
        }
        Ok(())
    }
}

struct TrackCancellation {
    counter: Count,
    pending: bool,
}

impl Drop for TrackCancellation {
    fn drop(&mut self) {
        if self.pending {
            self.counter.add(1);
        }
    }
}

pub(super) struct LlmStream {
    inner: SendableRecordBatchStream,
    cancel: CancellationToken,
}

impl LlmStream {
    pub(super) fn new(
        schema: SchemaRef,
        input: SendableRecordBatchStream,
        prompt: Arc<dyn PhysicalExpr>,
        secondary: Option<SecondaryInput>,
        dispatch: Arc<Dispatch>,
        metrics: LlmMetrics,
    ) -> Self {
        let cancel = CancellationToken::new();
        let driver = Driver {
            schema: Arc::clone(&schema),
            prompt,
            secondary,
            dispatch,
            metrics,
            cancel: cancel.clone(),
        };
        let inner = once(async move {
            // A partition starts only when it is first polled.
            let mut builder =
                RecordBatchReceiverStream::builder(Arc::clone(&driver.schema), 1);
            let tx = builder.tx();
            builder.spawn(async move {
                if let Err(error) = driver.run(input, &tx).await {
                    let _ = tx.send(Err(error)).await;
                }
                Ok(())
            });
            builder.build()
        })
        .flatten();
        Self {
            inner: Box::pin(RecordBatchStreamAdapter::new(schema, inner)),
            cancel,
        }
    }
}

impl Stream for LlmStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl RecordBatchStream for LlmStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

impl Drop for LlmStream {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Dropping the receiver stream aborts the driver and drops its futures.
    }
}

struct Driver {
    schema: SchemaRef,
    prompt: Arc<dyn PhysicalExpr>,
    secondary: Option<SecondaryInput>,
    dispatch: Arc<Dispatch>,
    metrics: LlmMetrics,
    cancel: CancellationToken,
}

impl MediaPlan {
    fn evaluate(&self, rows: &RecordBatch) -> Result<ArrayRef> {
        let values = self.expr.evaluate(rows)?.into_array(rows.num_rows())?;
        if self.unwrap_envelope {
            let (_, fields) = values.as_struct().flatten();
            let errors = is_not_null(fields[1].as_ref())?;
            return Ok(nullif(fields[0].as_ref(), &errors)?);
        }
        Ok(values)
    }
}

impl Driver {
    fn media(&self) -> Option<&MediaPlan> {
        match &self.secondary {
            Some(SecondaryInput::Media(media)) => Some(media),
            _ => None,
        }
    }

    async fn run(
        &self,
        input: SendableRecordBatchStream,
        tx: &mpsc::Sender<Result<RecordBatch>>,
    ) -> Result<()> {
        if self.dispatch.kind == TaskKind::Rerank
            || (self.dispatch.kind == TaskKind::Embed && self.media().is_some())
        {
            return self.run_grouped(input, tx).await;
        }
        // Keep a partially prepared slice alive when an in-flight request
        // finishes while its media is being read.
        let slices = try_unfold((input, None), |(mut input, mut current)| async move {
            let slice = self.read_slice(&mut input, &mut current).await?;
            Ok::<_, DataFusionError>(slice.map(|slice| (slice, (input, current))))
        });
        tokio::pin!(slices);
        let mut jobs = FuturesUnordered::new();
        let mut eof = false;
        while !eof || !jobs.is_empty() {
            let output = tokio::select! {
                biased;
                _ = self.cancel.cancelled() => break,
                Some(output) = jobs.next(), if !jobs.is_empty() => output?,
                next = slices.try_next(),
                    if !eof && jobs.len() < self.dispatch.inflight_limit =>
                {
                    let Some(slice) = next? else {
                        eof = true;
                        continue;
                    };
                    if slice.batch.is_some() {
                        jobs.push(self.next_slice(slice));
                        continue;
                    }
                    let nulls = new_null_array(self.value_type(), slice.rows.num_rows());
                    self.append_output(&slice.rows, nulls, std::iter::empty())?
                }
            };
            // A completed job has released both slots before awaiting output capacity.
            if tx.send(Ok(output)).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn run_grouped(
        &self,
        mut input: SendableRecordBatchStream,
        tx: &mpsc::Sender<Result<RecordBatch>>,
    ) -> Result<()> {
        while let Some(rows) = input.next().await.transpose()? {
            if rows.num_rows() != 0 {
                let output = self.grouped_batch(&rows).await?;
                if tx.send(Ok(output)).await.is_err() {
                    break;
                }
            }
        }
        Ok(())
    }

    async fn grouped_batch(&self, rows: &RecordBatch) -> Result<RecordBatch> {
        let text = self.prompt.evaluate(rows)?.into_array(rows.num_rows())?;
        if self.dispatch.kind == TaskKind::Rerank
            && text.logical_null_count() == rows.num_rows()
        {
            return self.append_output(
                rows,
                new_null_array(self.value_type(), rows.num_rows()),
                std::iter::empty(),
            );
        }
        let secondary = self
            .secondary
            .as_ref()
            .expect("grouped inference has a second input");
        let second = match secondary {
            SecondaryInput::Media(media) => media.evaluate(rows)?,
            SecondaryInput::Candidate(expr) => {
                expr.evaluate(rows)?.into_array(rows.num_rows())?
            }
        };
        let inputs = GroupedInputs {
            text: text.as_ref(),
            second: second.as_ref(),
            is_media: matches!(secondary, SecondaryInput::Media(_)),
            require_media: self.media().is_some_and(|media| media.unwrap_envelope),
        };
        let groups = inputs.groups(self.dispatch.kind)?.into_iter();
        let inputs = &inputs;
        let batches = try_unfold(
            (groups, None, None),
            |(mut groups, mut current, mut carry)| async move {
                while let Some((query_row, mut rows)) = current.take().or_else(|| {
                    groups
                        .next()
                        .map(|group| (group.query_row, group.rows.into_iter()))
                }) {
                    let query = query_row
                        .map(|row| text_at(inputs.text, row))
                        .transpose()?
                        .flatten();
                    let batch = self
                        .prepare_batch(inputs, query, &mut rows, &mut carry)
                        .await?;
                    if batch.len() != 0 {
                        let query = query
                            .filter(|_| !batch.entries.is_empty())
                            .map(str::to_owned);
                        return Ok(Some((
                            (query, batch),
                            (groups, Some((query_row, rows)), carry),
                        )));
                    }
                }
                Ok::<_, DataFusionError>(None)
            },
        )
        .boxed();
        let jobs = batches
            .map_ok(|(query, batch)| self.run_batch(query, batch))
            .try_buffer_unordered(self.dispatch.inflight_limit);
        tokio::pin!(jobs);
        // Restore input row order after grouping by query and running jobs concurrently.
        let mut selection = vec![(0, 0); rows.num_rows()];
        let mut arrays = vec![new_null_array(self.value_type(), 1)];
        let mut errors = Vec::new();
        while let Some((indices, decoded)) = jobs.try_next().await? {
            for (index, row) in indices.into_iter().enumerate() {
                selection[row] = (arrays.len(), index);
            }
            errors.extend(decoded.row_errors);
            if !decoded.values.is_empty() {
                arrays.push(decoded.values);
            }
        }
        let arrays: Vec<_> = arrays.iter().map(AsRef::as_ref).collect();
        let values = interleave(&arrays, &selection)?;
        self.append_output(
            rows,
            values,
            errors.iter().map(|(row, error)| (*row, error)),
        )
    }

    async fn prepare_batch(
        &self,
        inputs: &GroupedInputs<'_>,
        query: Option<&str>,
        rows: &mut (impl Iterator<Item = usize> + Send),
        carry: &mut Option<PreparedRow>,
    ) -> Result<PreparedBatch> {
        let mut batch = PreparedBatch {
            indices: Vec::new(),
            entries: Vec::new(),
            errors: Vec::new(),
            tracking: TrackCancellation {
                counter: self.metrics.cancelled_requests.clone(),
                pending: true,
            },
        };
        let limit = if inputs.is_media || query.is_some() {
            self.dispatch.options.batch_byte_limit()
        } else {
            u64::MAX
        };
        let query_bytes = query.map_or(0, |query| query.len() as u64);
        let mut bytes = query_bytes;
        let packed: Result<()> = async {
            while batch.len() < self.dispatch.batch_size {
                let prepared = if let Some(prepared) = carry.take() {
                    prepared
                } else {
                    let Some(row) = rows.next() else { break };
                    let text = match query {
                        None => text_at(inputs.text, row)?,
                        Some(_) if !inputs.is_media => text_at(inputs.second, row)?,
                        _ => None,
                    };
                    let media = inputs.is_media.then_some(inputs.second);
                    match self.prepare_row(row, text, media, query_bytes, limit).await {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            self.handle_failure(&error, 1)?;
                            batch.errors.push((row, error));
                            continue;
                        }
                    }
                };
                if prepared.bytes > limit - bytes {
                    // The next request can reuse this row without resolving it again.
                    *carry = Some(prepared);
                    break;
                }
                bytes += prepared.bytes;
                batch.indices.push(prepared.row);
                batch.entries.push(prepared.entry);
                if bytes == limit {
                    break;
                }
            }
            Ok(())
        }
        .await;
        batch.tracking.pending = packed.is_ok() && !batch.indices.is_empty();
        packed?;
        Ok(batch)
    }

    async fn prepare_row(
        &self,
        row: usize,
        text: Option<&str>,
        media: Option<&dyn Array>,
        query_bytes: u64,
        limit: u64,
    ) -> std::result::Result<PreparedRow, LlmBackendError> {
        let check = |bytes: u64| {
            if query_bytes.saturating_add(bytes) > limit {
                Err(LlmBackendError::Permanent {
                    status: None,
                    message: format!("input row exceeds max_batch_bytes {limit}"),
                })
            } else {
                Ok(())
            }
        };
        let text_bytes = text.map_or(0, |text| text.len() as u64);
        check(text_bytes)?;
        let media = if let Some(media) = media.filter(|media| has_value(*media, row)) {
            self.resolve_media(media, row).await?
        } else {
            Vec::new()
        };
        let bytes = media.iter().fold(text_bytes, |bytes, media| {
            bytes.saturating_add(media.bytes.len() as u64)
        });
        check(bytes)?;
        Ok(PreparedRow {
            row,
            entry: LlmEmbedInput {
                text: text.map(str::to_owned),
                media,
            },
            bytes,
        })
    }

    async fn run_batch(
        &self,
        query: Option<String>,
        batch: PreparedBatch,
    ) -> Result<(Vec<usize>, DecodedOutputs)> {
        let PreparedBatch {
            indices,
            entries,
            mut errors,
            mut tracking,
        } = batch;
        if entries.is_empty() {
            return Ok((
                indices,
                DecodedOutputs {
                    values: new_null_array(self.value_type(), 0),
                    row_errors: errors,
                },
            ));
        }

        let request = self.build_request(query, entries);
        let response = self
            .dispatch
            .generate(&request, &self.metrics, &self.cancel, false)
            .await;
        let decoded = match response {
            Ok(response) => {
                let decoded = self.decode_response(response, &request, &indices).await;
                tracking.pending = decoded.as_ref().is_ok_and(|decoded| {
                    decoded
                        .row_errors
                        .iter()
                        .any(|(_, error)| matches!(error, LlmBackendError::Cancelled))
                });
                let decoded = decoded?;
                for (_, error) in &decoded.row_errors {
                    self.handle_failure(error, 1)?;
                }
                errors.extend(decoded.row_errors);
                decoded.values
            }
            Err(error) => {
                tracking.pending = matches!(error, LlmBackendError::Cancelled);
                self.handle_failure(&error, indices.len())?;
                errors.extend(indices.iter().map(|&row| (row, error.clone())));
                new_null_array(self.value_type(), indices.len())
            }
        };
        Ok((
            indices,
            DecodedOutputs {
                values: decoded,
                row_errors: errors,
            },
        ))
    }

    fn build_request(
        &self,
        query: Option<String>,
        entries: Vec<LlmEmbedInput>,
    ) -> Request {
        let model = self.dispatch.model.clone();
        let options = Arc::clone(&self.dispatch.options);
        if let Some(query) = query {
            let documents = entries
                .into_iter()
                .map(|entry| match entry.text {
                    Some(text) => LlmRerankDocument::Text(text),
                    None => LlmRerankDocument::Media(entry.media),
                })
                .collect();
            Request::Rerank(LlmRerankRequest {
                model,
                query,
                documents,
                options,
            })
        } else if self.dispatch.kind == TaskKind::Vision
            || entries.iter().all(|entry| entry.media.is_empty())
        {
            let (prompts, media) = entries
                .into_iter()
                .map(|entry| {
                    (
                        entry.text.expect("prompt input has text"),
                        (!entry.media.is_empty()).then_some(entry.media),
                    )
                })
                .unzip();
            Request::Prompts(LlmRequest {
                model,
                prompts,
                media,
                options,
            })
        } else {
            Request::MultimodalEmbeddings(LlmMultimodalEmbedRequest {
                model,
                inputs: entries,
                options,
            })
        }
    }

    async fn read_slice(
        &self,
        input: &mut SendableRecordBatchStream,
        current: &mut Option<PromptBatch>,
    ) -> Result<Option<PromptSlice>> {
        while current.is_none() {
            let Some(rows) = input.next().await.transpose()? else {
                return Ok(None);
            };
            if rows.num_rows() != 0 {
                let values = self.prompt.evaluate(&rows)?.into_array(rows.num_rows())?;
                let media = if values.logical_null_count() == rows.num_rows() {
                    None
                } else {
                    self.media()
                        .map(|media| media.evaluate(&rows))
                        .transpose()?
                };
                *current = Some(PromptBatch {
                    rows,
                    values,
                    media,
                    offset: 0,
                    carry: None,
                });
            }
        }
        let batch = current.as_mut().unwrap();
        let range = batch.slice_range(self.dispatch.batch_size);
        let start = range.start;
        let prepared = if batch.skip_row(start) {
            batch.offset = range.end;
            None
        } else {
            let inputs = GroupedInputs {
                text: batch.values.as_ref(),
                second: batch
                    .media
                    .as_deref()
                    .unwrap_or_else(|| batch.values.as_ref()),
                is_media: batch.media.is_some(),
                require_media: false,
            };
            // A row that did not fit the last request has already been resolved.
            let mut rows = start + usize::from(batch.carry.is_some())..range.end;
            let mut prepared = self
                .prepare_batch(&inputs, None, &mut rows, &mut batch.carry)
                .await?;
            batch.offset += prepared.len();
            for row in &mut prepared.indices {
                *row -= start;
            }
            for (row, _) in &mut prepared.errors {
                *row -= start;
            }
            Some(prepared)
        };
        let slice = PromptSlice {
            rows: batch.rows.slice(start, batch.offset - start),
            batch: prepared,
        };
        if batch.offset == batch.rows.num_rows() {
            *current = None;
        }
        Ok(Some(slice))
    }

    async fn next_slice(&self, slice: PromptSlice) -> Result<RecordBatch> {
        let PromptSlice { rows, batch } = slice;
        let (
            indices,
            DecodedOutputs {
                mut values,
                row_errors,
            },
        ) = self
            .run_batch(None, batch.expect("inference slice was prepared"))
            .await?;
        if indices.is_empty() {
            values = new_null_array(self.value_type(), rows.num_rows());
        } else if indices.len() != rows.num_rows() {
            let mut selection = vec![None; rows.num_rows()];
            for (index, row) in indices.into_iter().enumerate() {
                selection[row] = Some(index as u64);
            }
            values = take(values.as_ref(), &UInt64Array::from(selection), None)?;
        }
        self.append_output(
            &rows,
            values,
            row_errors.iter().map(|(row, error)| (*row, error)),
        )
    }

    async fn resolve_media(
        &self,
        values: &dyn Array,
        row: usize,
    ) -> std::result::Result<Vec<ResolvedMedia>, LlmBackendError> {
        let result = async {
            let list = media_list_at(values, row);
            let (values, items) = match &list {
                Some(list) => (list.as_ref(), 0..list.len()),
                None => (values, row..row + 1),
            };
            if items.is_empty() {
                return exec_err!("media list must not be empty");
            }
            let options = &self.dispatch.options;
            let item_limit = options.media_item_limit();
            if items.len() > item_limit {
                return exec_err!("media list exceeds max_media_items {item_limit}");
            }
            let references = items
                .map(|item| MediaSource::at(values, item, list.is_some()))
                .collect::<Result<Vec<_>>>()?;
            let plan = self.media();
            if references.iter().any(|source| {
                matches!(source, MediaSource::Reference(reference)
                    if matches!(reference.mime.as_deref(), Some("video/h264" | "video/hevc")))
            }) {
                return exec_err!("video samples require decoding to images before inference");
            }
            MediaRow {
                item_limit: options.media_byte_limit(),
                row_limit: options.row_media_byte_limit(),
                inline_mime: plan.and_then(|media| media.inline_mime.as_deref()),
                preprocess: options.image_max_edge.map(|edge| (edge, options.as_ref())),
                media_reads: None,
            }
            .resolve(references, plan.and_then(|media| media.resolver.as_deref()))
            .await
        }
        .await;
        result.map_err(|error| LlmBackendError::media_error(&error))
    }

    fn handle_failure(&self, error: &LlmBackendError, rows: usize) -> Result<()> {
        if matches!(error, LlmBackendError::Cancelled)
            && self.dispatch.options.on_error != OnError::Envelope
        {
            return exec_err!("llm request cancelled");
        }
        self.metrics.failed_rows.add(rows);
        match self.dispatch.options.on_error {
            OnError::Raise => exec_err!("llm backend failed: {error}"),
            OnError::Log => {
                log::warn!("llm backend failed for {rows} rows: {error}");
                Ok(())
            }
            OnError::Ignore | OnError::Envelope => Ok(()),
        }
    }

    fn value_type(&self) -> &DataType {
        let output = self.schema.fields().last().unwrap().data_type();
        if self.dispatch.options.on_error == OnError::Envelope
            && let DataType::Struct(fields) = output
        {
            return fields[0].data_type();
        }
        output
    }

    fn decode_outputs(
        &self,
        response: Outputs,
        output_rows: impl Iterator<Item = usize>,
    ) -> Result<DecodedOutputs> {
        let usage = match &response {
            Outputs::Completions(response) => response.usage,
            Outputs::Embeddings(response) => response.usage,
            Outputs::MultimodalEmbeddings(response) => response.usage,
            Outputs::Scores(response) => response.usage,
        };
        if let Some(usage) = usage {
            self.metrics.record_usage(usage)?;
        }
        response.into_array(
            self.value_type(),
            self.dispatch.response_schema.as_ref(),
            output_rows,
            self.dispatch.options.schema_mode,
        )
    }

    async fn decode_response(
        &self,
        response: Outputs,
        request: &Request,
        indices: &[usize],
    ) -> Result<DecodedOutputs> {
        let decoded = self.decode_outputs(response, indices.iter().copied())?;
        let Request::Prompts(request) = request else {
            return Ok(decoded);
        };
        let retries = request.options.schema_retries.unwrap_or_default();
        if retries == 0 || decoded.row_errors.is_empty() {
            return Ok(decoded);
        }

        let mut selection: Vec<_> =
            (0..decoded.values.len()).map(|row| (0, row)).collect();
        let mut arrays = vec![decoded.values];
        let mut row_errors = Vec::new();
        'row: for (row, mut error) in decoded.row_errors {
            // Inputs remain ordered, including when some rows failed preparation.
            let index = indices
                .binary_search(&row)
                .expect("decoded row was submitted");
            let retry = Request::Prompts(LlmRequest {
                model: request.model.clone(),
                prompts: vec![request.prompts[index].clone()],
                media: vec![request.media[index].clone()],
                options: Arc::clone(&request.options),
            });
            for _ in 0..retries {
                let response = tokio::select! {
                    biased;
                    () = self.cancel.cancelled() => Err(LlmBackendError::Cancelled),
                    response = self.dispatch.generate(&retry, &self.metrics, &self.cancel, true) => response,
                };
                match response {
                    Ok(response) => {
                        let decoded =
                            self.decode_outputs(response, std::iter::once(row))?;
                        if let Some((_, mismatch)) = decoded.row_errors.into_iter().next()
                        {
                            error = mismatch;
                        } else {
                            selection[index] = (arrays.len(), 0);
                            arrays.push(decoded.values);
                            continue 'row;
                        }
                    }
                    Err(failure) => {
                        error = failure;
                        break;
                    }
                }
            }
            row_errors.push((row, error));
        }
        let values = if arrays.len() == 1 {
            arrays.pop().unwrap()
        } else {
            let arrays: Vec<_> = arrays.iter().map(AsRef::as_ref).collect();
            interleave(&arrays, &selection)?
        };
        Ok(DecodedOutputs { values, row_errors })
    }

    fn append_output<'a>(
        &self,
        rows: &RecordBatch,
        mut output: ArrayRef,
        row_errors: impl Iterator<Item = (usize, &'a LlmBackendError)>,
    ) -> Result<RecordBatch> {
        if self.dispatch.options.on_error == OnError::Envelope {
            let DataType::Struct(fields) =
                self.schema.fields().last().unwrap().data_type()
            else {
                return internal_err!("LlmExec envelope output must be a struct");
            };
            let mut errors = vec![None; rows.num_rows()];
            for (row, error) in row_errors {
                errors[row] = Some(error);
            }
            output = output_envelope(fields, output, errors.into_iter())?;
        }
        let mut columns = rows.columns().to_vec();
        columns.push(output);
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }
}

pub(super) fn output_envelope<'a>(
    fields: &Fields,
    values: ArrayRef,
    errors: impl Iterator<Item = Option<&'a LlmBackendError>>,
) -> Result<ArrayRef> {
    let mut code = StringBuilder::new();
    let mut message = StringBuilder::new();
    let mut retryable = BooleanBuilder::new();
    for error in errors {
        if let Some(error) = error {
            let (kind, retry) = error.classification();
            let wire_code =
                serde_json::to_value(kind).expect("AI error codes serialize as strings");
            code.append_value(wire_code.as_str().unwrap());
            message.append_value(error.to_string());
            retryable.append_value(retry);
        } else {
            code.append_null();
            message.append_null();
            retryable.append_null();
        }
    }
    Ok(Arc::new(StructArray::try_new(
        fields.clone(),
        vec![
            values,
            Arc::new(code.finish()),
            Arc::new(message.finish()),
            Arc::new(retryable.finish()),
        ],
        None,
    )?))
}

struct GroupedInputs<'a> {
    text: &'a dyn Array,
    second: &'a dyn Array,
    is_media: bool,
    require_media: bool,
}

struct BatchGroup {
    query_row: Option<usize>,
    rows: Vec<usize>,
}

struct PreparedRow {
    row: usize,
    entry: LlmEmbedInput,
    bytes: u64,
}

struct PreparedBatch {
    indices: Vec<usize>,
    entries: Vec<LlmEmbedInput>,
    errors: RowErrors,
    tracking: TrackCancellation,
}

impl PreparedBatch {
    fn len(&self) -> usize {
        self.indices.len() + self.errors.len()
    }
}

impl GroupedInputs<'_> {
    fn groups(&self, kind: TaskKind) -> Result<Vec<BatchGroup>> {
        if kind != TaskKind::Rerank {
            let rows = (0..self.text.len())
                .filter(|&row| {
                    has_value(self.second, row)
                        || !self.require_media && has_value(self.text, row)
                })
                .collect();
            return Ok(vec![BatchGroup {
                query_row: None,
                rows,
            }]);
        }

        // Model and options belong to the dispatch, so only the query varies.
        let mut positions = HashMap::new();
        let mut groups = Vec::new();
        for row in 0..self.text.len() {
            if has_value(self.second, row)
                && let Some(query) = text_at(self.text, row)?
            {
                let index = *positions.entry(query).or_insert_with(|| {
                    let index = groups.len();
                    groups.push(BatchGroup {
                        query_row: Some(row),
                        rows: Vec::new(),
                    });
                    index
                });
                groups[index].rows.push(row);
            }
        }
        Ok(groups)
    }
}

pub(super) fn has_value(values: &dyn Array, row: usize) -> bool {
    !values.data_type().is_null() && values.is_valid(row)
}

fn text_at(values: &dyn Array, row: usize) -> Result<Option<&str>> {
    if !has_value(values, row) {
        return Ok(None);
    }
    let value = match values.data_type() {
        DataType::Utf8 => values.as_string::<i32>().value(row),
        DataType::LargeUtf8 => values.as_string::<i64>().value(row),
        DataType::Utf8View => values.as_string_view().value(row),
        kind => return internal_err!("LlmExec expected a string input, got {kind}"),
    };
    Ok(Some(value))
}

pub(super) fn configured_media_resolver(
    config: &SessionConfig,
) -> Option<Arc<dyn MediaResolver>> {
    config
        .get_extension::<ObjectStoreMediaResolver>()
        .map(|resolver| resolver as Arc<dyn MediaResolver>)
        .or_else(|| {
            config
                .get_extension::<Arc<dyn MediaResolver>>()
                .map(|resolver| Arc::clone(resolver.as_ref()))
        })
}

pub(super) fn media_list_at(values: &dyn Array, row: usize) -> Option<ArrayRef> {
    match values.data_type() {
        DataType::List(_) => Some(values.as_list::<i32>().value(row)),
        DataType::LargeList(_) => Some(values.as_list::<i64>().value(row)),
        DataType::FixedSizeList(_, _) => Some(values.as_fixed_size_list().value(row)),
        _ => None,
    }
}

pub(super) enum MediaSource<'a> {
    InMemory(&'a [u8]),
    Reference(MediaRef),
}

impl<'a> MediaSource<'a> {
    pub(super) fn at(
        values: &'a dyn Array,
        row: usize,
        validate_uri: bool,
    ) -> Result<Self> {
        if !has_value(values, row) {
            return exec_err!("expected a non-NULL media reference");
        }
        let binary = match values.data_type() {
            DataType::Binary => values.as_binary::<i32>().value(row),
            DataType::LargeBinary => values.as_binary::<i64>().value(row),
            DataType::BinaryView => values.as_binary_view().value(row),
            _ => {
                let media = media_ref_at(values, row)?;
                media.validate()?;
                if validate_uri
                    && (media.uri.contains(char::is_whitespace)
                        || Url::parse(&media.uri).is_err())
                {
                    return exec_err!("invalid media URI");
                }
                return Ok(Self::Reference(media));
            }
        };
        Ok(Self::InMemory(binary))
    }
}

pub(super) struct MediaRow<'a> {
    pub(super) item_limit: u64,
    pub(super) row_limit: u64,
    pub(super) inline_mime: Option<&'a str>,
    pub(super) preprocess: Option<(u32, &'a LlmOptions)>,
    pub(super) media_reads: Option<&'a Count>,
}

impl MediaRow<'_> {
    pub(super) async fn resolve(
        &self,
        sources: Vec<MediaSource<'_>>,
        resolver: Option<&dyn MediaResolver>,
    ) -> Result<Vec<ResolvedMedia>> {
        let mut output = Vec::with_capacity(sources.len());
        let mut sources = sources.into_iter().peekable();
        let mut refs = Vec::new();
        let mut inputs = Vec::new();
        let mut remaining = self.row_limit;
        let mut output_remaining = self.row_limit;
        while let Some(source) = sources.next() {
            let limit = self.item_limit.min(remaining);
            match source {
                MediaSource::InMemory(bytes) => {
                    self.bytes_left(bytes.len() as u64, remaining, "in-memory")?;
                    inputs.push(ResolvedMedia {
                        bytes: Bytes::copy_from_slice(bytes),
                        mime: self
                            .inline_mime
                            .or_else(|| super::image::detect_mime(bytes))
                            .map(str::to_owned),
                        etag: None,
                    });
                }
                MediaSource::Reference(media) => {
                    let resolver = resolver.ok_or_else(|| {
                        exec_datafusion_err!(
                            "media URI requires a media resolver extension in SessionConfig"
                        )
                    })?;
                    let known_len = if resolver.exact_bounded_reads() {
                        media.byte_len
                    } else {
                        None
                    };
                    refs.push(media);
                    if let Some(len) = known_len {
                        let mut available =
                            self.bytes_left(len, remaining, "resolved")?;
                        // A transcode can expand its input. Reserve a full item
                        // limit for each output before fetching multiple inputs.
                        while self.preprocess.is_none()
                            || (refs.len() as u64 + 1).saturating_mul(self.item_limit)
                                <= output_remaining
                        {
                            let Some(MediaSource::Reference(next)) = sources.next_if(|source| {
                                matches!(source, MediaSource::Reference(next)
                                    if next.byte_len.is_some_and(|len| len <= available.min(self.item_limit)))
                            }) else {
                                break;
                            };
                            available -= next.byte_len.unwrap();
                            refs.push(next);
                        }
                    }
                    if let Some(reads) = self.media_reads {
                        reads.add(refs.len());
                    }
                    inputs = resolver.resolve_batch(&refs, Some(limit)).await?;
                    if inputs.len() != refs.len() {
                        return exec_err!(
                            "media resolver returned {} results for {} references",
                            inputs.len(),
                            refs.len()
                        );
                    }
                    for (input, reference) in inputs.iter_mut().zip(refs.drain(..)) {
                        if known_len.is_some()
                            && reference.byte_len != Some(input.bytes.len() as u64)
                        {
                            return exec_err!(
                                "media resolver returned an unexpected byte length"
                            );
                        }
                        input.mime = input.mime.take().or(reference.mime);
                    }
                }
            }
            for mut input in inputs.drain(..) {
                remaining =
                    self.bytes_left(input.bytes.len() as u64, remaining, "resolved")?;
                if let Some((edge, options)) = self.preprocess {
                    input = super::image::prepare(input, edge, options).await?;
                    output_remaining = self.bytes_left(
                        input.bytes.len() as u64,
                        output_remaining,
                        "preprocessed",
                    )?;
                }
                output.push(input);
            }
        }
        Ok(output)
    }

    fn bytes_left(&self, size: u64, remaining: u64, stage: &str) -> Result<u64> {
        if size > self.item_limit {
            return exec_err!("{stage} media exceeds max_bytes {}", self.item_limit);
        }
        remaining.checked_sub(size).ok_or_else(|| {
            exec_datafusion_err!(
                "{stage} media exceeds max_row_media_bytes {}",
                self.row_limit
            )
        })
    }
}

fn media_ref_at(values: &dyn Array, row: usize) -> Result<MediaRef> {
    if let Some(value) = values.as_struct_opt() {
        let uri = value.column(0).as_string::<i32>();
        let offset = value.column(1).as_primitive::<UInt64Type>();
        let len = value.column(2).as_primitive::<UInt64Type>();
        let etag = value.column(3).as_string::<i32>();
        let mime = value.column(4).as_string::<i32>();
        if uri.is_null(row) {
            return exec_err!("expected a non-NULL media URI");
        }
        return Ok(MediaRef {
            uri: uri.value(row).to_owned(),
            byte_offset: offset.is_valid(row).then(|| offset.value(row)),
            byte_len: len.is_valid(row).then(|| len.value(row)),
            etag: etag.is_valid(row).then(|| etag.value(row).to_owned()),
            mime: mime.is_valid(row).then(|| mime.value(row).to_owned()),
        });
    }
    let uri = match values.data_type() {
        DataType::Utf8 => values.as_string::<i32>().value(row),
        DataType::LargeUtf8 => values.as_string::<i64>().value(row),
        DataType::Utf8View => values.as_string_view().value(row),
        _ => return exec_err!("unsupported media reference type"),
    };
    Ok(MediaRef {
        uri: uri.to_owned(),
        byte_offset: None,
        byte_len: None,
        etag: None,
        mime: None,
    })
}

struct PromptBatch {
    rows: RecordBatch,
    values: ArrayRef,
    media: Option<ArrayRef>,
    offset: usize,
    carry: Option<PreparedRow>,
}

struct PromptSlice {
    rows: RecordBatch,
    batch: Option<PreparedBatch>,
}

impl PromptBatch {
    fn skip_row(&self, row: usize) -> bool {
        !has_value(self.values.as_ref(), row)
            || self
                .media
                .as_ref()
                .is_some_and(|media| !has_value(media.as_ref(), row))
    }

    fn slice_range(&self, batch_size: usize) -> Range<usize> {
        let start = self.offset;
        let end = start + (self.rows.num_rows() - start).min(batch_size);
        let skipped = self.skip_row(start);
        let end = (start + 1..end)
            .find(|&row| self.skip_row(row) != skipped)
            .unwrap_or(end);
        start..end
    }
}
