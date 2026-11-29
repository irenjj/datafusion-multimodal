// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt;
use std::future::Future;
use std::io::{self, Cursor, Write};
use std::os::unix::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use arrow::array::{
    Array, ArrayAccessor, AsArray, BinaryBuilder, FixedSizeListArray, ListArray,
    StringArray, StringBuilder, StructArray, UInt32Builder,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{
    DataType, Field, Fields, Float32Type, Schema, UInt32Type, UInt64Type,
};
use arrow::ipc::{
    MessageHeader, reader::StreamReader, root_as_message, writer::StreamWriter,
};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion_common::{Result, plan_err};
use serde::Serialize;
use serde_json::{Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

use super::{
    CancellationToken, LlmBackend, LlmBackendError, LlmBatchResponse,
    LlmEmbeddingResponse, LlmMultimodalEmbedRequest, LlmOptions, LlmRequest,
    LlmRerankDocument, LlmRerankRequest, LlmResponse, LlmUsage, SchemaMode, TaskKind,
};
use crate::sanitize::{sanitized_detail, single_line};
use crate::{ErrorCode, ResolvedMedia};

const MAGIC: &[u8; 8] = b"DF-AIIPC";
const VERSION: u16 = 1;
const HEADER_BYTES: usize = 18;
const DEFAULT_FRAME_BYTES: usize = 64 << 20;
const MAX_FRAME_BYTES: usize = 256 << 20;
const MAX_METADATA_BYTES: usize = 1 << 20;
const IO_CHUNK_BYTES: usize = 16 << 10;

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

type IpcResult<T> = std::result::Result<T, LlmBackendError>;

/// Socket lifetime policy for the Arrow IPC inference backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArrowIpcConnectionReuse {
    /// Open one socket for each attempt and close it on completion or cancellation.
    #[default]
    PerRequest,
}

/// Runtime configuration for a local Arrow IPC inference endpoint.
#[derive(Clone)]
pub struct ArrowIpcConfig {
    /// Filesystem path of the sidecar's Unix domain socket.
    pub socket_path: PathBuf,
    /// Deadline for connecting, writing the request, and reading the response.
    pub request_timeout: Duration,
    /// Maximum size of either Arrow stream frame. The hard limit is 256 MiB.
    pub max_frame_bytes: usize,
    /// Connection lifetime policy.
    pub connection_reuse: ArrowIpcConnectionReuse,
}

impl ArrowIpcConfig {
    /// Uses a 30-second deadline, 64 MiB Arrow frames, and one connection per attempt.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            request_timeout: Duration::from_secs(30),
            max_frame_bytes: DEFAULT_FRAME_BYTES,
            connection_reuse: ArrowIpcConnectionReuse::default(),
        }
    }
}

impl fmt::Debug for ArrowIpcConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrowIpcConfig")
            .field("request_timeout", &self.request_timeout)
            .field("max_frame_bytes", &self.max_frame_bytes)
            .field("connection_reuse", &self.connection_reuse)
            .finish_non_exhaustive()
    }
}

/// Sends inference batches as Arrow IPC streams to a local Unix domain socket.
#[derive(Debug)]
pub struct ArrowIpcBackend {
    config: ArrowIpcConfig,
}

impl ArrowIpcBackend {
    /// Validates the path and limits. The socket is opened on the first request.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use datafusion_ai::llm::{ArrowIpcBackend, ArrowIpcConfig, LlmProviderRegistry};
    /// let backend = ArrowIpcBackend::try_new(ArrowIpcConfig::new("/run/user/1000/ai.sock"))?;
    /// LlmProviderRegistry::default().register_with_limit("gpu", Arc::new(backend), 4)?;
    /// # Ok::<(), datafusion_common::DataFusionError>(())
    /// ```
    pub fn try_new(config: ArrowIpcConfig) -> Result<Self> {
        let path = &config.socket_path;
        if path.as_os_str().is_empty()
            || path.as_os_str().as_encoded_bytes().contains(&0)
            || SocketAddr::from_pathname(path).is_err()
        {
            return plan_err!("invalid Arrow IPC socket path");
        }
        if config.request_timeout.is_zero() {
            return plan_err!("Arrow IPC request timeout must be positive");
        }
        if !(1..=MAX_FRAME_BYTES).contains(&config.max_frame_bytes) {
            return plan_err!(
                "Arrow IPC frame limit must be between 1 and {MAX_FRAME_BYTES} bytes"
            );
        }
        Ok(Self { config })
    }

    async fn infer<'a, T>(
        &self,
        metadata: RequestMetadata<'_>,
        rows: impl ExactSizeIterator<Item = RequestRow<'a>> + Send,
        cancel: CancellationToken,
        output: impl FnMut(&ResponseColumns<'_>, usize) -> IpcResult<T> + Send,
    ) -> IpcResult<LlmBatchResponse<T>> {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        let row_count = rows.len();
        if row_count
            .checked_mul(metadata.dimension as usize)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .is_none_or(|bytes| bytes > self.config.max_frame_bytes)
        {
            return Err(permanent(
                "Arrow IPC embeddings exceed the response frame byte limit",
            ));
        }
        let metadata_bytes = encode_metadata(&metadata)?;
        let frame = encode_request(rows, self.config.max_frame_bytes, &cancel)?;
        let response = match self.config.connection_reuse {
            ArrowIpcConnectionReuse::PerRequest => {
                self.exchange(
                    UnixStream::connect(&self.config.socket_path),
                    &metadata_bytes,
                    &frame,
                    &cancel,
                )
                .await?
            }
        };

        decode_response(
            &response,
            metadata.dimension,
            row_count,
            &self.config.socket_path,
            output,
        )
    }

    async fn exchange(
        &self,
        connect: impl Future<Output = io::Result<UnixStream>>,
        metadata: &[u8],
        frame: &[u8],
        cancel: &CancellationToken,
    ) -> IpcResult<Vec<u8>> {
        let exchange = async {
            let mut socket = connect
                .await
                .map_err(|error| transport_error(error.kind(), "connect"))?;
            for bytes in [
                Header::encode(metadata.len(), frame.len()).as_slice(),
                metadata,
                frame,
            ] {
                socket
                    .write_all(bytes)
                    .await
                    .map_err(|error| transport_error(error.kind(), "write request"))?;
            }

            let mut header = [0; HEADER_BYTES];
            socket
                .read_exact(&mut header)
                .await
                .map_err(|error| transport_error(error.kind(), "read response header"))?;
            let length = Header::decode_response(header, self.config.max_frame_bytes)?;
            read_frame(&mut socket, length).await
        };

        // The exchange owns the socket. Exiting the select drops it before returning.
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(LlmBackendError::Cancelled),
            () = tokio::time::sleep(self.config.request_timeout) => {
                Err(transient("Arrow IPC request timed out"))
            }
            response = exchange => response,
        }
    }
}

#[async_trait]
impl LlmBackend for ArrowIpcBackend {
    fn default_batch_size_for(&self, kind: TaskKind) -> usize {
        match kind {
            // The existing completion and text-only embedding interfaces return
            // request-wide errors. Use one row by default for those SQL paths.
            TaskKind::Chat | TaskKind::Vision | TaskKind::Embed => 1,
            TaskKind::Rerank => 32,
        }
    }

    async fn generate(
        &self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> IpcResult<LlmResponse> {
        let kind = if request.media.iter().any(Option::is_some) {
            TaskKind::Vision
        } else {
            TaskKind::Chat
        };
        let rows = prompt_rows(&request)?;
        let response = self
            .infer(
                RequestMetadata::new(kind, &request.model, &request.options)?,
                rows,
                cancel,
                |columns, row| Ok(value_at(columns.text, row).map(str::to_owned)),
            )
            .await?;
        Ok(LlmResponse {
            outputs: response.outputs.into_iter().collect::<IpcResult<_>>()?,
            usage: response.usage,
        })
    }

    async fn embed(
        &self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> IpcResult<LlmEmbeddingResponse> {
        let rows = prompt_rows(&request)?;
        let response = self
            .infer(
                RequestMetadata::new(TaskKind::Embed, &request.model, &request.options)?,
                rows,
                cancel,
                |columns, row| columns.embedding(row),
            )
            .await?;
        Ok(LlmEmbeddingResponse {
            outputs: response.outputs.into_iter().collect::<IpcResult<_>>()?,
            usage: response.usage,
        })
    }

    async fn embed_multimodal(
        &self,
        request: LlmMultimodalEmbedRequest,
        cancel: CancellationToken,
    ) -> IpcResult<LlmBatchResponse<Vec<f32>>> {
        let rows = request.inputs.iter().map(|input| RequestRow {
            prompt: input.text.as_deref().unwrap_or_default(),
            candidate: None,
            media: &input.media,
        });
        self.infer(
            RequestMetadata::new(TaskKind::Embed, &request.model, &request.options)?,
            rows,
            cancel,
            |columns, row| columns.embedding(row),
        )
        .await
    }

    async fn rerank(
        &self,
        request: LlmRerankRequest,
        cancel: CancellationToken,
    ) -> IpcResult<LlmBatchResponse<f32>> {
        let rows = request.documents.iter().map(|document| {
            let (candidate, media) = match document {
                LlmRerankDocument::Text(text) => (Some(text.as_str()), &[][..]),
                LlmRerankDocument::Media(media) => (None, media.as_slice()),
            };
            RequestRow {
                prompt: &request.query,
                candidate,
                media,
            }
        });
        self.infer(
            RequestMetadata::new(TaskKind::Rerank, &request.model, &request.options)?,
            rows,
            cancel,
            |columns, row| columns.score(row),
        )
        .await
    }
}

struct RequestRow<'a> {
    prompt: &'a str,
    candidate: Option<&'a str>,
    media: &'a [ResolvedMedia],
}

fn prompt_rows(
    request: &LlmRequest,
) -> IpcResult<impl ExactSizeIterator<Item = RequestRow<'_>>> {
    if request.prompts.len() != request.media.len() {
        return Err(permanent(
            "Arrow IPC request must have one media slot per prompt",
        ));
    }
    Ok(request
        .prompts
        .iter()
        .zip(&request.media)
        .map(|(prompt, media)| RequestRow {
            prompt,
            candidate: None,
            media: media.as_deref().unwrap_or_default(),
        }))
}

#[derive(Serialize)]
struct RequestMetadata<'a> {
    task_kind: &'static str,
    model: &'a str,
    options_json: InferenceOptions<'a>,
    response_schema: Option<&'a Value>,
    request_id: String,
    #[serde(skip)]
    dimension: i32,
}

// The sidecar receives inference controls. SQL scheduling, retry, and media
// resolution options are consumed by the Rust executor.
#[derive(Serialize)]
struct InferenceOptions<'a> {
    dimension: Option<u32>,
    system_message: Option<&'a str>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    top_p: Option<f64>,
    stop: Option<&'a [String]>,
    schema_mode: &'static str,
    extra_body: Option<&'a Map<String, Value>>,
}

impl<'a> RequestMetadata<'a> {
    fn new(kind: TaskKind, model: &'a str, options: &'a LlmOptions) -> IpcResult<Self> {
        let (task_kind, dimension) = match kind {
            TaskKind::Chat => ("chat", 0),
            TaskKind::Vision => ("vision", 0),
            TaskKind::Embed => (
                "embed",
                options
                    .embedding_dimension()
                    .map_err(|_| permanent("invalid Arrow IPC embedding dimension"))?,
            ),
            TaskKind::Rerank => ("rerank", 0),
        };
        let request_number = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            task_kind,
            model,
            options_json: InferenceOptions {
                dimension: (kind == TaskKind::Embed).then_some(dimension as u32),
                system_message: options.system_message.as_deref(),
                temperature: options.temperature,
                max_tokens: options.max_tokens,
                top_p: options.top_p,
                stop: options.stop.as_deref(),
                schema_mode: match options.schema_mode {
                    SchemaMode::Strict => "strict",
                    SchemaMode::JsonObject => "json_object",
                    SchemaMode::PromptOnly => "prompt_only",
                },
                extra_body: options.extra_body.as_ref(),
            },
            response_schema: options.response_schema.as_ref(),
            request_id: format!("{}-{request_number}", std::process::id()),
            dimension,
        })
    }
}

fn encode_metadata(metadata: &RequestMetadata<'_>) -> IpcResult<Vec<u8>> {
    let mut frame = BoundedBuffer::new(MAX_METADATA_BYTES);
    serde_json::to_writer(&mut frame, metadata).map_err(|_| {
        permanent("could not encode Arrow IPC metadata within its byte limit")
    })?;
    Ok(frame.bytes)
}

fn encode_request<'a>(
    rows: impl Iterator<Item = RequestRow<'a>>,
    limit: usize,
    cancel: &CancellationToken,
) -> IpcResult<Vec<u8>> {
    let mut ids = UInt32Builder::new();
    let mut prompts = StringBuilder::new();
    let mut candidates = StringBuilder::new();
    let mut media_bytes = BinaryBuilder::new();
    let mut mime_types = StringBuilder::new();
    let mut offsets = vec![0];
    let mut items = 0;
    let mut remaining = limit;

    for (id, row) in rows.enumerate() {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        // Account for the ID, three offsets, and the variable-width values
        // before copying them into builders. The writer bounds Arrow overhead.
        consume(&mut remaining, 16)?;
        consume(&mut remaining, row.prompt.len())?;
        consume(&mut remaining, row.candidate.map_or(0, str::len))?;
        ids.append_value(id as u32);
        prompts.append_value(row.prompt);
        candidates.append_option(row.candidate);
        for media in row.media {
            let mime = media
                .mime
                .as_deref()
                .or_else(|| super::image::detect_mime(&media.bytes))
                .unwrap_or("application/octet-stream");
            consume(&mut remaining, 12)?;
            consume(&mut remaining, media.bytes.len())?;
            consume(&mut remaining, mime.len())?;
            media_bytes.append_value(&media.bytes);
            mime_types.append_value(mime);
            items += 1;
        }
        offsets.push(items);
    }

    let media_fields = Fields::from(vec![
        Field::new("bytes", DataType::Binary, false),
        Field::new("mime_type", DataType::Utf8, false),
        Field::new("uri", DataType::Utf8, true),
    ]);
    let media_items = StructArray::new(
        media_fields.clone(),
        vec![
            Arc::new(media_bytes.finish()),
            Arc::new(mime_types.finish()),
            // ResolvedMedia carries bytes and MIME type without a source URI.
            Arc::new(StringArray::new_null(items as usize)),
        ],
        None,
    );
    let item = Arc::new(Field::new("item", DataType::Struct(media_fields), false));
    let media = ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(offsets.into()),
        Arc::new(media_items),
        None,
    );
    let schema = Schema::new(vec![
        Field::new("row_id", DataType::UInt32, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("candidate", DataType::Utf8, true),
        Field::new("media", DataType::List(item), false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(ids.finish()),
            Arc::new(prompts.finish()),
            Arc::new(candidates.finish()),
            Arc::new(media),
        ],
    )
    .map_err(|_| permanent("could not build Arrow IPC request batch"))?;
    encode_batch(&batch, limit)
}

fn consume(remaining: &mut usize, bytes: usize) -> IpcResult<()> {
    *remaining = remaining
        .checked_sub(bytes)
        .ok_or_else(|| permanent("Arrow IPC request exceeds its frame byte limit"))?;
    Ok(())
}

fn encode_batch(batch: &RecordBatch, limit: usize) -> IpcResult<Vec<u8>> {
    let mut frame = BoundedBuffer::new(limit);
    let result = (|| {
        let mut writer = StreamWriter::try_new(&mut frame, &batch.schema())?;
        writer.write(batch)?;
        writer.finish()
    })();
    result.map_err(|_| {
        permanent("could not encode Arrow IPC batch within its frame byte limit")
    })?;
    Ok(frame.bytes)
}

struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl BoundedBuffer {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }
}

impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let start = self.bytes.len();
        if bytes.len() > self.limit - start {
            return Err(io::Error::other("Arrow IPC frame byte limit exceeded"));
        }
        let capacity = self.bytes.capacity();
        let end = start + bytes.len();
        if end > capacity {
            let target = end.max(capacity * 2).min(self.limit);
            self.bytes.try_reserve_exact(target - start).map_err(|_| {
                io::Error::other("could not allocate Arrow IPC frame buffer")
            })?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Header;

impl Header {
    fn encode(metadata_length: usize, frame_length: usize) -> [u8; HEADER_BYTES] {
        let mut bytes = [0; HEADER_BYTES];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..10].copy_from_slice(&VERSION.to_be_bytes());
        bytes[10..14].copy_from_slice(&(metadata_length as u32).to_be_bytes());
        bytes[14..18].copy_from_slice(&(frame_length as u32).to_be_bytes());
        bytes
    }

    fn decode_response(bytes: [u8; HEADER_BYTES], limit: usize) -> IpcResult<usize> {
        if &bytes[..8] != MAGIC {
            return Err(permanent("invalid Arrow IPC response magic"));
        }
        if u16::from_be_bytes(bytes[8..10].try_into().unwrap()) != VERSION {
            return Err(permanent("unsupported Arrow IPC response version"));
        }
        if bytes[10..14] != [0; 4] {
            return Err(permanent("Arrow IPC response must omit metadata"));
        }
        let length = u32::from_be_bytes(bytes[14..18].try_into().unwrap()) as usize;
        if length == 0 || length > limit {
            return Err(permanent("invalid Arrow IPC response frame length"));
        }
        Ok(length)
    }
}

async fn read_frame(socket: &mut UnixStream, length: usize) -> IpcResult<Vec<u8>> {
    let mut frame = BoundedBuffer::new(length);
    let mut chunk = Box::new([0; IO_CHUNK_BYTES]);
    while frame.bytes.len() < length {
        let size = (length - frame.bytes.len()).min(chunk.len());
        let count = socket
            .read(&mut chunk[..size])
            .await
            .map_err(|error| transport_error(error.kind(), "read response frame"))?;
        if count == 0 {
            return Err(permanent("truncated Arrow IPC response frame"));
        }
        frame
            .write_all(&chunk[..count])
            .map_err(|_| permanent("could not buffer the Arrow IPC response frame"))?;
    }
    Ok(frame.bytes)
}

fn transport_error(kind: io::ErrorKind, operation: &str) -> LlmBackendError {
    match kind {
        io::ErrorKind::UnexpectedEof => permanent("truncated Arrow IPC response frame"),
        io::ErrorKind::InvalidInput | io::ErrorKind::PermissionDenied => {
            permanent(format!("could not {operation} over Arrow IPC"))
        }
        _ => transient(format!("could not {operation} over Arrow IPC")),
    }
}

fn response_schema(dimension: i32) -> Schema {
    Schema::new(vec![
        Field::new("row_id", DataType::UInt32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dimension,
            ),
            true,
        ),
        Field::new("score", DataType::Float32, true),
        Field::new("error_code", DataType::Utf8, true),
        Field::new("error_message", DataType::Utf8, true),
        Field::new("input_tokens", DataType::UInt64, true),
        Field::new("output_tokens", DataType::UInt64, true),
    ])
}

fn decode_response<T>(
    frame: &[u8],
    dimension: i32,
    row_count: usize,
    socket_path: &Path,
    mut output: impl FnMut(&ResponseColumns<'_>, usize) -> IpcResult<T>,
) -> IpcResult<LlmBatchResponse<T>> {
    validate_ipc_frame(frame, row_count)?;
    let reader = StreamReader::try_new(Cursor::new(frame), None)
        .map_err(|_| permanent("invalid Arrow IPC response schema"))?;
    if reader.schema().fields() != response_schema(dimension).fields() {
        return Err(permanent("unexpected Arrow IPC response fields or types"));
    }
    let mut outputs: Vec<_> = std::iter::repeat_with(|| None).take(row_count).collect();
    let mut usage = None;
    for batch in reader {
        let batch = batch.map_err(|_| permanent("invalid Arrow IPC response batch"))?;
        let ids = batch.column(0).as_primitive::<UInt32Type>();
        let columns = ResponseColumns {
            text: batch.column(1).as_string::<i32>(),
            embeddings: batch.column(2).as_fixed_size_list(),
            scores: batch.column(3).as_primitive::<Float32Type>(),
        };
        let codes = batch.column(4).as_string::<i32>();
        let messages = batch.column(5).as_string::<i32>();
        let input_tokens = batch.column(6).as_primitive::<UInt64Type>();
        let output_tokens = batch.column(7).as_primitive::<UInt64Type>();
        for (row, id) in ids.iter().enumerate() {
            let slot = id
                .and_then(|id| outputs.get_mut(id as usize))
                .ok_or_else(|| permanent("unknown Arrow IPC response row_id"))?;
            if slot.is_some() {
                return Err(permanent("duplicate Arrow IPC response row_id"));
            }
            *slot = Some(match (value_at(codes, row), value_at(messages, row)) {
                (Some(code), message) => Err(row_error(code, message, socket_path)),
                (None, Some(_)) => {
                    Err(invalid_response("Arrow IPC row error has no code"))
                }
                (None, None) => output(&columns, row),
            });
            add_usage(
                &mut usage,
                value_at(input_tokens, row),
                value_at(output_tokens, row),
            )?;
        }
    }
    let outputs = outputs
        .into_iter()
        .map(|row| row.ok_or_else(|| permanent("missing Arrow IPC response row_id")))
        .collect::<IpcResult<_>>()?;
    Ok(LlmBatchResponse { outputs, usage })
}

// Validate nested lengths before StreamReader allocates from IPC metadata.
// Version 1 uses the continuation marker and EOS, with no compression or dictionaries.
fn validate_ipc_frame(mut frame: &[u8], row_count: usize) -> IpcResult<()> {
    let invalid = || permanent("invalid Arrow IPC response stream framing");
    let mut seen_schema = false;
    let mut rows_left = row_count;
    loop {
        let (prefix, rest) = frame.split_first_chunk::<8>().ok_or_else(invalid)?;
        if prefix[..4] != [0xff; 4] {
            return Err(invalid());
        }
        let length = u32::from_le_bytes(prefix[4..].try_into().unwrap()) as usize;
        if length == 0 {
            return if seen_schema && rest.is_empty() {
                Ok(())
            } else {
                Err(invalid())
            };
        }
        let (metadata, rest) = rest.split_at_checked(length).ok_or_else(invalid)?;
        let message = root_as_message(metadata).map_err(|_| invalid())?;
        let body_length = usize::try_from(message.bodyLength()).map_err(|_| invalid())?;
        let (body, rest) = rest.split_at_checked(body_length).ok_or_else(invalid)?;
        match message.header_type() {
            MessageHeader::Schema if !seen_schema && body.is_empty() => {
                seen_schema = true
            }
            MessageHeader::RecordBatch if seen_schema => {
                let batch = message.header_as_record_batch().ok_or_else(invalid)?;
                if batch.compression().is_some() {
                    return Err(permanent(
                        "compressed Arrow IPC response batches are unsupported",
                    ));
                }
                let rows = usize::try_from(batch.length()).map_err(|_| invalid())?;
                rows_left = rows_left
                    .checked_sub(rows)
                    .ok_or_else(|| permanent("too many Arrow IPC response rows"))?;
            }
            _ => return Err(invalid()),
        }
        frame = rest;
    }
}

struct ResponseColumns<'a> {
    text: &'a StringArray,
    embeddings: &'a FixedSizeListArray,
    scores: &'a arrow::array::Float32Array,
}

impl ResponseColumns<'_> {
    fn embedding(&self, row: usize) -> IpcResult<Vec<f32>> {
        if self.embeddings.is_null(row) {
            return Err(invalid_response("missing Arrow IPC row embedding"));
        }
        let values = self.embeddings.value(row);
        let values = values.as_primitive::<Float32Type>();
        if values.null_count() != 0
            || values.values().iter().any(|value| !value.is_finite())
        {
            return Err(invalid_response("invalid Arrow IPC row embedding values"));
        }
        Ok(values.values().to_vec())
    }

    fn score(&self, row: usize) -> IpcResult<f32> {
        value_at(self.scores, row)
            .filter(|score| score.is_finite())
            .ok_or_else(|| invalid_response("missing or non-finite Arrow IPC row score"))
    }
}

fn value_at<A: ArrayAccessor + Copy>(array: A, row: usize) -> Option<A::Item> {
    array.is_valid(row).then(|| array.value(row))
}

fn add_usage(
    usage: &mut Option<LlmUsage>,
    input: Option<u64>,
    output: Option<u64>,
) -> IpcResult<()> {
    let (input, output) = match (input, output) {
        (None, None) => return Ok(()),
        (Some(input), Some(output)) => (input, output),
        _ => return Err(permanent("incomplete Arrow IPC response usage")),
    };
    let usage = usage.get_or_insert(LlmUsage {
        input_tokens: 0,
        output_tokens: 0,
    });
    let overflow = || permanent("Arrow IPC response usage overflow");
    usage.input_tokens = usage.input_tokens.checked_add(input).ok_or_else(overflow)?;
    usage.output_tokens = usage
        .output_tokens
        .checked_add(output)
        .ok_or_else(overflow)?;
    Ok(())
}

fn row_error(code: &str, message: Option<&str>, socket_path: &Path) -> LlmBackendError {
    let code = match code {
        "RATE_LIMITED" => ErrorCode::RateLimited,
        "TRANSIENT_HTTP" => ErrorCode::TransientHttp,
        "TIMEOUT" => ErrorCode::Timeout,
        "PERMANENT_HTTP" => ErrorCode::PermanentHttp,
        "INVALID_RESPONSE" => ErrorCode::InvalidResponse,
        "SCHEMA_MISMATCH" => ErrorCode::SchemaMismatch,
        "CANCELLED" => ErrorCode::Cancelled,
        _ => return invalid_response("unknown Arrow IPC row error code"),
    };
    let detail = message
        .filter(|detail| detail.len() <= 4096)
        .and_then(sanitized_detail)
        .filter(|detail| {
            // Sidecar errors may contain the local path, including a relative name.
            !detail.contains(['/', '\\'])
                && !socket_path.iter().any(|part| {
                    let part = single_line(&part.to_string_lossy());
                    !part.is_empty() && detail.contains(&part)
                })
        })
        .map(|mut detail| {
            detail.truncate(detail.floor_char_boundary(256));
            detail
        });
    let message =
        detail.unwrap_or_else(|| "Arrow IPC inference failed for the row".into());
    match code {
        ErrorCode::RateLimited => LlmBackendError::RateLimited {
            retry_after: None,
            message,
        },
        ErrorCode::TransientHttp | ErrorCode::Timeout => transient(message),
        ErrorCode::PermanentHttp => permanent(message),
        ErrorCode::InvalidResponse => invalid_response(message),
        ErrorCode::SchemaMismatch => LlmBackendError::SchemaMismatch { message },
        ErrorCode::Cancelled => LlmBackendError::Cancelled,
    }
}

fn permanent(message: impl Into<String>) -> LlmBackendError {
    LlmBackendError::Permanent {
        status: None,
        message: message.into(),
    }
}

fn transient(message: impl Into<String>) -> LlmBackendError {
    LlmBackendError::Transient {
        status: None,
        message: message.into(),
    }
}

fn invalid_response(message: impl Into<String>) -> LlmBackendError {
    LlmBackendError::InvalidResponse {
        status: None,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::future::{pending, ready};
    use std::pin::pin;

    use arrow::array::{
        ArrayRef, Float32Array, UInt32Array, UInt64Array, new_null_array,
    };
    use bytes::Bytes;
    use futures::poll;
    use serde_json::json;

    use super::*;

    fn backend() -> ArrowIpcBackend {
        ArrowIpcBackend::try_new(ArrowIpcConfig {
            request_timeout: Duration::from_secs(1),
            max_frame_bytes: 8 << 20,
            ..ArrowIpcConfig::new("/tmp/secret/ipc.sock")
        })
        .unwrap()
    }

    fn batch(kind: TaskKind, dimension: i32, ids: Vec<u32>) -> RecordBatch {
        let schema = Arc::new(response_schema(dimension));
        let len = ids.len();
        let mut columns: Vec<_> = schema
            .fields()
            .iter()
            .map(|field| new_null_array(field.data_type(), len))
            .collect();
        match kind {
            TaskKind::Chat | TaskKind::Vision => {
                columns[1] = Arc::new(StringArray::from_iter_values(
                    ids.iter().map(u32::to_string),
                ));
            }
            TaskKind::Embed => {
                let DataType::FixedSizeList(field, _) = schema.field(2).data_type()
                else {
                    unreachable!()
                };
                let vectors =
                    Float32Array::from_iter_values(ids.iter().flat_map(|&id| {
                        std::iter::repeat_n(id as f32, dimension as usize)
                    }));
                columns[2] = Arc::new(FixedSizeListArray::new(
                    Arc::clone(field),
                    dimension,
                    Arc::new(vectors),
                    None,
                ));
            }
            TaskKind::Rerank => {
                columns[3] = Arc::new(Float32Array::from_iter_values(
                    ids.iter().map(|&id| id as f32),
                ));
            }
        }
        columns[6] = Arc::new(UInt64Array::from_value(2, len));
        columns[7] = Arc::new(UInt64Array::from_value(1, len));
        columns[0] = Arc::new(UInt32Array::from(ids));
        RecordBatch::try_new(schema, columns).unwrap()
    }

    #[test]
    fn four_tasks_round_trip_request_metadata_media_and_outputs() {
        let jpeg = b"\xff\xd8\xff\xd9";
        let mp4 = b"\0\0\0\x18ftypisom\0\0\0\0isommp42";
        let media: Vec<_> = [jpeg.as_slice(), mp4.as_slice()]
            .into_iter()
            .map(|bytes| ResolvedMedia {
                bytes: Bytes::from_static(bytes),
                mime: None,
                etag: None,
            })
            .collect();
        let mut previous_request_id = Value::Null;
        for (kind, task_name) in [
            (TaskKind::Chat, "chat"),
            (TaskKind::Vision, "vision"),
            (TaskKind::Embed, "embed"),
            (TaskKind::Rerank, "rerank"),
        ] {
            let response_schema = matches!(kind, TaskKind::Chat | TaskKind::Vision)
                .then(|| json!({"type": "object"}));
            let options = LlmOptions {
                dimension: (kind == TaskKind::Embed).then_some(3),
                response_schema: response_schema.clone(),
                temperature: Some(0.25),
                ..LlmOptions::default()
            };
            let metadata = RequestMetadata::new(kind, "example", &options).unwrap();
            let decoded: Value =
                serde_json::from_slice(&encode_metadata(&metadata).unwrap()).unwrap();
            assert_eq!(decoded["task_kind"], task_name);
            assert_eq!(decoded["model"], "example");
            assert_eq!(
                decoded["options_json"]["dimension"],
                json!(options.dimension)
            );
            assert_eq!(decoded["options_json"]["temperature"], 0.25);
            assert_eq!(decoded["response_schema"], json!(response_schema));
            assert!(decoded["request_id"].as_str().is_some());
            assert_ne!(decoded["request_id"], previous_request_id);
            previous_request_id = decoded["request_id"].clone();

            let has_media = kind != TaskKind::Chat;
            let rows = [
                RequestRow {
                    prompt: "query",
                    candidate: (kind == TaskKind::Rerank).then_some("document"),
                    media: &[],
                },
                RequestRow {
                    prompt: "query",
                    candidate: None,
                    media: if has_media { &media } else { &[] },
                },
            ];
            let frame = encode_request(
                rows.into_iter(),
                DEFAULT_FRAME_BYTES,
                &CancellationToken::new(),
            )
            .unwrap();
            let request = StreamReader::try_new(Cursor::new(frame), None)
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            assert_eq!(
                request.column(0).as_primitive::<UInt32Type>().values(),
                &[0, 1]
            );
            assert_eq!(request.column(1).as_string::<i32>().value(1), "query");
            assert_eq!(
                value_at(request.column(2).as_string::<i32>(), 0),
                (kind == TaskKind::Rerank).then_some("document"),
            );
            let lists = request.column(3).as_list::<i32>();
            assert_eq!(lists.value_length(0), 0);
            let list = lists.value(1);
            let list = list.as_struct();
            assert_eq!(list.len(), if has_media { 2 } else { 0 });
            if has_media {
                let binary = list.column(0).as_binary::<i32>();
                assert_eq!(binary.value(0), jpeg.as_slice());
                assert_eq!(binary.value(1), mp4.as_slice());
                let mime = list.column(1).as_string::<i32>();
                assert_eq!(mime.value(0), "image/jpeg");
                assert_eq!(mime.value(1), "video/mp4");
                assert_eq!(list.column(2).null_count(), 2);
            }

            let response = batch(kind, metadata.dimension, vec![1, 0]);
            let frame = encode_batch(&response, DEFAULT_FRAME_BYTES).unwrap();
            let result = decode_response(
                &frame,
                metadata.dimension,
                2,
                Path::new("test.sock"),
                |columns, row| match kind {
                    TaskKind::Chat | TaskKind::Vision => {
                        assert!(columns.embeddings.is_null(row));
                        Ok(columns.text.value(row).parse::<f32>().unwrap())
                    }
                    TaskKind::Embed => {
                        let vector = columns.embedding(row)?;
                        assert_eq!(vector, vec![vector[0]; 3]);
                        Ok(vector[0])
                    }
                    TaskKind::Rerank => {
                        assert!(columns.embeddings.is_null(row));
                        columns.score(row)
                    }
                },
            )
            .unwrap();
            assert_eq!(
                result
                    .outputs
                    .into_iter()
                    .collect::<IpcResult<Vec<_>>>()
                    .unwrap(),
                [0.0, 1.0]
            );
            let usage = result.usage.unwrap();
            assert_eq!((usage.input_tokens, usage.output_tokens), (4, 2));
        }
    }

    #[test]
    fn corrupted_ipc_and_oversized_request_fail_closed() {
        let response = batch(TaskKind::Chat, 0, vec![0]);
        let frame = encode_batch(&response, DEFAULT_FRAME_BYTES).unwrap();
        let mut huge_nested_length = frame.clone();
        huge_nested_length[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        for corrupted in [
            &frame[..frame.len() - 1],
            &huge_nested_length,
            &[frame.as_slice(), b"trailing"].concat(),
        ] {
            let error =
                decode_response(corrupted, 0, 1, Path::new("test.sock"), |_, _| Ok(()))
                    .unwrap_err();
            assert!(matches!(error, LlmBackendError::Permanent { .. }));
        }
        assert!(encode_batch(&response, 10).is_err());
        let options = LlmOptions {
            system_message: Some("x".repeat(MAX_METADATA_BYTES)),
            ..LlmOptions::default()
        };
        let metadata = RequestMetadata::new(TaskKind::Chat, "echo", &options).unwrap();
        assert!(encode_metadata(&metadata).is_err());
    }

    #[test]
    fn requires_exact_response_row_id_coverage_even_across_batches() {
        for (ids, expected) in [
            (vec![0], "missing"),
            (vec![0, 0], "duplicate"),
            (vec![0, 2], "unknown"),
            (vec![0, u32::MAX], "unknown"),
            (vec![0, 1, 2], "too many"),
        ] {
            let response = batch(TaskKind::Chat, 0, ids);
            let mut frame = Vec::new();
            let mut writer =
                StreamWriter::try_new(&mut frame, &response.schema()).unwrap();
            for row in 0..response.num_rows() {
                writer.write(&response.slice(row, 1)).unwrap();
            }
            writer.finish().unwrap();
            let error =
                decode_response(&frame, 0, 2, Path::new("test.sock"), |_, _| Ok(()))
                    .unwrap_err();
            assert!(matches!(error, LlmBackendError::Permanent { .. }));
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn row_errors_are_classified_sanitized_and_kept_with_their_id() {
        let response = batch(TaskKind::Rerank, 0, vec![1, 0]);
        let mut columns = response.columns().to_vec();
        columns[4] =
            Arc::new(StringArray::from(vec![Some("RATE_LIMITED"), None])) as ArrayRef;
        columns[5] =
            Arc::new(StringArray::from(vec![Some("please\n\t retry soon"), None]));
        let response = RecordBatch::try_new(response.schema(), columns).unwrap();
        let frame = encode_batch(&response, DEFAULT_FRAME_BYTES).unwrap();
        let path = Path::new("/tmp/private/socket.sock");
        let result =
            decode_response(&frame, 0, 2, path, |columns, row| columns.score(row))
                .unwrap();
        assert_eq!(*result.outputs[0].as_ref().unwrap(), 0.0);
        let error = result.outputs[1].as_ref().unwrap_err();
        assert_eq!(error.classification(), (ErrorCode::RateLimited, true));
        assert_eq!(error.to_string(), "rate limited: please retry soon");

        for detail in [
            "failure at s3://private/bucket",
            "socket failure /tmp/private/socket.sock",
            "failure for socket.sock",
        ] {
            let error = row_error("PERMANENT_HTTP", Some(detail), path);
            assert_eq!(error.to_string(), "Arrow IPC inference failed for the row");
        }
        for (wire, code, retry) in [
            ("TRANSIENT_HTTP", ErrorCode::TransientHttp, true),
            ("TIMEOUT", ErrorCode::TransientHttp, true),
            ("PERMANENT_HTTP", ErrorCode::PermanentHttp, false),
            ("INVALID_RESPONSE", ErrorCode::InvalidResponse, false),
            ("SCHEMA_MISMATCH", ErrorCode::SchemaMismatch, false),
            ("CANCELLED", ErrorCode::Cancelled, false),
            ("UNKNOWN", ErrorCode::InvalidResponse, false),
        ] {
            assert_eq!(row_error(wire, None, path).classification(), (code, retry));
        }
        assert!(!format!("{:?}", backend()).contains("ipc.sock"));
    }

    #[tokio::test]
    async fn validates_header_before_payload_and_rejects_truncated_response() {
        let backend = backend();
        let mut magic = Header::encode(0, 1);
        magic[0] ^= 1;
        let mut version = Header::encode(0, 1);
        version[9] ^= 1;
        for (reply, truncate, expected) in [
            (magic.as_slice(), false, "magic"),
            (version.as_slice(), false, "version"),
            (&Header::encode(1, 1), false, "metadata"),
            (&Header::encode(0, 0), false, "length"),
            (
                &Header::encode(0, backend.config.max_frame_bytes + 1),
                false,
                "length",
            ),
            (&Header::encode(0, 4)[..12], true, "truncated"),
            (&Header::encode(0, 4), true, "truncated"),
        ] {
            let (client, mut peer) = UnixStream::pair().unwrap();
            let cancel = CancellationToken::new();
            let exchange = backend.exchange(ready(Ok(client)), b"{}", b"x", &cancel);
            let (_, result) = tokio::join!(
                async {
                    let mut request = [0; HEADER_BYTES + 3];
                    peer.read_exact(&mut request).await.unwrap();
                    assert_eq!(&request[..HEADER_BYTES], &Header::encode(2, 1));
                    assert_eq!(&request[HEADER_BYTES..], b"{}x");
                    peer.write_all(reply).await.unwrap();
                    if truncate {
                        peer.shutdown().await.unwrap();
                    }
                    assert_eq!(peer.read(&mut [0]).await.unwrap(), 0);
                },
                exchange
            );
            let error = result.unwrap_err();
            assert!(
                matches!(error, LlmBackendError::Permanent { .. }),
                "{error}"
            );
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_and_cancellation_cover_pending_connect() {
        let backend = backend();
        for cancelled in [false, true] {
            let cancel = CancellationToken::new();
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let connect = async move {
                let _socket = socket;
                pending::<io::Result<UnixStream>>().await
            };
            let mut exchange = pin!(backend.exchange(connect, b"{}", b"x", &cancel));
            assert!(poll!(exchange.as_mut()).is_pending());
            if cancelled {
                cancel.cancel();
                assert!(matches!(exchange.await, Err(LlmBackendError::Cancelled)));
            } else {
                tokio::time::advance(backend.config.request_timeout).await;
                assert!(matches!(
                    exchange.await,
                    Err(LlmBackendError::Transient { .. })
                ));
            }
            assert_eq!(peer.read(&mut [0]).await.unwrap(), 0);
        }
    }

    #[tokio::test]
    async fn cancellation_drops_socket_during_partial_write() {
        let backend = backend();
        let cancel = CancellationToken::new();
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let frame = vec![7; backend.config.max_frame_bytes];
        let mut exchange =
            pin!(backend.exchange(ready(Ok(socket)), b"{}", &frame, &cancel));
        let mut prefix = [0; HEADER_BYTES + 3];
        tokio::select! {
            received = peer.read_exact(&mut prefix) => { received.unwrap(); }
            result = exchange.as_mut() => panic!("exchange completed before cancellation: {result:?}"),
        }
        assert_eq!(prefix[HEADER_BYTES + 2], 7);
        cancel.cancel();
        assert!(matches!(exchange.await, Err(LlmBackendError::Cancelled)));
        let mut pending_write = Vec::new();
        peer.read_to_end(&mut pending_write).await.unwrap();
        assert!(pending_write.len() < frame.len() - 1);
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_and_cancellation_drop_socket_during_partial_read() {
        let backend = backend();
        for cancelled in [false, true] {
            let cancel = CancellationToken::new();
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let mut exchange =
                pin!(backend.exchange(ready(Ok(socket)), b"{}", b"x", &cancel));
            let reply = async {
                peer.read_exact(&mut [0; HEADER_BYTES + 3]).await.unwrap();
                peer.write_all(&Header::encode(0, 8)).await.unwrap();
                peer.write_all(b"partial").await.unwrap();
            };
            tokio::select! {
                () = reply => {}
                result = exchange.as_mut() => panic!("exchange completed before response: {result:?}"),
            }
            assert!(poll!(exchange.as_mut()).is_pending());
            if cancelled {
                cancel.cancel();
                assert!(matches!(exchange.await, Err(LlmBackendError::Cancelled)));
            } else {
                tokio::time::advance(backend.config.request_timeout).await;
                assert!(matches!(
                    exchange.await,
                    Err(LlmBackendError::Transient { .. })
                ));
            }
            match peer.read(&mut [0]).await {
                Ok(0) => {}
                Err(error) if error.kind() == io::ErrorKind::ConnectionReset => {}
                result => {
                    panic!("socket still open after cancellation or deadline: {result:?}")
                }
            }
        }
    }
}
