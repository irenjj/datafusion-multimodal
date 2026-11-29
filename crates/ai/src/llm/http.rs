// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::fmt;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use datafusion_common::{Result, plan_datafusion_err, plan_err};
use reqwest::header::{AUTHORIZATION, HeaderValue, RETRY_AFTER};
use reqwest::{Certificate, Client, Response, StatusCode, Url};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::options::is_sensitive_key;
use super::schema::{openai_response_format, schema_system_message};
use super::{
    CancellationToken, LlmBackend, LlmBackendError, LlmBatchResponse,
    LlmEmbeddingResponse, LlmMultimodalEmbedRequest, LlmRequest, LlmRerankDocument,
    LlmRerankRequest, LlmResponse, LlmUsage, OnError, SchemaMode, TaskKind,
};
use crate::ResolvedMedia;
use crate::sanitize::{sanitized_detail, single_line};

const MAX_EMBEDDING_BATCH: usize = 32;
const MAX_RERANK_BATCH: usize = 32;

/// Runtime configuration for an OpenAI-compatible HTTP endpoint.
pub struct OpenAiHttpConfig {
    /// Provider root including any API path prefix, e.g. "http://host:8000/v1".
    pub base_url: String,
    /// Bearer token. Mutually exclusive with [Self::api_key_env].
    pub api_key: Option<String>,
    /// Environment variable validated at construction and read for each request.
    /// Mutually exclusive with [Self::api_key].
    pub api_key_env: Option<String>,
    /// Additional PEM-encoded CA certificates to trust for this endpoint.
    pub ca_cert_pem: Option<Vec<u8>>,
}

impl fmt::Debug for OpenAiHttpConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiHttpConfig").finish_non_exhaustive()
    }
}

/// A backend for OpenAI-compatible completions, embeddings, and reranking.
///
/// Register it in the [`LlmProviderRegistry`](super::LlmProviderRegistry) and select
/// that provider in the options for `llm()`, `vlm()`, `embed()`, or `rerank()`.
pub struct OpenAiHttpBackend {
    transport: Transport,
}

impl fmt::Debug for OpenAiHttpBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiHttpBackend").finish_non_exhaustive()
    }
}

impl OpenAiHttpBackend {
    /// Builds the backend and validates its provider root and credentials.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use datafusion_ai::llm::{LlmProviderRegistry, OpenAiHttpBackend, OpenAiHttpConfig};
    ///
    /// let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
    ///     base_url: "http://localhost:8000/v1".into(),
    ///     api_key: None,
    ///     api_key_env: None,
    ///     ca_cert_pem: None,
    /// })?;
    /// LlmProviderRegistry::default().register("local", Arc::new(backend))?;
    /// # Ok::<(), datafusion_common::DataFusionError>(())
    /// ```
    pub fn try_new(config: OpenAiHttpConfig) -> Result<Self> {
        Ok(Self {
            transport: Transport::try_new(config)?,
        })
    }
}

#[async_trait]
impl LlmBackend for OpenAiHttpBackend {
    fn max_batch_size(&self) -> Option<usize> {
        Some(1)
    }

    fn default_batch_size_for(&self, kind: TaskKind) -> usize {
        self.max_batch_size_for(kind).unwrap_or(1)
    }

    fn max_batch_size_for(&self, kind: TaskKind) -> Option<usize> {
        match kind {
            TaskKind::Embed => Some(MAX_EMBEDDING_BATCH),
            TaskKind::Rerank => Some(MAX_RERANK_BATCH),
            _ => self.max_batch_size(),
        }
    }

    async fn generate(
        &self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> std::result::Result<LlmResponse, LlmBackendError> {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        let legacy_chat = request.options.on_error != OnError::Envelope
            && request.media.iter().all(Option::is_none);
        let body = build_body(request)?;
        let response = self
            .transport
            .post_json(&["chat", "completions"], &body, &cancel)
            .await
            .and_then(ChatResponse::into_response);
        match response {
            Err(LlmBackendError::InvalidResponse { status, message }) if legacy_chat => {
                Err(LlmBackendError::Permanent { status, message })
            }
            other => other,
        }
    }

    async fn embed(
        &self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> std::result::Result<LlmEmbeddingResponse, LlmBackendError> {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        let count = request.prompts.len();
        if !(1..=MAX_EMBEDDING_BATCH).contains(&count) {
            return Err(permanent(
                None,
                "embeddings require between 1 and 32 prompts per request",
            ));
        }
        if request.media.len() != count || request.media.iter().any(Option::is_some) {
            return Err(permanent(
                None,
                "embeddings require one text input per prompt",
            ));
        }
        let dimension = request.options.embedding_dimension().map_err(|error| {
            LlmBackendError::SchemaMismatch {
                message: error.to_string(),
            }
        })? as usize;
        let mut body = json!({"model": request.model, "input": request.prompts});
        if request.options.send_dimensions == Some(true) {
            body["dimensions"] = json!(dimension);
        }
        let response: EmbeddingResponse = self
            .transport
            .post_json(&["embeddings"], &body, &cancel)
            .await?;
        response.into_response(count, dimension)
    }

    async fn embed_multimodal(
        &self,
        request: LlmMultimodalEmbedRequest,
        cancel: CancellationToken,
    ) -> std::result::Result<LlmBatchResponse<Vec<f32>>, LlmBackendError> {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        if !(1..=MAX_EMBEDDING_BATCH).contains(&request.inputs.len()) {
            return Err(permanent(
                None,
                "embeddings require between 1 and 32 inputs per request",
            ));
        }
        let dimension = request.options.embedding_dimension().map_err(|error| {
            LlmBackendError::SchemaMismatch {
                message: error.to_string(),
            }
        })? as usize;
        let use_objects = request.inputs.iter().any(|input| !input.media.is_empty());
        let (inputs, submitted) =
            HttpRows::prepare(request.inputs.into_iter().map(|input| {
                if input.media.iter().any(is_mp4) {
                    return Ok(Value::Array(media_blocks(
                        input.text.as_deref(),
                        &input.media,
                    )));
                }
                let image = single_image(&input.media)?;
                if input.text.is_none() && image.is_none() {
                    return Err(permanent(
                        None,
                        "embedding input requires text or an image",
                    ));
                }
                if !use_objects {
                    return Ok(json!(input.text));
                }
                let mut object = Map::new();
                if let Some(text) = input.text {
                    object.insert("text".into(), Value::String(text));
                }
                if let Some(image) = image {
                    object.insert("image".into(), Value::String(image_data_uri(image)));
                }
                Ok(Value::Object(object))
            }));
        let count = inputs.len();
        if count == 0 {
            return Ok(submitted.merge(Vec::new(), None));
        }
        let mut body = json!({"model": request.model});
        body["input"] = Value::Array(inputs);
        if request.options.send_dimensions == Some(true) {
            body["dimensions"] = json!(dimension);
        }
        let response: EmbeddingResponse = self
            .transport
            .post_json(&["embeddings"], &body, &cancel)
            .await?;
        let response = response.reorder()?;
        if response.outputs.len() != count {
            return Err(LlmBackendError::SchemaMismatch {
                message: format!(
                    "backend returned {} embeddings for {count} inputs",
                    response.outputs.len()
                ),
            });
        }
        let outputs = response.outputs.into_iter().map(|embedding| {
            if embedding.len() == dimension {
                Ok(embedding)
            } else {
                Err(LlmBackendError::SchemaMismatch {
                    message: format!("backend returned an embedding of dimension {}, expected {dimension}", embedding.len()),
                })
            }
        }).collect();
        Ok(submitted.merge(outputs, response.usage))
    }

    async fn rerank(
        &self,
        request: LlmRerankRequest,
        cancel: CancellationToken,
    ) -> std::result::Result<LlmBatchResponse<f32>, LlmBackendError> {
        if cancel.is_cancelled() {
            return Err(LlmBackendError::Cancelled);
        }
        if !(1..=MAX_RERANK_BATCH).contains(&request.documents.len()) {
            return Err(permanent(
                None,
                "rerank requires between 1 and 32 documents per request",
            ));
        }
        let (documents, submitted) =
            HttpRows::prepare(request.documents.into_iter().map(
                |document| match document {
                    LlmRerankDocument::Text(text) => Ok(Value::String(text)),
                    LlmRerankDocument::Media(images) => {
                        let image = single_image(&images)?.ok_or_else(|| {
                            permanent(None, "rerank media document requires an image")
                        })?;
                        Ok(json!({"image": image_data_uri(image)}))
                    }
                },
            ));
        let count = documents.len();
        if count == 0 {
            return Ok(submitted.merge(Vec::new(), None));
        }
        let mut body = json!({"model": request.model, "query": request.query});
        body["documents"] = Value::Array(documents);
        let response: RerankWireResponse = self
            .transport
            .post_json(&["rerank"], &body, &cancel)
            .await
            .map_err(|error| match error {
                LlmBackendError::InvalidResponse { message, .. } => {
                    LlmBackendError::SchemaMismatch { message }
                }
                other => other,
            })?;
        let response = response.into_response(count)?;
        Ok(submitted.merge(response.outputs, response.usage))
    }
}

struct HttpRows(Vec<std::result::Result<(), LlmBackendError>>);

impl HttpRows {
    fn prepare(
        values: impl Iterator<Item = std::result::Result<Value, LlmBackendError>>,
    ) -> (Vec<Value>, Self) {
        let mut ready = Vec::new();
        let slots = values
            .map(|value| value.map(|value| ready.push(value)))
            .collect();
        (ready, Self(slots))
    }

    fn merge<T>(
        self,
        outputs: Vec<std::result::Result<T, LlmBackendError>>,
        usage: Option<LlmUsage>,
    ) -> LlmBatchResponse<T> {
        let mut outputs = outputs.into_iter();
        let rows = self
            .0
            .into_iter()
            .map(|slot| {
                slot.and_then(|()| {
                    outputs.next().expect("validated HTTP response length")
                })
            })
            .collect();
        LlmBatchResponse {
            outputs: rows,
            usage,
        }
    }
}

fn single_image(
    images: &[ResolvedMedia],
) -> std::result::Result<Option<&ResolvedMedia>, LlmBackendError> {
    match images {
        [] => Ok(None),
        [image] => Ok(Some(image)),
        _ => Err(permanent(
            None,
            "this HTTP backend supports only one image per input",
        )),
    }
}

fn image_data_uri(image: &ResolvedMedia) -> String {
    let mime = image.mime.as_deref().unwrap_or("application/octet-stream");
    format!("data:{mime};base64,{}", base64(&image.bytes))
}

fn is_mp4(media: &ResolvedMedia) -> bool {
    media
        .mime
        .as_deref()
        .is_some_and(|mime| mime.eq_ignore_ascii_case("video/mp4"))
}

fn media_blocks(text: Option<&str>, media: &[ResolvedMedia]) -> Vec<Value> {
    let mut blocks = Vec::with_capacity(usize::from(text.is_some()) + media.len());
    if let Some(text) = text {
        blocks.push(json!({"type": "text", "text": text}));
    }
    blocks.extend(media.iter().map(|media| {
        let kind = if is_mp4(media) {
            "video_url"
        } else {
            "image_url"
        };
        json!({"type": kind, (kind): {"url": image_data_uri(media)}})
    }));
    blocks
}

fn build_body(
    request: LlmRequest,
) -> std::result::Result<Map<String, Value>, LlmBackendError> {
    let [prompt] = request.prompts.as_slice() else {
        return Err(permanent(
            None,
            "chat completions require exactly one prompt per request",
        ));
    };
    let [media] = request.media.as_slice() else {
        return Err(permanent(
            None,
            "chat completions require one media slot per prompt",
        ));
    };
    let options = &request.options;
    let mut body = options.extra_body.clone().unwrap_or_default();
    if contains_credential_key(&body) {
        return Err(permanent(
            None,
            "extra_body contains a sensitive credential key",
        ));
    }
    let mut system = options.system_message.as_deref().map(Cow::Borrowed);
    if let Some(schema) = &options.response_schema {
        if body.contains_key("response_format") {
            return Err(permanent(
                None,
                "response_schema conflicts with extra_body.response_format",
            ));
        }
        match options.schema_mode {
            SchemaMode::Strict => {
                let format = openai_response_format(schema)
                    .map_err(|error| permanent(None, &error.to_string()))?;
                body.insert("response_format".into(), format);
            }
            SchemaMode::JsonObject | SchemaMode::PromptOnly => {
                if options.schema_mode == SchemaMode::JsonObject {
                    body.insert("response_format".into(), json!({"type": "json_object"}));
                }
                let message = schema_system_message(schema, system.as_deref())
                    .map_err(|error| permanent(None, &error.to_string()))?;
                system = Some(Cow::Owned(message));
            }
        }
    }

    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(json!({"role": "system", "content": system}));
    }
    let content = if let Some(media) = media {
        Value::Array(media_blocks(Some(prompt), media))
    } else {
        json!(prompt)
    };
    messages.push(json!({"role": "user", "content": content}));
    body.insert("messages".into(), Value::Array(messages));
    body.insert("model".into(), Value::String(request.model));
    body.insert("stream".into(), Value::Bool(false));
    body.insert("n".into(), json!(1));
    for (key, value) in [
        ("temperature", json!(options.temperature)),
        ("max_tokens", json!(options.max_tokens)),
        ("top_p", json!(options.top_p)),
        ("stop", json!(options.stop)),
    ] {
        if !value.is_null() {
            body.insert(key.into(), value);
        }
    }
    Ok(body)
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied().unwrap_or_default();
        let third = chunk.get(2).copied().unwrap_or_default();
        let symbols = [
            first >> 2,
            ((first & 0b11) << 4) | (second >> 4),
            ((second & 0b1111) << 2) | (third >> 6),
            third & 0b111111,
        ];
        for (position, symbol) in symbols.into_iter().enumerate() {
            let character = if position <= chunk.len() {
                ALPHABET[usize::from(symbol)]
            } else {
                b'='
            };
            encoded.push(char::from(character));
        }
    }
    encoded
}

fn contains_credential_key(object: &Map<String, Value>) -> bool {
    fn nested(value: &Value) -> bool {
        match value {
            Value::Object(object) => contains_credential_key(object),
            Value::Array(values) => values.iter().any(nested),
            _ => false,
        }
    }
    object
        .iter()
        .any(|(key, value)| is_sensitive_key(key) || nested(value))
}

#[derive(Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
    usage: Option<ChatUsage>,
}

impl ChatResponse {
    fn into_response(self) -> std::result::Result<LlmResponse, LlmBackendError> {
        let mut choices = self.choices.into_iter();
        let choice = choices
            .next()
            .ok_or_else(|| LlmBackendError::InvalidResponse {
                status: None,
                message: "chat completions response has no choices".into(),
            })?;
        if choices.len() != 0 {
            return Err(LlmBackendError::InvalidResponse {
                status: None,
                message: "chat completions response must contain exactly one choice"
                    .into(),
            });
        }
        Ok(LlmResponse {
            outputs: vec![choice.message.content],
            usage: self.usage.map(|usage| LlmUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
            }),
        })
    }
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<Embedding>,
    usage: Option<EmbeddingUsage>,
}

#[derive(Deserialize)]
struct Embedding {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct EmbeddingUsage {
    #[serde(default)]
    prompt_tokens: u64,
}

impl EmbeddingResponse {
    fn into_response(
        self,
        count: usize,
        dimension: usize,
    ) -> std::result::Result<LlmEmbeddingResponse, LlmBackendError> {
        let response = self.reorder()?;
        response.validate(count, dimension)?;
        Ok(response)
    }

    fn reorder(mut self) -> std::result::Result<LlmEmbeddingResponse, LlmBackendError> {
        self.data.sort_unstable_by_key(|item| item.index);
        let outputs = self
            .data
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                if index != item.index {
                    return Err(LlmBackendError::SchemaMismatch {
                        message:
                            "embeddings response has duplicate or out-of-range indices"
                                .into(),
                    });
                }
                Ok(item.embedding)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(LlmEmbeddingResponse {
            outputs,
            usage: self.usage.map(|usage| LlmUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: 0,
            }),
        })
    }
}

#[derive(Deserialize)]
struct RerankWireResponse {
    results: Vec<RerankWireResult>,
    #[serde(default)]
    usage: Option<RerankWireUsage>,
    #[serde(default)]
    meta: Option<RerankWireMeta>,
}

#[derive(Deserialize)]
struct RerankWireResult {
    index: usize,
    #[serde(default)]
    relevance_score: Value,
}

#[derive(Deserialize)]
struct RerankWireMeta {
    #[serde(default)]
    billed_units: Option<RerankWireUsage>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RerankWireUsage {
    total_tokens: Option<u64>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl RerankWireUsage {
    fn into_usage(self) -> Option<LlmUsage> {
        if self.total_tokens.is_none()
            && self.input_tokens.is_none()
            && self.output_tokens.is_none()
        {
            return None;
        }
        let output_tokens = self.output_tokens.unwrap_or_default();
        let input_tokens = self.input_tokens.unwrap_or_else(|| {
            self.total_tokens
                .unwrap_or_default()
                .saturating_sub(output_tokens)
        });
        Some(LlmUsage {
            input_tokens,
            output_tokens,
        })
    }
}

impl RerankWireResponse {
    fn into_response(
        mut self,
        count: usize,
    ) -> std::result::Result<LlmBatchResponse<f32>, LlmBackendError> {
        if self.results.len() != count {
            return Err(LlmBackendError::SchemaMismatch {
                message: format!(
                    "backend returned {} results for {count} rerank documents",
                    self.results.len()
                ),
            });
        }
        self.results.sort_unstable_by_key(|item| item.index);
        let mut outputs = Vec::with_capacity(count);
        for (index, item) in self.results.into_iter().enumerate() {
            if index != item.index {
                return Err(LlmBackendError::SchemaMismatch {
                    message:
                        "rerank response has missing, duplicate or out-of-range indices"
                            .into(),
                });
            }
            outputs.push(relevance_score(&item.relevance_score));
        }
        let usage = self
            .usage
            .and_then(RerankWireUsage::into_usage)
            .or_else(|| self.meta?.billed_units?.into_usage());
        Ok(LlmBatchResponse { outputs, usage })
    }
}

fn relevance_score(value: &Value) -> std::result::Result<f32, LlmBackendError> {
    if let Some(score) = value.as_f64()
        && score.is_finite()
        && score.abs() <= f64::from(f32::MAX)
    {
        let rounded = score as f32;
        if rounded != 0.0 || score == 0.0 {
            return Ok(rounded);
        }
    }
    Err(LlmBackendError::SchemaMismatch {
        message: "relevance_score must be a finite number in Float32 range".into(),
    })
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

struct Transport {
    client: Client,
    base: Url,
    authorization: Option<Authorization>,
}

enum Authorization {
    Static(HeaderValue),
    Env(String),
}

impl Transport {
    fn try_new(config: OpenAiHttpConfig) -> Result<Self> {
        let base = parse_base_url(&config.base_url)?;
        let authorization = match (config.api_key, config.api_key_env) {
            (Some(_), Some(_)) => {
                return plan_err!(
                    "Set only one of api_key and api_key_env for the llm HTTP backend"
                );
            }
            (Some(key), None) => Some(Authorization::Static(bearer_header(&key)?)),
            (None, Some(env)) => {
                env_bearer_header(&env)?;
                Some(Authorization::Env(env))
            }
            (None, None) => None,
        };

        // A redirect can send credentials or inference data to a different endpoint.
        let mut builder = Client::builder()
            .use_rustls_tls()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never());
        let invalid_ca = || plan_datafusion_err!("Invalid llm HTTP ca_cert_pem");
        if let Some(pem) = &config.ca_cert_pem {
            // The Rustls build of reqwest accepts empty PEM bundles.
            if Certificate::from_pem_bundle(pem)
                .map_err(|_| invalid_ca())?
                .is_empty()
            {
                return Err(invalid_ca());
            }
            builder = builder.add_root_certificate(
                Certificate::from_pem(pem).map_err(|_| invalid_ca())?,
            );
        }
        let client = builder.build().map_err(|_| {
            if config.ca_cert_pem.is_some() {
                invalid_ca()
            } else {
                plan_datafusion_err!("Could not build the llm HTTP client")
            }
        })?;
        Ok(Self {
            client,
            base,
            authorization,
        })
    }

    pub(super) async fn post_json<B: Serialize, R: DeserializeOwned>(
        &self,
        path: &[&str],
        body: &B,
        cancel: &CancellationToken,
    ) -> std::result::Result<R, LlmBackendError> {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(LlmBackendError::Cancelled),
            result = async {
                let mut endpoint = self.base.clone();
                endpoint
                    .path_segments_mut()
                    .map_err(|_| permanent(None, "invalid llm HTTP endpoint path"))?
                    .pop_if_empty()
                    .extend(path.iter().copied());

                let mut request = self.client.post(endpoint).json(body);
                let authorization = match &self.authorization {
                    Some(Authorization::Static(header)) => Some(Cow::Borrowed(header)),
                    Some(Authorization::Env(env)) => Some(Cow::Owned(
                        env_bearer_header(env).map_err(|_| {
                            permanent(None, "Invalid or missing llm HTTP API key environment variable")
                        })?,
                    )),
                    None => None,
                };
                if let Some(authorization) = authorization.as_deref() {
                    request = request.header(AUTHORIZATION, authorization.clone());
                }
                let response = request.send().await.map_err(|error| transport_error(&error, path))?;
                let status = response.status();
                if !status.is_success() {
                    return Err(response_error(response, authorization.as_deref(), path).await);
                }
                let bytes = response.bytes().await.map_err(|error| transport_error(&error, path))?;
                serde_json::from_slice(&bytes).map_err(|_| LlmBackendError::InvalidResponse {
                    status: Some(status.as_u16()),
                    message: format!("invalid {} response", path.join(" ")),
                })
            } => result,
        }
    }
}

fn parse_base_url(base_url: &str) -> Result<Url> {
    if !base_url.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    }) {
        return plan_err!("llm HTTP base_url must begin with http:// or https://");
    }
    let base = Url::parse(base_url)
        .map_err(|_| plan_datafusion_err!("Invalid llm HTTP base_url"))?;
    if !matches!(base.scheme(), "http" | "https")
        || base.host_str().is_none()
        || !base.username().is_empty()
        || base.password().is_some()
        || base.fragment().is_some()
        || base.query_pairs().any(|(key, _)| sensitive_query_key(&key))
    {
        return plan_err!(
            "llm HTTP base_url must be an HTTP(S) URL without credentials or a fragment"
        );
    }
    Ok(base)
}

fn sensitive_query_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase().replace('-', "_");
    is_sensitive_key(&key)
        || key.contains("api_key")
        || key.contains("apikey")
        || key.contains("token")
        || key.contains("secret")
        || key.contains("password")
        || key.contains("signature")
        || key.contains("credential")
        || matches!(key.as_str(), "key" | "authorization" | "auth" | "sig")
}

fn bearer_header(key: &str) -> Result<HeaderValue> {
    if key.trim().is_empty() {
        return plan_err!("llm HTTP API key must be non-empty");
    }
    let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
        .map_err(|_| plan_datafusion_err!("Invalid llm HTTP API key header value"))?;
    value.set_sensitive(true);
    Ok(value)
}

fn env_bearer_header(name: &str) -> Result<HeaderValue> {
    let key = std::env::var(name).map_err(|_| {
        plan_datafusion_err!(
            "Could not read the configured llm HTTP API key environment variable"
        )
    })?;
    bearer_header(&key)
}

const MAX_ERROR_BODY_BYTES: usize = 8 * 1024;
const MAX_ERROR_DETAIL_BYTES: usize = 256;

async fn response_error(
    response: Response,
    authorization: Option<&HeaderValue>,
    path: &[&str],
) -> LlmBackendError {
    let status = response.status();
    let retry_after = response
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| retry_after(value, SystemTime::now()));
    let transient = status == StatusCode::REQUEST_TIMEOUT || status.is_server_error();
    let mut message = if status == StatusCode::TOO_MANY_REQUESTS {
        "HTTP 429".into()
    } else if transient {
        format!("{} request failed", path.join(" "))
    } else {
        format!("{} request rejected", path.join(" "))
    };

    // We can classify the status immediately, even when the body stalls.
    if let Ok(Some(detail)) = tokio::time::timeout(
        Duration::from_millis(250),
        read_error_detail(response, authorization),
    )
    .await
    {
        message.push_str(": ");
        message.push_str(&detail);
    }
    if status == StatusCode::TOO_MANY_REQUESTS {
        LlmBackendError::RateLimited {
            retry_after,
            message,
        }
    } else if transient {
        LlmBackendError::Transient {
            status: Some(status.as_u16()),
            message,
        }
    } else {
        LlmBackendError::Permanent {
            status: Some(status.as_u16()),
            message,
        }
    }
}

async fn read_error_detail(
    mut response: Response,
    authorization: Option<&HeaderValue>,
) -> Option<String> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_ERROR_BODY_BYTES as u64)
    {
        return None;
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if chunk.len() > MAX_ERROR_BODY_BYTES - body.len() {
            return None;
        }
        body.extend_from_slice(&chunk);
    }

    let body: Value = serde_json::from_slice(&body).ok()?;
    let message = body["error"]["message"]
        .as_str()
        .or_else(|| body["message"].as_str())?;
    let mut detail = sanitized_detail(message)?;
    if let Some(authorization) = authorization {
        let key = std::str::from_utf8(authorization.as_bytes())
            .ok()?
            .strip_prefix("Bearer ")?;
        let normalized_key = single_line(key);
        if normalized_key.is_empty() {
            return None;
        }
        detail = detail
            .replace(key, "[REDACTED]")
            .replace(&normalized_key, "[REDACTED]");
        if detail.contains(key) || detail.contains(&normalized_key) {
            return None;
        }
    }
    detail.truncate(detail.floor_char_boundary(MAX_ERROR_DETAIL_BYTES));
    let detail = detail.trim_end();
    (!detail.is_empty()).then(|| detail.to_owned())
}

fn retry_after(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let time = httpdate::parse_http_date(value).ok()?;
    Some(time.duration_since(now).unwrap_or_default())
}

fn transport_error(error: &reqwest::Error, path: &[&str]) -> LlmBackendError {
    let operation = path.join(" ");
    if error.is_builder() {
        return permanent(None, &format!("could not construct {operation} request"));
    }
    LlmBackendError::Transient {
        status: None,
        message: if error.is_timeout() {
            format!("{operation} request timed out")
        } else {
            format!("{operation} transport failed")
        },
    }
}

fn permanent(status: Option<u16>, message: &str) -> LlmBackendError {
    LlmBackendError::Permanent {
        status,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648_and_round_trips_all_bytes() {
        for (text, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(text.as_bytes()), expected);
        }
        let bytes = (0..=u8::MAX).collect::<Vec<_>>();
        let encoded = base64(&bytes);
        let mut decoded = Vec::new();
        let (chunks, remainder) = encoded.as_bytes().as_chunks::<4>();
        assert!(remainder.is_empty());
        for chunk in chunks {
            let mut bits = 0u32;
            let mut padding = 0;
            for &symbol in chunk {
                let value = match symbol {
                    b'A'..=b'Z' => symbol - b'A',
                    b'a'..=b'z' => symbol - b'a' + 26,
                    b'0'..=b'9' => symbol - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    b'=' => {
                        padding += 1;
                        0
                    }
                    _ => panic!("unexpected base64 symbol"),
                };
                bits = (bits << 6) | u32::from(value);
            }
            decoded.extend_from_slice(&bits.to_be_bytes()[1..4 - padding]);
        }
        assert_eq!(decoded, bytes);
    }

    #[test]
    fn parses_retry_after_seconds_and_http_dates() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_771_000_000);
        let later = httpdate::fmt_http_date(now + Duration::from_secs(120));
        assert_eq!(retry_after("120", now), Some(Duration::from_secs(120)));
        assert_eq!(retry_after(&later, now), Some(Duration::from_secs(120)));
        assert_eq!(
            retry_after(&later, now + Duration::from_secs(180)),
            Some(Duration::ZERO)
        );
        assert_eq!(retry_after("invalid", now), None);
    }
}
