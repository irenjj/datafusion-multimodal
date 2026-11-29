// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! LLM query planning and asynchronous inference with pluggable providers.

mod backend;
#[cfg(feature = "http")]
mod http;
mod image;
mod image_ops;
#[cfg(unix)]
mod ipc;
mod logical;
mod options;
mod physical;
mod schema;
#[cfg(feature = "session")]
mod session;
mod stream;
pub(crate) mod transform;

pub use backend::{
    CancellationToken, LlmBackend, LlmBackendError, LlmBatchResponse, LlmEmbedInput,
    LlmEmbeddingResponse, LlmMultimodalEmbedRequest, LlmProviderRegistry, LlmRequest,
    LlmRerankDocument, LlmRerankRequest, LlmResponse, LlmUsage, MockLlmBackend,
};
#[cfg(feature = "http")]
pub use http::{OpenAiHttpBackend, OpenAiHttpConfig};
#[cfg(unix)]
pub use ipc::{ArrowIpcBackend, ArrowIpcConfig, ArrowIpcConnectionReuse};
pub use logical::LlmNode;
pub use options::{
    ImageOutputFormat, ImageResizeFallback, LlmOptions, OnError, SchemaMode,
};
pub use physical::{LlmExec, MediaPlan, plan_llm};
#[cfg(feature = "session")]
pub use session::{
    LlmExtensionPlanner, SessionStateBuilderAiExt, llm_provider_registry,
    session_context_with_ai, session_context_with_ai_config,
    session_context_with_ai_registry,
};
pub use transform::plan_media_transform;

use std::sync::Arc;

use datafusion_expr::ScalarUDF;
use datafusion_expr::planner::ExprPlanner;
use datafusion_optimizer::simplify_expressions::SimplifyExpressions;
use datafusion_optimizer::{Analyzer, AnalyzerRule, Optimizer, OptimizerRule};

/// The inference task performed by an [`LlmExec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TaskKind {
    /// Text completion.
    Chat,
    /// Text or multimodal embedding.
    Embed,
    /// Text completion with one or more ordered media items per prompt.
    Vision,
    /// Score candidate documents against one query per request.
    Rerank,
}

impl TaskKind {
    fn function(self) -> &'static str {
        match self {
            Self::Chat => "llm",
            Self::Embed => "embed",
            Self::Vision => "vlm",
            Self::Rerank => "rerank",
        }
    }
}

/// Creates the SQL marker for calls extracted into an [`LlmNode`].
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn marker_udf() -> Arc<ScalarUDF> {
    marker(TaskKind::Chat)
}

/// Creates the SQL markers for embedding, vision, and reranking.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn multimodal_marker_udfs() -> [Arc<ScalarUDF>; 3] {
    [TaskKind::Embed, TaskKind::Vision, TaskKind::Rerank].map(marker)
}

/// Creates the SQL markers for asynchronous media transforms.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn media_transform_marker_udfs() -> impl Iterator<Item = Arc<ScalarUDF>> {
    transform::marker_udfs()
}

fn marker(kind: TaskKind) -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::from(logical::LlmMarkerUdf::new(kind)))
}

/// Creates the SQL planner for marker options that determine return types.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn marker_expr_planner() -> Arc<dyn ExprPlanner> {
    Arc::new(logical::MarkerExprPlanner)
}

/// Creates the default analyzer with SQL LLM usage validation.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn analyzer() -> Analyzer {
    let mut analyzer = Analyzer::new();
    install_analyzer_rule(&mut analyzer);
    analyzer
}

fn install_analyzer_rule(analyzer: &mut Analyzer) {
    let rule = logical::ValidateLlm;
    if !analyzer
        .rules
        .iter()
        .any(|existing| existing.name() == rule.name())
    {
        analyzer.rules.push(Arc::new(rule));
    }
}

/// Installs the LLM rule in the supplied or default optimizer, bound to
/// the session's [`LlmProviderRegistry`].
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn optimizer(
    optimizer: Option<Optimizer>,
    registry: &LlmProviderRegistry,
) -> Optimizer {
    let mut optimizer = optimizer.unwrap_or_default();
    let rule = Arc::new(logical::LlmProjectRule::new(registry.clone()));
    if let Some(previous) = optimizer.rules.iter_mut().find(|r| r.name() == rule.name()) {
        // A builder derived from another session may replace the registry.
        *previous = rule;
    } else {
        let simplify = SimplifyExpressions::new();
        let insert_at = optimizer
            .rules
            .iter()
            .position(|rule| rule.name() == simplify.name())
            .map_or(0, |index| index + 1);
        optimizer.rules.insert(insert_at, rule);
    }
    optimizer
}
