// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::any::Any;
use std::sync::{Arc, LazyLock};

use async_trait::async_trait;
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::physical_planner::{
    DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::planner::ExprPlanner;
use datafusion_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_session::Session;

use super::transform::MediaTransformNode;
use super::{
    LlmNode, LlmProviderRegistry, install_analyzer_rule, marker_expr_planner, marker_udf,
    media_transform_marker_udfs, multimodal_marker_udfs, optimizer, plan_llm,
    plan_media_transform,
};
use crate::mp4_keyframe_refs_udf;

/// Adds AI functions and planning to a [`SessionStateBuilder`].
///
/// Install the standard SQL functions and formats with
/// [`SessionStateBuilder::with_default_features`] when they are needed. A bare
/// builder gains the AI functions and planners while keeping its builtins
/// opt-in. Set the [`SessionConfig`] before registering AI, since replacing the
/// config afterwards also replaces its extensions.
///
/// An existing [`QueryPlanner`] still handles queries without an AI operator.
/// For queries containing inference or media transforms, AI registration uses a
/// [`DefaultPhysicalPlanner`] with [`LlmExtensionPlanner`]. To use a custom
/// planner for those queries too, include [`LlmExtensionPlanner`] among its
/// extension planners and set the custom planner after registering AI.
///
/// ```
/// use datafusion::execution::SessionStateBuilder;
/// use datafusion_ai::{SessionStateBuilderAiExt, llm_provider_registry};
///
/// let state = SessionStateBuilder::new()
///     .with_default_features()
///     .with_ai()
///     .build();
/// assert!(llm_provider_registry(&state).is_some());
/// ```
pub trait SessionStateBuilderAiExt: Sized {
    /// Registers AI using the configured, inherited, or default provider
    /// registry, in that order.
    fn with_ai(self) -> Self;

    /// Registers AI using `registry`, overriding any configured or inherited
    /// provider registry.
    fn with_ai_registry(self, registry: LlmProviderRegistry) -> Self;
}

impl SessionStateBuilderAiExt for SessionStateBuilder {
    fn with_ai(self) -> Self {
        register(self, None)
    }

    fn with_ai_registry(self, registry: LlmProviderRegistry) -> Self {
        register(self, Some(Arc::new(registry)))
    }
}

fn register(
    mut builder: SessionStateBuilder,
    registry: Option<Arc<LlmProviderRegistry>>,
) -> SessionStateBuilder {
    let previous = builder.query_planner().take();
    let inherited = previous
        .as_deref()
        .and_then(|planner| (planner as &dyn Any).downcast_ref::<AiQueryPlanner>());
    let config = builder.config().get_or_insert_with(SessionConfig::new);
    let registry = registry
        .or_else(|| config.get_extension::<LlmProviderRegistry>())
        .or_else(|| inherited.map(|planner| Arc::clone(&planner.registry)))
        .unwrap_or_default();
    config.set_extension(Arc::clone(&registry));

    let [embed, vlm, rerank] = multimodal_marker_udfs();
    let ai_functions = [marker_udf(), embed, vlm, rerank, mp4_keyframe_refs_udf()]
        .into_iter()
        .chain(media_transform_marker_udfs())
        .collect::<Vec<_>>();
    let functions = builder.scalar_functions().get_or_insert_with(Vec::new);
    functions
        .retain(|existing| !ai_functions.iter().any(|udf| udf.name() == existing.name()));
    functions.extend(ai_functions);

    static MARKER_PLANNER: LazyLock<Arc<dyn ExprPlanner>> =
        LazyLock::new(marker_expr_planner);
    let expr_planners = builder.expr_planners().get_or_insert_with(Vec::new);
    if !expr_planners
        .iter()
        .any(|planner| Arc::ptr_eq(planner, &MARKER_PLANNER))
    {
        expr_planners.push(Arc::clone(&MARKER_PLANNER));
    }

    install_analyzer_rule(builder.analyzer().get_or_insert_with(Default::default));
    let existing_optimizer = builder.optimizer().take();
    *builder.optimizer() = Some(optimizer(existing_optimizer, &registry));

    let previous = match inherited {
        Some(planner) => planner.previous.clone(),
        None => previous,
    };
    builder.with_query_planner(Arc::new(AiQueryPlanner { previous, registry }))
}

/// Creates a session with the default configuration and AI functions.
pub fn session_context_with_ai() -> SessionContext {
    session_context_with_ai_config(SessionConfig::new())
}

/// Creates an AI-enabled session using `config` and a new runtime environment.
pub fn session_context_with_ai_config(config: SessionConfig) -> SessionContext {
    SessionContext::new_with_state(
        SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_ai()
            .build(),
    )
}

/// Creates an AI-enabled session with `registry` as its provider registry.
pub fn session_context_with_ai_registry(
    config: SessionConfig,
    registry: LlmProviderRegistry,
) -> SessionContext {
    SessionContext::new_with_state(
        SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_ai_registry(registry)
            .build(),
    )
}

/// Returns the provider registry installed in the state's [`SessionConfig`].
pub fn llm_provider_registry(state: &SessionState) -> Option<Arc<LlmProviderRegistry>> {
    state.config().get_extension()
}

/// Plans AI logical nodes for use in a [`DefaultPhysicalPlanner`].
#[derive(Debug, Default)]
pub struct LlmExtensionPlanner;

#[async_trait]
impl ExtensionPlanner for LlmExtensionPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(transform) = plan_media_transform(
            node,
            logical_inputs,
            physical_inputs,
            session,
            planning_ctx,
        )? {
            return Ok(Some(transform));
        }
        plan_llm(node, logical_inputs, physical_inputs, session, planning_ctx)
    }
}

#[derive(Debug)]
struct AiQueryPlanner {
    previous: Option<Arc<dyn QueryPlanner + Send + Sync>>,
    // Retain the inherited registry when a derived builder replaces its config.
    registry: Arc<LlmProviderRegistry>,
}

#[async_trait]
impl QueryPlanner for AiQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if let Some(previous) = &self.previous {
            let traversal = logical_plan.apply_with_subqueries(|plan| {
                if matches!(plan, LogicalPlan::Extension(extension)
                    if extension.node.as_any().is::<LlmNode>()
                        || extension.node.as_any().is::<MediaTransformNode>())
                {
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            if traversal != TreeNodeRecursion::Stop {
                return previous.create_physical_plan(logical_plan, session).await;
            }
        }

        DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(
            LlmExtensionPlanner,
        )])
        .create_physical_plan(logical_plan, session)
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_common::{assert_batches_eq, plan_err};
    use datafusion_physical_plan::{collect, displayable};

    async fn assert_ai_wiring(state: SessionState) -> Result<()> {
        for name in [
            "llm",
            "embed",
            "vlm",
            "rerank",
            "mp4_keyframe_refs",
            "image_crop",
            "image_grid",
            "image_transcode",
            "mp4_clip",
        ] {
            assert!(state.scalar_functions().contains_key(name), "{name}");
        }
        assert_eq!(
            state
                .analyzer()
                .rules
                .iter()
                .filter(|rule| rule.name() == "validate_llm_usage")
                .count(),
            1
        );
        assert_eq!(
            state
                .optimizers()
                .iter()
                .filter(|rule| rule.name() == "extract_llm_project")
                .count(),
            1
        );
        let registry = llm_provider_registry(&state).unwrap();
        let task_registry = state.task_ctx().session_config().get_extension().unwrap();
        assert!(Arc::ptr_eq(&registry, &task_registry));
        let ctx = SessionContext::new_with_state(state);
        let plan = ctx
            .sql("SELECT llm('one', 'm', '{}') AS answer")
            .await?
            .create_physical_plan()
            .await?;
        assert!(
            displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("LlmExec")
        );
        let batches = collect(plan, ctx.task_ctx()).await?;
        assert_batches_eq!(
            [
                "+--------------+",
                "| answer       |",
                "+--------------+",
                "| mock[m]: one |",
                "+--------------+"
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn bare_builder_registers_ai() -> Result<()> {
        let state = SessionStateBuilder::new().with_ai().build();
        assert!(!state.scalar_functions().contains_key("concat"));
        assert_ai_wiring(state).await
    }

    #[tokio::test]
    async fn builder_with_defaults_registers_ai() -> Result<()> {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_ai()
            .build();
        assert!(state.scalar_functions().contains_key("concat"));
        assert_ai_wiring(state).await
    }

    #[tokio::test]
    async fn existing_session_can_add_and_reapply_ai() -> Result<()> {
        let plain = SessionContext::new().state();
        assert!(llm_provider_registry(&plain).is_none());
        let state = SessionStateBuilder::new_from_existing(plain)
            .with_ai()
            .build();
        let refreshed = SessionStateBuilder::new_from_existing(state.clone())
            .with_ai()
            .build();
        assert_eq!(state.expr_planners().len(), refreshed.expr_planners().len());
        assert!(Arc::ptr_eq(
            &llm_provider_registry(&state).unwrap(),
            &llm_provider_registry(&refreshed).unwrap(),
        ));
        assert_ai_wiring(state).await?;
        assert_ai_wiring(refreshed).await
    }

    #[tokio::test]
    async fn rebuilding_an_ai_session_preserves_ai_registration() -> Result<()> {
        let original = session_context_with_ai().state();
        let rebuilt = SessionStateBuilder::new_from_existing(original.clone()).build();
        assert!(Arc::ptr_eq(
            original.query_planner(),
            rebuilt.query_planner()
        ));
        assert!(Arc::ptr_eq(
            &llm_provider_registry(&original).unwrap(),
            &llm_provider_registry(&rebuilt).unwrap(),
        ));
        assert_ai_wiring(rebuilt).await
    }

    #[tokio::test]
    async fn existing_query_planner_still_plans_queries_without_llm() -> Result<()> {
        #[derive(Debug)]
        struct CustomPlanner;

        #[async_trait]
        impl QueryPlanner for CustomPlanner {
            async fn create_physical_plan(
                &self,
                _logical_plan: &LogicalPlan,
                _session: &dyn Session,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                plan_err!("custom query planner called")
            }
        }

        let state = SessionStateBuilder::new_with_default_features()
            .with_query_planner(Arc::new(CustomPlanner))
            .with_ai()
            .build();
        let ctx = SessionContext::new_with_state(state.clone());
        let error = ctx
            .sql("SELECT 1")
            .await?
            .create_physical_plan()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("custom query planner called"));
        assert_ai_wiring(state).await
    }
}
