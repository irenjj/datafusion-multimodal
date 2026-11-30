// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#[cfg(feature = "ai-http")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::absolute;
use std::sync::Arc;

use datafusion::common::{Result, TableReference, plan_datafusion_err, plan_err};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::context::SQLOptions;
use datafusion::execution::object_store::ObjectStoreUrl;
#[cfg(feature = "ai")]
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
#[cfg(feature = "ai")]
use datafusion_ai::llm::{LlmBackend, LlmProviderRegistry, MockLlmBackend};
#[cfg(feature = "ai-http")]
use datafusion_ai::llm::{OpenAiHttpBackend, OpenAiHttpConfig};
#[cfg(feature = "ai")]
use datafusion_ai::{ObjectStoreMediaResolver, SessionStateBuilderAiExt};
use datafusion_dist::{
    DistCodecs, InputDialect, LocalWorker, ParquetSplitSink, SinkOptions, Split,
    StageOutputReader, StagePlan, split_plan_for_distribution_with_codecs,
    sql_with_input_dialect,
};
#[cfg(feature = "ai")]
use datafusion_dist::{DistExtensionRegistry, LlmExecCodec};
#[cfg(feature = "lake")]
use datafusion_dist::{LanceBackfillJob, LanceIndexKind};
#[cfg(all(feature = "lake", feature = "ai"))]
use datafusion_lake::LakeMediaResolver;
#[cfg(all(feature = "lake", feature = "s3"))]
use datafusion_lake::paimon_storage::PaimonStorageConfig;
#[cfg(feature = "lake")]
use datafusion_lake::{
    LakeObjectStores, LakeSearchCatalog, LakeTableOptions, LanceReadOnlyTable,
    PaimonReadOnlyTable, backfill::BackfillReceipt, dist::LakeRuntimeConfig,
    hybrid_search_function, paimon_storage::PaimonStorageConfigs, vector_search_function,
};
#[cfg(feature = "lake")]
use lance::dataset::builder::DatasetBuilder;
#[cfg(feature = "s3")]
use object_store::aws::AmazonS3Builder;
use object_store::{ObjectStore, local::LocalFileSystem, path::Path as StorePath};
use serde::{Deserialize, Serialize};
use url::{ParseError, Position, Url};

const SCHEMA: &str = "df-stage-job-v1";
const PROVIDERS_ENV: &str = "DF_DIST_LLM_PROVIDERS";

type TableBinding<'a> = (&'static str, &'a str, Location, Option<u64>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlanningOptions {
    pub(super) sql: String,
    #[serde(default)]
    pub(super) input_dialect: InputDialect,
    #[serde(default)]
    pub(super) tables: Vec<String>,
    #[serde(default)]
    pub(super) stage_tables: Vec<String>,
    #[serde(default)]
    pub(super) stage_dlq_tables: Vec<String>,
    #[cfg(feature = "lake")]
    #[serde(default)]
    pub(super) lance_tables: Vec<String>,
    #[cfg(feature = "lake")]
    #[serde(default)]
    pub(super) paimon_tables: Vec<String>,
    #[serde(default)]
    pub(super) sink: SinkOptions,
    pub(super) output_root: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StageJob {
    schema: String,
    stage: StagePlan,
    input_stores: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    lake: bool,
    options: SinkOptions,
    output_root: Option<String>,
    pub(super) splits: Vec<Split>,
    pub(super) pending_splits: Vec<PendingSplit>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PendingSplit {
    pub(super) split_id: u64,
    pub(super) attempt_id: u32,
}

impl From<&Split> for PendingSplit {
    fn from(split: &Split) -> Self {
        Self {
            split_id: split.split_id,
            attempt_id: split.attempt_id,
        }
    }
}

impl StageJob {
    pub(super) async fn plan(options: PlanningOptions) -> Result<Self> {
        Self::plan_with_stores(options, BTreeSet::new(), None).await
    }

    pub(super) async fn plan_with_stores(
        options: PlanningOptions,
        mut input_stores: BTreeSet<String>,
        replay_input: Option<&Location>,
    ) -> Result<Self> {
        let output_root = options
            .output_root
            .as_deref()
            .map(Location::parse)
            .transpose()?;
        let lake = options.lake();
        let plan = options.physical_plan(&mut input_stores, None).await?;
        if let Some(input) = replay_input {
            input.validate_replay_scan(plan.as_ref())?;
        }
        options.sink.validate_plan(plan.as_ref())?;
        let (stage, mut splits) =
            split_plan_for_distribution_with_codecs(plan, 0, &codecs()?)?;
        splits.sort_unstable_by(|a, b| a.fingerprint.cmp(&b.fingerprint));
        for (id, split) in splits.iter_mut().enumerate() {
            split.split_id = id as u64;
        }
        let pending_splits = if let Some(root) = &output_root {
            root.sink(&stage, &options.sink)?
                .resume_filter(&splits)
                .await?
                .iter()
                .map(PendingSplit::from)
                .collect()
        } else {
            splits.iter().map(PendingSplit::from).collect()
        };
        Ok(Self {
            schema: SCHEMA.into(),
            stage,
            input_stores,
            lake,
            options: options.sink,
            output_root: output_root.map(|root| root.0.into()),
            splits,
            pending_splits,
        })
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA {
            return plan_err!("Unsupported stage job schema");
        }
        #[cfg(not(feature = "lake"))]
        if self.lake {
            return plan_err!("This stage job requires the lake feature");
        }
        Ok(())
    }

    pub(super) fn stage(&self) -> &StagePlan {
        &self.stage
    }

    pub(super) fn split(&self, split_id: u64, attempt_id: u32) -> Result<Split> {
        let mut split = usize::try_from(split_id)
            .ok()
            .and_then(|index| self.splits.get(index))
            .filter(|split| split.split_id == split_id)
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Unknown split ID {split_id}"))?;
        split.attempt_id = attempt_id;
        Ok(split)
    }

    pub(super) fn worker(&self) -> Result<LocalWorker> {
        self.worker_with_stores(Location::store)
    }

    fn worker_with_stores(
        &self,
        open_store: impl Fn(&Location) -> Result<Arc<dyn ObjectStore>>,
    ) -> Result<LocalWorker> {
        let ctx = worker_context(self.lake, &self.input_stores, None, open_store)?;
        Ok(LocalWorker::with_context(ctx).with_codecs(codecs()?))
    }

    pub(super) fn sink(&self, output_root: Option<&str>) -> Result<ParquetSplitSink> {
        self.sink_with_context(output_root, None)
    }

    pub(super) fn sink_with_context(
        &self,
        output_root: Option<&str>,
        ctx: Option<&SessionContext>,
    ) -> Result<ParquetSplitSink> {
        let job_root = self
            .output_root
            .as_deref()
            .map(Location::parse)
            .transpose()?;
        let argument = output_root.map(Location::parse).transpose()?;
        if let (Some(planned), Some(requested)) = (&job_root, &argument)
            && (planned.origin() != requested.origin()
                || planned.store_path()? != requested.store_path()?)
        {
            return plan_err!(
                "--output-root differs from the stage job's checkpoint root"
            );
        }
        let location = argument
            .or(job_root)
            .ok_or_else(|| plan_datafusion_err!("--output-root is required"))?;
        let Some(ctx) = ctx else {
            return location.sink(&self.stage, &self.options);
        };
        if location.0.scheme() == "s3" && !self.input_stores.contains(location.origin()) {
            location.register(ctx)?;
        }
        ParquetSplitSink::try_new(
            ctx.runtime_env()
                .object_store_registry
                .get_store(&location.0)?,
            &location.store_path()?,
            &self.stage,
            &self.options,
        )
    }
}

impl PlanningOptions {
    pub(super) fn lake(&self) -> bool {
        #[cfg(feature = "lake")]
        return !self.lance_tables.is_empty() || !self.paimon_tables.is_empty();
        #[cfg(not(feature = "lake"))]
        false
    }

    pub(super) async fn physical_plan(
        &self,
        input_stores: &mut BTreeSet<String>,
        dag_workers: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let lake = self.lake();
        let ctx = session(lake, dag_workers)?;
        let bindings = self.bindings(&ctx)?;
        #[cfg(feature = "lake")]
        let paimon_storage =
            paimon_storage(bindings.iter().any(|(flag, _, source, _)| {
                *flag == "--paimon-table" && source.0.scheme() == "s3"
            }))?;
        for origin in &*input_stores {
            Location::parse(origin)?.register(&ctx)?;
        }
        #[cfg(feature = "lake")]
        let mut lance_bindings = Vec::new();
        for (flag, name, source, version) in bindings {
            #[cfg(not(feature = "lake"))]
            let _ = version;
            source.register_input(&ctx, input_stores)?;
            match flag {
                "--table" => {
                    ctx.register_parquet(
                        name,
                        source.input_path()?,
                        ParquetReadOptions::default(),
                    )
                    .await?;
                }
                #[cfg(feature = "lake")]
                "--lance-table" => lance_bindings.push((name, source, version)),
                #[cfg(feature = "lake")]
                "--paimon-table" => {
                    let table = PaimonReadOnlyTable::open_path_with_storage(
                        source.0.as_str(),
                        None,
                        &LakeTableOptions::default(),
                        &paimon_storage,
                    )
                    .await?;
                    ctx.register_table(name, Arc::new(table))?;
                }
                _ => {
                    let stage = source.open_stage(&ctx).await?;
                    let provider = if flag == "--stage-dlq-table" {
                        stage.dlq_table()
                    } else {
                        stage.data_table()
                    };
                    ctx.register_table(name, provider)?;
                }
            }
        }
        #[cfg(feature = "lake")]
        if lake {
            let stores = lake_object_stores(&ctx, input_stores)?;
            register_lake_runtime(&ctx, &stores, paimon_storage);
            let catalog = Arc::new(LakeSearchCatalog::distributed_lance());
            for (name, source, version) in lance_bindings {
                let table = Arc::new(
                    LanceReadOnlyTable::open_with_stores(
                        source.0.as_str(),
                        version,
                        &LakeTableOptions::default(),
                        &stores,
                    )
                    .await?,
                );
                catalog.register(name, Arc::clone(&table).into())?;
                ctx.register_table(name, table)?;
            }
            ctx.register_udtf(
                "vector_search",
                vector_search_function(Arc::clone(&catalog)),
            );
            ctx.register_udtf("hybrid_search", hybrid_search_function(catalog));
        }
        sql_with_input_dialect(&ctx, &self.sql, self.input_dialect, read_only_sql())
            .await?
            .create_physical_plan()
            .await
    }

    fn bindings(&self, ctx: &SessionContext) -> Result<Vec<TableBinding<'_>>> {
        let config = ctx.state();
        let catalog = &config.config_options().catalog;
        let groups = [
            ("--table", &self.tables),
            ("--stage-table", &self.stage_tables),
            ("--stage-dlq-table", &self.stage_dlq_tables),
            #[cfg(feature = "lake")]
            ("--lance-table", &self.lance_tables),
            #[cfg(feature = "lake")]
            ("--paimon-table", &self.paimon_tables),
        ];
        let mut names = BTreeSet::new();
        let mut bindings = Vec::new();
        for (flag, tables) in groups {
            for table in tables {
                let (name, path) = table_binding(table, flag)?;
                let reference = TableReference::from(name)
                    .resolve(&catalog.default_catalog, &catalog.default_schema);
                if !names.insert(reference) {
                    return plan_err!("Duplicate table name in {flag}");
                }
                let (path, version) = if flag == "--lance-table" {
                    lance_snapshot(path)?
                } else {
                    (path, None)
                };
                bindings.push((flag, name, Location::parse(path)?, version));
            }
        }
        if bindings.is_empty() {
            return plan_err!(
                "--table is required (or use --stage-table, --stage-dlq-table, --lance-table, or --paimon-table)"
            );
        }
        Ok(bindings)
    }
}

fn lance_snapshot(path: &str) -> Result<(&str, Option<u64>)> {
    let Some((path, value)) = path.rsplit_once("#version=") else {
        return Ok((path, None));
    };
    let version = value.parse::<u64>().ok().filter(|&version| version > 0);
    match version {
        Some(version) => Ok((path, Some(version))),
        None => plan_err!("Lance table #version requires a positive dataset version"),
    }
}

pub(super) fn table_binding<'a>(
    table: &'a str,
    flag: &str,
) -> Result<(&'a str, &'a str)> {
    table
        .split_once('=')
        .filter(|(name, path)| !name.trim().is_empty() && !path.trim().is_empty())
        .ok_or_else(|| plan_datafusion_err!("{flag} expects name=path"))
}

pub(super) async fn query_stage(
    root: &str,
    sql: &str,
    input_dialect: InputDialect,
) -> Result<datafusion::dataframe::DataFrame> {
    #[cfg(feature = "ai")]
    let ctx = datafusion_ai::session_context_with_ai();
    #[cfg(not(feature = "ai"))]
    let ctx = SessionContext::new();
    let location = Location::parse(root)?;
    location.register_input(&ctx, &mut BTreeSet::new())?;
    let stage = location.open_stage(&ctx).await?;
    ctx.register_table("data", stage.data_table())?;
    ctx.register_table("dlq", stage.dlq_table())?;
    sql_with_input_dialect(&ctx, sql, input_dialect, read_only_sql()).await
}

#[cfg(feature = "lake")]
pub(super) async fn backfill_lance(dataset: &str, root: &str) -> Result<u64> {
    let dataset = Location::parse(dataset)?;
    let root = Location::parse(root)?;
    let (ctx, stores) = connect_lake(&[&root, &dataset])?;
    datafusion_dist::backfill_lance(
        &ctx,
        root.store_url()?,
        &root.store_path()?,
        dataset.0.as_str(),
        &stores,
    )
    .await
}

#[cfg(feature = "lake")]
pub(super) async fn prepare_lance_backfill(
    dataset: &str,
    root: &str,
) -> Result<LanceBackfillJob> {
    let dataset = Location::parse(dataset)?;
    let root = Location::parse(root)?;
    let (ctx, stores) = connect_lake(&[&root, &dataset])?;
    datafusion_dist::prepare_lance_backfill(
        &ctx,
        root.store_url()?,
        &root.store_path()?,
        dataset.0.as_str(),
        &stores,
    )
    .await
}

#[cfg(feature = "lake")]
pub(super) async fn write_lance_backfill_unit(
    job: &LanceBackfillJob,
    fragment: u32,
    attempt: u32,
) -> Result<BackfillReceipt> {
    let dataset = Location::parse(job.dataset_uri())?;
    let stage = Location::parse(job.stage_store())?;
    let (ctx, stores) = connect_lake(&[&stage, &dataset])?;
    datafusion_dist::write_lance_backfill_unit(&ctx, job, fragment, attempt, &stores)
        .await
}

#[cfg(feature = "lake")]
pub(super) async fn finalize_lance_backfill(
    job: &LanceBackfillJob,
    receipts: &[BackfillReceipt],
) -> Result<u64> {
    let dataset = Location::parse(job.dataset_uri())?;
    let (_, stores) = connect_lake(&[&dataset])?;
    datafusion_dist::finalize_lance_backfill(job, receipts, &stores).await
}

#[cfg(feature = "lake")]
pub(super) async fn build_lance_index(
    dataset: &str,
    column: &str,
    kind: LanceIndexKind<'_>,
    name: Option<&str>,
) -> Result<(u64, String)> {
    let dataset = Location::parse(dataset)?;
    let (_, stores) = connect_lake(&[&dataset])?;
    datafusion_dist::build_lance_index(dataset.0.as_str(), column, kind, name, &stores)
        .await
}

#[cfg(feature = "lake")]
pub(super) fn connect_lake(
    locations: &[&Location],
) -> Result<(SessionContext, LakeObjectStores)> {
    let ctx = SessionContext::new();
    let mut origins = BTreeSet::new();
    for location in locations {
        location.register_input(&ctx, &mut origins)?;
    }
    let stores = lake_object_stores(&ctx, &origins)?;
    Ok((ctx, stores))
}

#[cfg(feature = "lake")]
fn lake_object_stores(
    ctx: &SessionContext,
    origins: &BTreeSet<String>,
) -> Result<LakeObjectStores> {
    let mut stores = LakeObjectStores::default();
    let runtime = ctx.runtime_env();
    for origin in origins {
        stores.register(
            origin,
            runtime.object_store(ObjectStoreUrl::parse(origin)?)?,
        )?;
    }
    Ok(stores)
}

#[cfg(feature = "lake")]
fn register_lake_runtime(
    ctx: &SessionContext,
    stores: &LakeObjectStores,
    paimon_storage: PaimonStorageConfigs,
) {
    LakeRuntimeConfig::default()
        .with_object_stores(stores.clone())
        .with_paimon_storage(paimon_storage)
        .with_lance_builder(|uri| {
            let source = Location::parse(uri)?;
            if source.0.scheme() != "file" {
                return plan_err!(
                    "Missing Lake object store binding for {}",
                    source.origin()
                );
            }
            Ok(DatasetBuilder::from_uri(source.0.as_str()))
        })
        .register(ctx.state_ref().write().config_mut());
}

#[cfg(feature = "lake")]
fn paimon_storage(has_s3_inputs: bool) -> Result<PaimonStorageConfigs> {
    let mut storage = PaimonStorageConfigs::default();
    if has_s3_inputs {
        bind_paimon_s3(&mut storage)?;
    }
    Ok(storage)
}

#[cfg(all(feature = "lake", feature = "s3"))]
fn bind_paimon_s3(storage: &mut PaimonStorageConfigs) -> Result<()> {
    let first_set = |names: &[&str]| {
        names
            .iter()
            .find_map(|name| env(name).transpose())
            .transpose()
    };
    // Only the table URI and snapshot are portable. FileIO is assembled from
    // the local process environment on the planner and on every worker.
    storage.register(
        "s3",
        PaimonStorageConfig {
            endpoint: first_set(&[
                "AWS_ENDPOINT_URL_S3",
                "AWS_ENDPOINT_URL",
                "AWS_ENDPOINT",
            ])?,
            region: first_set(&["AWS_REGION", "AWS_DEFAULT_REGION"])?,
            // Missing credentials are an error when opening a Paimon table.
            // Other S3 inputs may use object_store's own provider chain.
            access_key_id: env("AWS_ACCESS_KEY_ID")?.unwrap_or_default(),
            secret_access_key: env("AWS_SECRET_ACCESS_KEY")?.unwrap_or_default(),
            session_token: first_set(&[
                "AWS_SESSION_TOKEN",
                "AWS_TOKEN",
                "AWS_SECURITY_TOKEN",
            ])?,
            path_style: !s3_bool("AWS_VIRTUAL_HOSTED_STYLE_REQUEST")?,
            allow_http: s3_bool("AWS_ALLOW_HTTP")?,
        },
    )
}

#[cfg(all(feature = "lake", not(feature = "s3")))]
fn bind_paimon_s3(_storage: &mut PaimonStorageConfigs) -> Result<()> {
    plan_err!("S3 Paimon table bindings require the s3 feature")
}

#[cfg(all(feature = "lake", feature = "s3"))]
fn s3_bool(name: &str) -> Result<bool> {
    match env(name)?
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("1" | "true" | "on" | "yes" | "y") => Ok(true),
        None | Some("0" | "false" | "off" | "no" | "n") => Ok(false),
        Some(_) => plan_err!("{name} must be a boolean"),
    }
}

fn read_only_sql() -> SQLOptions {
    SQLOptions::new()
        .with_allow_ddl(false)
        .with_allow_dml(false)
        .with_allow_statements(false)
}

#[derive(Clone)]
pub(super) struct Location(Url);

impl Location {
    pub(super) fn parse(value: &str) -> Result<Self> {
        if value.is_empty() {
            return plan_err!("An object store path cannot be empty");
        }
        let url = match Url::parse(value) {
            Ok(url) => url,
            Err(ParseError::RelativeUrlWithoutBase) => {
                Url::from_file_path(absolute(value)?)
                    .map_err(|()| plan_datafusion_err!("Invalid local file path"))?
            }
            Err(error) => return plan_err!("Invalid object store URL: {error}"),
        };
        if !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return plan_err!(
                "Object store URLs cannot contain embedded credentials, queries, or fragments"
            );
        }
        match url.scheme() {
            "file" if url.host_str().is_none() && url.to_file_path().is_ok() => {
                Ok(Self(url))
            }
            #[cfg(feature = "s3")]
            "s3" if url.host_str().is_some() && url.port().is_none() => Ok(Self(url)),
            #[cfg(not(feature = "s3"))]
            "s3" if url.host_str().is_some() && url.port().is_none() => {
                plan_err!("S3 object store URLs require the s3 feature")
            }
            scheme => {
                plan_err!("Unsupported object store URL scheme or authority: {scheme}")
            }
        }
    }

    fn origin(&self) -> &str {
        &self.0[..Position::BeforePath]
    }

    pub(super) fn as_str(&self) -> &str {
        self.0.as_str()
    }

    pub(super) fn input_path(&self) -> Result<String> {
        if self.0.scheme() == "file" {
            let path = self
                .0
                .to_file_path()
                .map_err(|()| plan_datafusion_err!("Invalid local file URL"))?;
            path.into_os_string()
                .into_string()
                .map_err(|_| plan_datafusion_err!("Non-UTF-8 local path"))
        } else {
            Ok(self.0.to_string())
        }
    }

    pub(super) fn store_path(&self) -> Result<StorePath> {
        Ok(StorePath::from_url_path(self.0.path())?)
    }

    fn register(&self, ctx: &SessionContext) -> Result<()> {
        ctx.register_object_store(&self.0, self.store()?);
        Ok(())
    }

    pub(super) fn register_input(
        &self,
        ctx: &SessionContext,
        input_stores: &mut BTreeSet<String>,
    ) -> Result<()> {
        if self.0.scheme() == "s3" && input_stores.insert(self.origin().to_owned()) {
            self.register(ctx)?;
        }
        Ok(())
    }

    pub(super) fn store_url(&self) -> Result<ObjectStoreUrl> {
        ObjectStoreUrl::parse(self.origin())
    }

    pub(super) async fn open_stage(
        &self,
        ctx: &SessionContext,
    ) -> Result<StageOutputReader> {
        StageOutputReader::open(ctx, self.store_url()?, &self.store_path()?).await
    }

    pub(super) fn resolve_local(self) -> Result<Self> {
        if self.0.scheme() != "file" {
            return Ok(self);
        }
        let path = self.0.to_file_path().expect("validated file URL");
        for parent in path.ancestors() {
            match std::fs::symlink_metadata(parent) {
                Ok(_) => {
                    let resolved = parent
                        .canonicalize()?
                        .join(path.strip_prefix(parent).unwrap());
                    let url = Url::from_file_path(resolved)
                        .map_err(|()| plan_datafusion_err!("Invalid local file path"))?;
                    return Ok(Self(url));
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
        }
        plan_err!("Cannot resolve local file path")
    }

    pub(super) fn overlaps(&self, other: &Self) -> Result<bool> {
        let lhs = self.store_path()?;
        let rhs = other.store_path()?;
        Ok(self.origin() == other.origin()
            && (lhs.prefix_matches(&rhs) || rhs.prefix_matches(&lhs)))
    }

    pub(super) fn child_directory(&self, path: &StorePath) -> Result<Self> {
        let mut child = self.child(path)?;
        child
            .0
            .path_segments_mut()
            .expect("validated hierarchical URL")
            .push("");
        Ok(child)
    }

    pub(super) fn child(&self, path: &StorePath) -> Result<Self> {
        let root = self.store_path()?;
        let parts = path.prefix_match(&root).ok_or_else(|| {
            plan_datafusion_err!("Child path is outside its output root")
        })?;
        let mut url = self.0.clone();
        url.path_segments_mut()
            .expect("validated hierarchical URL")
            .pop_if_empty()
            .extend(parts.map(|part| part.as_ref().to_owned()));
        Ok(Self(url))
    }

    fn validate_replay_scan(&self, mut plan: &dyn ExecutionPlan) -> Result<()> {
        while let &[child] = plan.children().as_slice() {
            plan = child.as_ref();
        }
        let Some((scan, _)) = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(DataSourceExec::downcast_to_file_source::<ParquetSource>)
        else {
            return plan_err!("Replay SQL must scan the filtered source table");
        };
        let prefix = self.store_path()?;
        if scan.object_store_url != self.store_url()?
            || scan
                .file_groups
                .iter()
                .flat_map(|group| group.files())
                .any(|file| !file.object_meta.location.prefix_matches(&prefix))
        {
            return plan_err!("Replay SQL must scan only the filtered source table");
        }
        Ok(())
    }

    #[cfg(feature = "s3")]
    fn s3_builder(&self) -> Result<AmazonS3Builder> {
        // The URI supplies the bucket. Connection settings come from the environment.
        if std::env::var_os("AWS_COPY_IF_NOT_EXISTS")
            .is_some_and(|mode| mode.to_str().is_none())
        {
            return plan_err!(
                "AWS_COPY_IF_NOT_EXISTS must be UTF-8 for {}",
                self.origin()
            );
        }
        Ok(AmazonS3Builder::from_env()
            .with_bucket_name(self.0.host_str().expect("S3 locations have a bucket")))
    }

    pub(super) fn store(&self) -> Result<Arc<dyn ObjectStore>> {
        Ok(match self.0.scheme() {
            "file" => Arc::new(LocalFileSystem::new()),
            #[cfg(feature = "s3")]
            "s3" => datafusion_dist::build_dist_s3_store(self.s3_builder()?)?,
            scheme => return plan_err!("Unsupported object store binding: {scheme}"),
        })
    }

    pub(super) fn dag_store(&self, ctx: &SessionContext) -> Result<Arc<dyn ObjectStore>> {
        if self.0.scheme() == "file" {
            return Ok(Arc::new(
                LocalFileSystem::new().with_automatic_cleanup(true),
            ));
        }
        ctx.runtime_env().object_store(&self.store_url()?)
    }

    fn sink(&self, stage: &StagePlan, options: &SinkOptions) -> Result<ParquetSplitSink> {
        ParquetSplitSink::try_new(self.store()?, &self.store_path()?, stage, options)
    }
}

pub(super) fn worker_context(
    lake: bool,
    input_stores: &BTreeSet<String>,
    dag_workers: Option<usize>,
    open_store: impl Fn(&Location) -> Result<Arc<dyn ObjectStore>>,
) -> Result<SessionContext> {
    let ctx = session(lake, dag_workers)?;
    for origin in input_stores {
        let location = Location::parse(origin)?;
        if location.origin() != origin
            || location.0.scheme() != "s3"
            || !matches!(location.0.path(), "" | "/")
        {
            return plan_err!("Unsupported object store binding in stage job");
        }
        ctx.register_object_store(&location.0, open_store(&location)?);
    }
    #[cfg(feature = "lake")]
    if lake {
        register_lake_runtime(
            &ctx,
            &lake_object_stores(&ctx, input_stores)?,
            paimon_storage(!input_stores.is_empty())?,
        );
    }
    Ok(ctx)
}

fn session(lake: bool, dag_workers: Option<usize>) -> Result<SessionContext> {
    #[cfg(not(feature = "ai-http"))]
    if std::env::var_os(PROVIDERS_ENV).is_some() {
        return plan_err!("{PROVIDERS_ENV} requires the ai-http feature");
    }
    let mut config =
        SessionConfig::new().with_target_partitions(dag_workers.unwrap_or(1));
    config.options_mut().optimizer.repartition_file_scans = false;
    if dag_workers.is_some() {
        // Detached partitions cannot share dynamic filter producers.
        config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = false;
        // Planning serially keeps scan-limit file discovery stable for a listing.
        config = config.set_usize("datafusion.execution.meta_fetch_concurrency", 1);
    }
    #[cfg(feature = "ai")]
    {
        let runtime = Arc::new(RuntimeEnv::default());
        #[cfg(feature = "lake")]
        if lake {
            let resolver: Arc<dyn datafusion_ai::MediaResolver> = Arc::new(
                LakeMediaResolver::new(Arc::clone(&runtime.object_store_registry)),
            );
            config = config.with_extension(Arc::new(resolver));
        }
        if !lake {
            config = config.with_extension(Arc::new(ObjectStoreMediaResolver::new(
                Arc::clone(&runtime.object_store_registry),
            )));
        }
        let builder = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_ai_registry(llm_registry()?);
        super::business_udf::build_session(builder)
    }
    #[cfg(not(feature = "ai"))]
    {
        let _ = lake;
        super::business_udf::build_session(
            SessionStateBuilder::new_with_default_features().with_config(config),
        )
    }
}

pub(super) fn codecs() -> Result<DistCodecs> {
    let codecs = DistCodecs::default();
    #[cfg(feature = "ai")]
    let codecs = {
        let mut registry = DistExtensionRegistry::default();
        registry.register(Arc::new(LlmExecCodec::new()))?;
        codecs.with_physical_codecs(registry)
    };
    #[cfg(feature = "lake")]
    let codecs = codecs.with_lake()?;
    #[cfg(feature = "business-udf")]
    let codecs = codecs.with_business_udfs()?;
    Ok(codecs)
}

#[cfg(any(feature = "ai", all(feature = "lake", feature = "s3")))]
fn env(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => plan_err!("{name} must be UTF-8"),
    }
}

#[cfg(feature = "ai")]
fn llm_registry() -> Result<LlmProviderRegistry> {
    #[cfg(feature = "ai-http")]
    if let Some(providers) = env(PROVIDERS_ENV)? {
        return named_providers(&providers, env("DF_DIST_LLM_PROVIDER")?);
    }
    let registry = LlmProviderRegistry::default();
    let provider = env("DF_DIST_LLM_PROVIDER")?.unwrap_or_else(|| "default".into());
    let backend: Arc<dyn LlmBackend> = match env("DF_DIST_LLM_BACKEND")?.as_deref() {
        None | Some("mock") => Arc::new(MockLlmBackend),
        #[cfg(feature = "ai-http")]
        Some("openai") => Arc::new(OpenAiHttpBackend::try_new(OpenAiHttpConfig {
            base_url: env("OPENAI_BASE_URL")?
                .unwrap_or_else(|| "https://api.openai.com/v1".into()),
            api_key: env("OPENAI_API_KEY")?,
            api_key_env: None,
            ca_cert_pem: match env("OPENAI_CA_CERT_PEM")? {
                Some(pem) => Some(pem.into_bytes()),
                None => std::env::var_os("OPENAI_CA_CERT_FILE")
                    .map(std::fs::read)
                    .transpose()?,
            },
        })?),
        #[cfg(not(feature = "ai-http"))]
        Some("openai") => {
            return plan_err!("DF_DIST_LLM_BACKEND=openai requires the ai-http feature");
        }
        Some(_) => return plan_err!("DF_DIST_LLM_BACKEND must be mock or openai"),
    };
    registry.register(provider, backend)?;
    Ok(registry)
}

#[cfg(feature = "ai-http")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedProvider {
    base_url: String,
    api_key_env: String,
    ca_cert_env: Option<String>,
}

#[cfg(feature = "ai-http")]
fn named_providers(
    json: &str,
    default_name: Option<String>,
) -> Result<LlmProviderRegistry> {
    let providers: BTreeMap<String, NamedProvider> =
        serde_json::from_str(json).map_err(|_| {
            plan_datafusion_err!("Invalid {PROVIDERS_ENV} JSON configuration")
        })?;
    if providers.is_empty() || providers.keys().any(|name| name.trim().is_empty()) {
        return plan_err!(
            "{PROVIDERS_ENV} requires at least one non-empty provider name"
        );
    }
    if let Some(name) = &default_name
        && !providers.contains_key(name)
    {
        return plan_err!("DF_DIST_LLM_PROVIDER must name a provider in {PROVIDERS_ENV}");
    }
    let registry = LlmProviderRegistry::empty_with_default(
        default_name.unwrap_or_else(|| "default".into()),
    );
    for (name, config) in providers {
        validate_env_name(&config.api_key_env, "api_key_env")?;
        if env(&config.api_key_env)?.is_none_or(|key| key.trim().is_empty()) {
            return plan_err!(
                "Missing or empty API key environment variable {}",
                config.api_key_env
            );
        }
        let ca_cert_pem = config
            .ca_cert_env
            .as_deref()
            .map(|variable| {
                validate_env_name(variable, "ca_cert_env")?;
                let read_error =
                    || plan_datafusion_err!("Could not read CA from {variable}");
                let value = std::env::var_os(variable).ok_or_else(read_error)?;
                if value
                    .as_encoded_bytes()
                    .starts_with(b"-----BEGIN CERTIFICATE-----")
                {
                    Ok(value.into_encoded_bytes())
                } else {
                    std::fs::read(value).map_err(|_| read_error())
                }
            })
            .transpose()?;
        let backend = OpenAiHttpBackend::try_new(OpenAiHttpConfig {
            base_url: config.base_url,
            api_key: None,
            api_key_env: Some(config.api_key_env),
            ca_cert_pem,
        })
        .map_err(|error| {
            plan_datafusion_err!("Invalid {PROVIDERS_ENV} configuration: {error}")
        })?;
        registry.register(name, Arc::new(backend))?;
    }
    Ok(registry)
}

#[cfg(feature = "ai-http")]
fn validate_env_name(name: &str, field: &str) -> Result<()> {
    let mut bytes = name.bytes();
    if !bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return plan_err!("{PROVIDERS_ENV} {field} must be an environment variable name");
    }
    Ok(())
}

#[cfg(all(test, feature = "s3"))]
mod s3_tests {
    use std::process::Command;

    use object_store::{ClientConfigKey, aws::AmazonS3ConfigKey};

    use super::*;

    #[cfg(feature = "lake")]
    mod loopback;
    #[cfg(feature = "lake")]
    mod stage_reads;

    #[cfg(feature = "lake")]
    #[tokio::test]
    async fn lance_reuses_registered_s3_store_for_scan_and_backfill() -> Result<()> {
        lance_s3_roundtrip(Arc::new(object_store::memory::InMemory::new()), false).await
    }

    #[cfg(feature = "lake")]
    async fn lance_s3_roundtrip(
        store: Arc<dyn ObjectStore>,
        reject_commit: bool,
    ) -> Result<()> {
        use datafusion::arrow::array::{Int32Array, RecordBatch};
        use datafusion::execution::object_store::ObjectStoreUrl;
        use lance_table_runtime::{InsertBuilder, WriteParams};
        use object_store::ObjectStoreExt;

        let ctx = session(true, None)?;
        let location = Location::parse("s3://lance-fixture/source%20data.lance")?;
        ctx.register_object_store(&location.0, store.clone());
        let input_stores = BTreeSet::from([location.origin().to_owned()]);
        let stores = lake_object_stores(&ctx, &input_stores)?;
        assert!(Arc::ptr_eq(&store, &stores.resolve(&location.0).unwrap()));
        register_lake_runtime(&ctx, &stores, PaimonStorageConfigs::default());
        let rows = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![7, 3])) as _,
        )])?;
        let fixture = tempfile::tempdir()?;
        let local = fixture.path().join("source data.lance");
        InsertBuilder::new(local.to_str().unwrap())
            .with_params(&WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![rows])
            .await
            .map_err(|error| {
                datafusion::common::DataFusionError::External(Box::new(error))
            })?;
        let mut directories = vec![local];
        while let Some(dir) = directories.pop() {
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    directories.push(path);
                } else {
                    let relative = path.strip_prefix(fixture.path()).unwrap();
                    let key = StorePath::parse(relative.to_str().unwrap())?;
                    store.put(&key, std::fs::read(&path)?.into()).await?;
                }
            }
        }
        let table = LanceReadOnlyTable::open_with_stores(
            location.0.as_str(),
            None,
            &LakeTableOptions::default(),
            &stores,
        )
        .await?;
        ctx.register_table("source", Arc::new(table))?;
        let plan = ctx
            .sql("SELECT id AS row_key, id * 2 AS score FROM source")
            .await?
            .create_physical_plan()
            .await?;
        let (stage, splits) =
            split_plan_for_distribution_with_codecs(plan, 0, &codecs()?)?;
        let root = StorePath::from("output");
        let options = SinkOptions {
            row_key: Some("row_key".into()),
        };
        let job = StageJob {
            schema: SCHEMA.into(),
            stage,
            input_stores,
            lake: true,
            options,
            output_root: Some(format!("{}/{root}", location.origin())),
            pending_splits: splits.iter().map(PendingSplit::from).collect(),
            splits,
        };
        let mut encoded = Vec::new();
        crate::write_json(&mut encoded, &job)?;
        let job: StageJob = crate::read_json(encoded.as_slice())?;
        job.validate()?;
        let worker = job.worker_with_stores(|binding| {
            assert_eq!(binding.origin(), location.origin());
            Ok(store.clone())
        })?;
        let sink =
            ParquetSplitSink::try_new(store.clone(), &root, job.stage(), &job.options)?;
        for split in &job.splits {
            let output = worker.execute_split(job.stage(), split).await?;
            let attempt = sink.write_attempt(split, &output.batches).await?;
            sink.commit_split(split, attempt).await?;
        }
        assert_eq!(sink.finalize_stage(&job.splits).await?.output_rows, 2);
        let backfill = datafusion_dist::prepare_lance_backfill(
            &ctx,
            ObjectStoreUrl::parse(location.origin())?,
            &root,
            location.0.as_str(),
            &stores,
        )
        .await?;
        let readback = Arc::new(stage_reads::StageReads::new(store));
        let worker = SessionContext::new();
        worker.register_object_store(&location.0, readback.clone());
        let mut wire = Vec::new();
        crate::write_json(&mut wire, &backfill)?;
        let backfill: LanceBackfillJob = crate::read_json(wire.as_slice())?;
        let document: serde_json::Value = crate::read_json(wire.as_slice())?;
        let mut receipts = Vec::new();
        assert_eq!(backfill.units().len(), 2);
        for unit in backfill.units() {
            let receipt = datafusion_dist::write_lance_backfill_unit(
                &worker,
                &backfill,
                unit.fragment_id,
                0,
                &stores,
            )
            .await?;
            let winner = document["winners"]
                .as_array()
                .unwrap()
                .iter()
                .find(|winner| winner["fragment_id"] == unit.fragment_id)
                .unwrap();
            let expected = StorePath::parse(format!(
                "{}/{}",
                document["stage_root"].as_str().unwrap(),
                winner["data_rel_path"].as_str().unwrap(),
            ))?;
            assert_eq!(readback.take_gets(), [(expected, 1)].into());
            let mut wire = Vec::new();
            crate::write_json(&mut wire, &receipt)?;
            receipts.push(crate::read_json(wire.as_slice())?);
        }
        let published =
            datafusion_dist::finalize_lance_backfill(&backfill, &receipts, &stores).await;
        if reject_commit {
            let message = published.unwrap_err().to_string();
            assert!(message.contains("atomic PutMode::Create"), "{message}");
            assert!(
                message.contains("CommitConflict")
                    || message.contains("Precondition")
                    || message.contains("AlreadyExists"),
                "{message}"
            );
            assert!(!message.contains("127.0.0.1"), "{message}");
            let current = LanceReadOnlyTable::open_with_stores(
                location.0.as_str(),
                None,
                &LakeTableOptions::default(),
                &stores,
            )
            .await?;
            assert_eq!(current.dataset_version(), 1);
            return Ok(());
        }
        let version = published?;
        assert_eq!(version, 2);
        let stale =
            datafusion_dist::finalize_lance_backfill(&backfill, &receipts, &stores)
                .await
                .unwrap_err()
                .to_string();
        assert!(stale.contains("baseline is stale"), "{stale}");
        let table = LanceReadOnlyTable::open_with_stores(
            location.0.as_str(),
            None,
            &LakeTableOptions::default(),
            &stores,
        )
        .await?;
        assert_eq!(table.dataset_version(), version);
        ctx.register_table("updated", Arc::new(table))?;
        let batches = ctx
            .sql("SELECT id, score FROM updated ORDER BY id")
            .await?
            .collect()
            .await?;
        datafusion::common::assert_batches_eq!(
            &[
                "+----+-------+",
                "| id | score |",
                "+----+-------+",
                "| 3  | 6     |",
                "| 7  | 14    |",
                "+----+-------+"
            ],
            &batches
        );
        Ok(())
    }

    #[test]
    fn s3_builder_preserves_environment() -> Result<()> {
        let Ok(expected_copy) = std::env::var("DF_DIST_TEST_S3_CONFIG") else {
            const TEST: &str = "job::s3_tests::s3_builder_preserves_environment";
            let custom = "header: cf-copy-destination-if-none-match: *";
            for configured in [Some(custom), None] {
                let mut command = Command::new(std::env::current_exe()?);
                command
                    .args(["--exact", TEST, "--nocapture"])
                    .env_clear()
                    .envs([
                        ("DF_DIST_TEST_S3_CONFIG", configured.unwrap_or_default()),
                        ("AWS_BUCKET", "environment-bucket"),
                        ("AWS_ENDPOINT", "http://host:80"),
                        ("AWS_ALLOW_HTTP", "true"),
                        ("AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "false"),
                        ("AWS_REGION", "us-west-2"),
                        ("AWS_ACCESS_KEY_ID", "test-key"),
                        ("AWS_SECRET_ACCESS_KEY", "test-secret"),
                    ]);
                if let Some(mode) = configured {
                    command.env("AWS_COPY_IF_NOT_EXISTS", mode);
                }
                let result = command.output()?;
                let stdout = String::from_utf8_lossy(&result.stdout);
                assert!(
                    result.status.success() && stdout.contains("1 passed"),
                    "{stdout}\n{}",
                    String::from_utf8_lossy(&result.stderr)
                );
            }
            return Ok(());
        };

        use AmazonS3ConfigKey::*;
        let location = Location::parse("s3://stage-bucket/path/file.parquet")?;
        let builder = location.s3_builder()?;
        assert_eq!(
            builder.get_config_value(&CopyIfNotExists).as_deref(),
            (!expected_copy.is_empty()).then_some(expected_copy.as_str())
        );
        for (key, value) in [
            (Bucket, "stage-bucket"),
            (Endpoint, "http://host:80"),
            (Client(ClientConfigKey::AllowHttp), "true"),
            (VirtualHostedStyleRequest, "false"),
            (Region, "us-west-2"),
            (AccessKeyId, "test-key"),
            (SecretAccessKey, "test-secret"),
        ] {
            assert_eq!(builder.get_config_value(&key).as_deref(), Some(value));
        }
        location.store()?;
        Ok(())
    }
}

#[cfg(all(test, feature = "ai"))]
mod tests {
    use datafusion_ai::{MediaRef, MediaResolver};
    use object_store::{ObjectStoreExt, memory::InMemory};

    use super::*;

    #[tokio::test]
    async fn media_resolver_sees_stores_registered_after_session_creation() -> Result<()>
    {
        let ctx = session(false, None)?;
        let resolver = ctx
            .state()
            .config()
            .get_extension::<ObjectStoreMediaResolver>()
            .unwrap();
        for uri in ["file:///asset", "s3://late-media/asset"] {
            let store = Arc::new(InMemory::new());
            store
                .put(&StorePath::from("asset"), "abcdef".into())
                .await?;
            ctx.register_object_store(&Url::parse(uri).unwrap(), store);
            let media = MediaRef {
                uri: uri.into(),
                byte_offset: Some(2),
                byte_len: Some(3),
                etag: None,
                mime: None,
            };
            assert_eq!(resolver.resolve(&media, Some(3)).await?.bytes, "cde");
        }
        Ok(())
    }
}
