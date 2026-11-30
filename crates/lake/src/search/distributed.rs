// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashMap;
use std::fmt::{self, Formatter};
use std::sync::{Arc, LazyLock};

use arrow::array::{Float32Array, RecordBatch, UInt8Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_catalog::TableProvider;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{
    Result, exec_err, internal_datafusion_err, internal_err, plan_datafusion_err,
    plan_err,
};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion_physical_plan::coop::make_cooperative;
use datafusion_physical_plan::empty::EmptyExec;
use datafusion_physical_plan::execution_plan::{
    Boundedness, EmissionType, SchedulingType,
};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    execute_stream,
};
use futures::{TryStreamExt, stream};
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use serde::{Deserialize, Serialize};

use crate::{LanceReadOnlyTable, filter};

use super::lance::{Candidate, column, compare, search_shard};
use super::snapshot::SearchSnapshot;
use super::udtf::materialize;
use super::{DISTANCE, Engine, RankedRow, SCORE, SearchRequest, rrf_fuse, validate};

/// Named physical extension for the two distributed Lance search operators.
pub const SEARCH_PROTOCOL_NAME: &str = "df.lake.search";
/// Version of the search extension payload.
pub const SEARCH_PROTOCOL_VERSION: u32 = 1;

const MAX_SHARDS: usize = 64;
const MAX_PAYLOAD_BYTES: usize = 1024 * 1024;

static CANDIDATE_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("arm", DataType::UInt8, false),
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("raw", DataType::Float32, false),
    ]))
});

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchSpec {
    snapshot: SearchSnapshot,
    request: SearchRequest,
    shards: usize,
}

impl SearchSpec {
    fn validate(&self) -> Result<()> {
        let request = &self.request;
        validate::limits(request.k, request.rrf_k)?;
        let vector_weight = validate::weight(request.vector_weight, "vector_weight")?;
        let text_weight = request
            .text
            .as_ref()
            .map_or(Ok(0.0), |text| validate::weight(text.weight, "text_weight"))?;
        if !(((vector_weight + text_weight) / (request.rrf_k as f64 + 1.0)) as f32)
            .is_finite()
        {
            return plan_err!("Lake search weights exceed Float32 _score range");
        }
        self.snapshot.validate(request.text.is_some())?;
        if self.shards == 0
            || self.shards > MAX_SHARDS.min(self.snapshot.fragments.len().max(1))
            || request.vector.is_empty()
            || request.vector.iter().any(|value| !value.is_finite())
            || request.max_distance.is_some_and(|value| !value.is_finite())
            || (request.text.is_some() && request.max_distance.is_some())
        {
            return plan_err!("Invalid distributed Lance search request");
        }
        Ok(())
    }

    fn request(&self, table: &LanceReadOnlyTable) -> Result<SearchRequest> {
        let schema = table.schema();
        let mut request = self.request.clone();
        validate::index_requirements(&schema, &request)?;
        request.filter = request
            .filter
            .as_ref()
            .map(|expr| filter::normalize(expr, &schema))
            .transpose()?;
        Ok(request)
    }

    fn fragment_ids(&self, partition: usize) -> &[u32] {
        let fragments = &self.snapshot.fragments;
        let start = partition * fragments.len() / self.shards;
        let end = (partition + 1) * fragments.len() / self.shards;
        &fragments[start..end]
    }
}

pub(super) async fn plan_search(
    table: Arc<LanceReadOnlyTable>,
    request: SearchRequest,
    output: SchemaRef,
    partitions: usize,
    limit: Option<usize>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let snapshot = SearchSnapshot::pin(&table, &request).await?;
    let shards = partitions
        .clamp(1, MAX_SHARDS)
        .min(snapshot.fragments.len().max(1));
    let spec = Arc::new(SearchSpec {
        snapshot,
        request,
        shards,
    });
    spec.validate()?;
    if limit == Some(0) {
        return Ok(Arc::new(EmptyExec::new(output)));
    }
    let candidates =
        SearchCandidatesExec::new(Arc::clone(&spec), Some(Arc::clone(&table)));
    Ok(Arc::new(SearchMergeExec::try_new(
        spec,
        Some(table),
        Arc::new(candidates),
        output,
    )?))
}

fn properties(schema: SchemaRef, partitions: usize) -> Arc<PlanProperties> {
    Arc::new(
        PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        )
        .with_scheduling_type(SchedulingType::Cooperative),
    )
}

/// A zero-input leaf. Each partition searches a disjoint set of pinned fragments.
#[derive(Debug, Clone)]
pub struct SearchCandidatesExec {
    spec: Arc<SearchSpec>,
    table: Option<Arc<LanceReadOnlyTable>>,
    properties: Arc<PlanProperties>,
}

impl SearchCandidatesExec {
    fn new(spec: Arc<SearchSpec>, table: Option<Arc<LanceReadOnlyTable>>) -> Self {
        let properties = properties(Arc::clone(&CANDIDATE_SCHEMA), spec.shards);
        Self {
            spec,
            table,
            properties,
        }
    }

    async fn recall(self, partition: usize, ctx: &TaskContext) -> Result<RecordBatch> {
        let ids = self.spec.fragment_ids(partition);
        let table = match self.table {
            Some(table) => table,
            None => self.spec.snapshot.open(ctx).await?,
        };
        let request = self.spec.request(&table)?;
        if ids.is_empty() {
            return Ok(RecordBatch::new_empty(Arc::clone(&CANDIDATE_SCHEMA)));
        }
        let fragments = ids
            .iter()
            .map(|&id| {
                table
                    .dataset()
                    .get_fragment(id as usize)
                    .map(|fragment| fragment.metadata().clone())
                    .ok_or_else(|| {
                        internal_datafusion_err!("Missing Lance search fragment {id}")
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let segments = self
            .spec
            .snapshot
            .vector_scope(table.dataset(), ids)
            .await?;
        let (vector, text) =
            search_shard(&table, &request, &fragments, &segments).await?;

        let count = vector.len() + text.len();
        let mut arms = Vec::with_capacity(count);
        let mut keys = Vec::with_capacity(count);
        let mut addresses = Vec::with_capacity(count);
        let mut scores = Vec::with_capacity(count);
        for (arm, hits) in [(0, vector), (1, text)] {
            for hit in hits {
                let address = hit.row.row_addr.ok_or_else(|| {
                    internal_datafusion_err!(
                        "Lance candidate is missing its physical address"
                    )
                })?;
                let fragment = RowAddress::from(address).fragment_id();
                if ids.binary_search(&fragment).is_err() {
                    return exec_err!("Lance search candidate escaped fragment scope");
                }
                arms.push(arm);
                keys.push(hit.row.row_key);
                addresses.push(address);
                scores.push(hit.raw);
            }
        }
        Ok(RecordBatch::try_new(
            Arc::clone(&CANDIDATE_SCHEMA),
            vec![
                Arc::new(UInt8Array::from(arms)),
                Arc::new(UInt64Array::from(keys)),
                Arc::new(UInt64Array::from(addresses)),
                Arc::new(Float32Array::from(scores)),
            ],
        )?)
    }
}

impl DisplayAs for SearchCandidatesExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: version={}, shards={}",
            self.name(),
            self.spec.snapshot.version,
            self.spec.shards
        )
    }
}

impl ExecutionPlan for SearchCandidatesExec {
    fn name(&self) -> &'static str {
        "LakeSearchCandidatesExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("Lake search candidate source has no children");
        }
        Ok(self)
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition >= self.spec.shards {
            return internal_err!("Unknown Lance search shard {partition}");
        }
        let this = self.clone();
        let stream = stream::once(async move { this.recall(partition, &ctx).await });
        Ok(make_cooperative(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        ))))
    }
}

/// The single-partition barrier that forms global arm ranks and fetches winning rows.
#[derive(Debug, Clone)]
pub struct SearchMergeExec {
    input: Arc<dyn ExecutionPlan>,
    spec: Arc<SearchSpec>,
    table: Option<Arc<LanceReadOnlyTable>>,
    properties: Arc<PlanProperties>,
}

impl SearchMergeExec {
    fn try_new(
        spec: Arc<SearchSpec>,
        table: Option<Arc<LanceReadOnlyTable>>,
        input: Arc<dyn ExecutionPlan>,
        output: SchemaRef,
    ) -> Result<Self> {
        if input.schema() != *CANDIDATE_SCHEMA {
            return plan_err!("Lake search merge requires the candidate schema");
        }
        Ok(Self {
            input,
            spec,
            table,
            properties: properties(output, 1),
        })
    }

    async fn merge(self, ctx: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let output = self.schema();
        let mut stream = execute_stream(self.input, Arc::clone(&ctx))?;
        let request = &self.spec.request;
        let mut routes = GlobalCandidates::new(self.spec.shards, request);
        while let Some(batch) = stream.try_next().await? {
            routes.merge(&batch)?;
        }
        let vector = global_top_k(&mut routes.vector, request.k, true);
        let text = global_top_k(&mut routes.text, request.k, false);
        let vector_rows: Vec<_> = vector.iter().map(|hit| hit.row).collect();
        let text_rows: Vec<_> = text.iter().map(|hit| hit.row).collect();
        let text_weight = request.text.as_ref().map_or(1.0, |query| query.weight);
        let rows = rrf_fuse(
            request.rrf_k,
            request.k,
            &[
                (request.vector_weight, &vector_rows),
                (text_weight, &text_rows),
            ],
        )?;
        if rows.is_empty() {
            return execute_stream(Arc::new(EmptyExec::new(output)), ctx);
        }

        let distances = output.field_with_name(DISTANCE).is_ok().then(|| {
            let raw: HashMap<_, _> = vector
                .into_iter()
                .map(|hit| (hit.row.row_key, hit.raw))
                .collect();
            rows.iter()
                .map(|hit| raw.get(&hit.row_key).copied())
                .collect()
        });
        let table = match self.table {
            Some(table) => table,
            None => self.spec.snapshot.open(&ctx).await?,
        };
        materialize(&Engine::Lance(table), output, rows, distances)
            .await?
            .execute(0, ctx)
    }
}

impl DisplayAs for SearchMergeExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: version={}, k={}",
            self.name(),
            self.spec.snapshot.version,
            self.spec.request.k
        )
    }
}

impl ExecutionPlan for SearchMergeExec {
    fn name(&self) -> &'static str {
        "LakeSearchMergeExec"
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
        let [input] = <[_; 1]>::try_from(children).map_err(|_| {
            internal_datafusion_err!("Lake search merge requires one child")
        })?;
        Ok(Arc::new(Self::try_new(
            Arc::clone(&self.spec),
            self.table.clone(),
            input,
            self.schema(),
        )?))
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("Lake search merge has only partition 0");
        }
        let this = self.clone();
        let stream = stream::once(async move { this.merge(ctx).await }).try_flatten();
        Ok(make_cooperative(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        ))))
    }
}

struct GlobalCandidates {
    vector: HashMap<u64, Candidate>,
    text: HashMap<u64, Candidate>,
    addresses: HashMap<u64, u64>,
    remaining: usize,
    has_text: bool,
}

impl GlobalCandidates {
    fn new(shards: usize, request: &SearchRequest) -> Self {
        Self {
            vector: HashMap::new(),
            text: HashMap::new(),
            addresses: HashMap::new(),
            remaining: shards * request.k * if request.text.is_some() { 2 } else { 1 },
            has_text: request.text.is_some(),
        }
    }

    fn merge(&mut self, batch: &RecordBatch) -> Result<()> {
        self.remaining =
            self.remaining
                .checked_sub(batch.num_rows())
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Lake search candidate input exceeded the shard top-k bound"
                    )
                })?;
        let keys = column::<UInt64Array>(batch, ROW_ID)?;
        let addresses = column::<UInt64Array>(batch, ROW_ADDR)?;
        let arms = column::<UInt8Array>(batch, "arm")?;
        let raw = column::<Float32Array>(batch, "raw")?;
        for (((key, address), arm), value) in keys
            .iter()
            .zip(addresses.iter())
            .zip(arms.iter())
            .zip(raw.iter())
        {
            let (Some(key), Some(address), Some(arm), Some(raw)) =
                (key, address, arm, value)
            else {
                return exec_err!(
                    "Lake search candidate has a null identity, arm or score"
                );
            };
            if !raw.is_finite() {
                return exec_err!("Lake search candidate score must be finite");
            }
            let (route, distance) = match arm {
                0 => (&mut self.vector, true),
                1 if self.has_text => (&mut self.text, false),
                _ => return exec_err!("Invalid lake search candidate arm: {arm}"),
            };
            let known = self.addresses.entry(key).or_insert(address);
            if *known != address {
                return exec_err!(
                    "Conflicting physical addresses for lake search row {key}"
                );
            }
            let hit = Candidate {
                row: RankedRow {
                    row_key: key,
                    row_addr: Some(address),
                },
                raw,
            };
            let entry = route.entry(key).or_insert(hit);
            if compare(hit, *entry, distance).is_lt() {
                *entry = hit;
            }
        }
        Ok(())
    }
}

fn global_top_k(
    candidates: &mut HashMap<u64, Candidate>,
    k: usize,
    distance: bool,
) -> Vec<Candidate> {
    let mut ranks: Vec<_> = candidates.drain().map(|(_, hit)| hit).collect();
    if ranks.len() > k {
        ranks.select_nth_unstable_by(k, |left, right| compare(*left, *right, distance));
        ranks.truncate(k);
    }
    ranks.sort_unstable_by(|left, right| compare(*left, *right, distance));
    ranks
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum SearchOperator {
    Candidates(SearchSpec),
    Merge(SearchSpec),
}

/// Encode a distributed Lance search leaf or merge node for protocol version 1.
pub fn encode_search(node: &dyn ExecutionPlan) -> Result<Option<Vec<u8>>> {
    if node.downcast_delegate().is_some() {
        return Ok(None);
    }
    let wire = if let Some(candidates) = node.downcast_ref::<SearchCandidatesExec>() {
        SearchOperator::Candidates(candidates.spec.as_ref().clone())
    } else if let Some(merge) = node.downcast_ref::<SearchMergeExec>() {
        SearchOperator::Merge(merge.spec.as_ref().clone())
    } else {
        return Ok(None);
    };
    let payload = serde_json::to_vec(&wire).map_err(|err| {
        plan_datafusion_err!("Cannot encode Lake search payload: {err}")
    })?;
    check_payload_size(&payload)?;
    Ok(Some(payload))
}

/// Decode a version 1 search operator. Storage is resolved when a worker executes it.
pub fn rebuild_search(
    payload: &[u8],
    inputs: &[Arc<dyn ExecutionPlan>],
    schema: SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    check_payload_size(payload)?;
    let wire = serde_json::from_slice(payload)
        .map_err(|err| plan_datafusion_err!("Invalid Lake search payload: {err}"))?;
    match (wire, inputs) {
        (SearchOperator::Candidates(spec), []) if schema == *CANDIDATE_SCHEMA => {
            spec.validate()?;
            Ok(Arc::new(SearchCandidatesExec::new(Arc::new(spec), None)))
        }
        (SearchOperator::Merge(spec), [input]) => {
            spec.validate()?;
            for field in schema.fields() {
                if (field.name() == DISTANCE
                    && (field.data_type() != &DataType::Float32 || !field.is_nullable()))
                    || (field.name() == SCORE
                        && (field.data_type() != &DataType::Float32
                            || field.is_nullable()))
                {
                    return plan_err!("Invalid distributed Lance search score schema");
                }
            }
            Ok(Arc::new(SearchMergeExec::try_new(
                Arc::new(spec),
                None,
                Arc::clone(input),
                schema,
            )?))
        }
        _ => plan_err!("Invalid Lake search operator inputs or schema"),
    }
}

fn check_payload_size(bytes: &[u8]) -> Result<()> {
    if bytes.len() > MAX_PAYLOAD_BYTES {
        return plan_err!("Lake search payload exceeds 1 MiB");
    }
    Ok(())
}

pub(super) mod filter_wire {
    use datafusion_expr::Expr;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, ser};

    use crate::dist::filter::ScanFilter;

    #[expect(clippy::ref_option, reason = "Serde passes a reference to the field")]
    pub(in crate::search) fn serialize<S: Serializer>(
        expr: &Option<Expr>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        expr.as_ref()
            .map(ScanFilter::from_expr)
            .transpose()
            .map_err(ser::Error::custom)?
            .serialize(serializer)
    }

    pub(in crate::search) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Expr>, D::Error> {
        Ok(Option::<ScanFilter>::deserialize(deserializer)?.map(ScanFilter::into_expr))
    }
}

#[cfg(test)]
#[path = "../../tests/search_contract/global_merge.rs"]
mod tests;
