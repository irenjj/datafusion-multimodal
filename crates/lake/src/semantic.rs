// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Exact Dot recall over a time-constrained, pinned Lance frame snapshot.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int8Array, Int32Array, Int64Array,
    PrimitiveArray, RecordBatch, StringArray, UInt64Array,
};
use arrow::compute::cast;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Schema};
use datafusion_common::{Result, exec_datafusion_err, exec_err, plan_err};
use datafusion_physical_plan::SendableRecordBatchStream;
use futures::TryStreamExt;
use lance::dataset::ProjectionRequest;
use lance_core::ROW_ID;
use lance_linalg::distance::DistanceType;
use serde::{Deserialize, Serialize};

use crate::LanceReadOnlyTable;
use crate::lance_table::lance_scan_error;

const EMBEDDINGS: &str = "embeddings";
const BATCH_ROWS: usize = 4096;
const CANDIDATE_COLUMNS: [&str; 4] =
    ["trip_id", "month", "start_trip_ts_sec", "end_trip_ts_sec"];
const FRAME_COLUMNS: [&str; 11] = [
    "pk",
    "trip_id",
    "trip_ts_sec",
    "month",
    "bag_name",
    "bag_id",
    "bag_prefix",
    "timestamp",
    "timestamp_us",
    "camera_type",
    "year_month",
];

/// One independently ranked query. Distances use Lance's Dot metric.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateQuery {
    /// A Float32 query matching the vector column's dimensions.
    pub vector: Vec<f32>,
    /// Maximum number of distinct frame PKs.
    pub top_k: usize,
    /// Inclusive distance ceiling, when supplied.
    pub max_distance: Option<f64>,
    /// Accepted camera codes. An empty list accepts all cameras.
    #[serde(default)]
    pub camera_types: Vec<i8>,
}

/// Stable frame identity and source evidence from the pinned snapshot.
#[derive(Clone, Debug, Serialize)]
struct FrameEvidence {
    pk: String,
    trip_id: i64,
    trip_ts_sec: i64,
    month: String,
    bag_name: Option<String>,
    bag_id: Option<i64>,
    bag_prefix: Option<String>,
    frame_anchor_timestamp: Option<i64>,
    timestamp_us: Option<i64>,
    camera_type: Option<i8>,
    year_month: Option<i32>,
}

/// A frame with its raw Lance distance. Order in a lane determines its rank.
#[derive(Debug, Serialize)]
struct CandidateHit {
    #[serde(flatten)]
    evidence: FrameEvidence,
    // Losslessly serialize the Float32 kernel result for inclusive Float64 thresholds.
    distance: f64,
}

/// Results and measured row counts from a single pinned execution.
#[derive(Debug, Serialize)]
pub struct CandidateSearchResult {
    lance_version: u64,
    lance_manifest_path: String,
    candidate_row_count: u64,
    expanded_pair_count: u64,
    distinct_key_count: u64,
    matched_frame_count: u64,
    metadata_rows_scanned: u64,
    vector_rows_read: u64,
    vector_batches: u64,
    lanes: Vec<Vec<CandidateHit>>,
}

type Interval = (i64, i64);

#[derive(Default)]
struct Candidates {
    by_month: BTreeMap<String, HashMap<i64, Vec<Interval>>>,
    rows: u64,
    expanded: u64,
    distinct: u64,
}

impl Candidates {
    async fn read(mut stream: SendableRecordBatchStream, expected: u64) -> Result<Self> {
        let mut candidates = Self::default();
        let names: Vec<_> = stream
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect();
        if names != CANDIDATE_COLUMNS || expected == 0 {
            return plan_err!(
                "Candidate Parquet requires trip_id, month and inclusive trip-second bounds with a positive expected row count"
            );
        }
        while let Some(batch) = stream.try_next().await? {
            let trips = column::<Int64Array>(&batch, "trip_id")?;
            let months = column::<StringArray>(&batch, "month")?;
            let starts = column::<Int64Array>(&batch, "start_trip_ts_sec")?;
            let ends = column::<Int64Array>(&batch, "end_trip_ts_sec")?;
            candidates.rows = add_count(candidates.rows, batch.num_rows() as u64)?;
            if candidates.rows > expected {
                return exec_err!("Candidate Parquet row count changed");
            }
            for (((trip, month), start), end) in trips
                .iter()
                .zip(months.iter())
                .zip(starts.iter())
                .zip(ends.iter())
            {
                let (Some(trip), Some(month), Some(start), Some(end)) =
                    (trip, month, start, end)
                else {
                    return exec_err!(
                        "Candidate Parquet contains null identity or time bounds"
                    );
                };
                if month.len() != 6
                    || !month.bytes().all(|byte| byte.is_ascii_digit())
                    || start > end
                {
                    return exec_err!(
                        "Candidate Parquet contains an invalid month or time range"
                    );
                }
                candidates.expanded =
                    add_count(candidates.expanded, interval_len(start, end)?)?;
                candidates
                    .by_month
                    .entry(month.to_owned())
                    .or_default()
                    .entry(trip)
                    .or_default()
                    .push((start, end));
            }
        }
        if candidates.rows != expected {
            return exec_err!("Candidate Parquet row count changed");
        }
        for ranges in candidates
            .by_month
            .values_mut()
            .flat_map(HashMap::values_mut)
        {
            ranges.sort_unstable();
            let mut merged = 0;
            for index in 0..ranges.len() {
                let (start, end) = ranges[index];
                if merged > 0 && start <= ranges[merged - 1].1.saturating_add(1) {
                    ranges[merged - 1].1 = end.max(ranges[merged - 1].1);
                } else {
                    ranges[merged] = (start, end);
                    merged += 1;
                }
            }
            ranges.truncate(merged);
            for &(start, end) in ranges.iter() {
                candidates.distinct =
                    add_count(candidates.distinct, interval_len(start, end)?)?;
            }
        }
        Ok(candidates)
    }

    fn contains(&self, month: &str, trip: i64, second: i64) -> bool {
        let Some(ranges) = self.by_month.get(month).and_then(|trips| trips.get(&trip))
        else {
            return false;
        };
        let index = ranges.partition_point(|&(start, _)| start <= second);
        index > 0 && second <= ranges[index - 1].1
    }
}

fn add_count(count: u64, increment: u64) -> Result<u64> {
    count
        .checked_add(increment)
        .ok_or_else(|| exec_datafusion_err!("Semantic search count overflow"))
}

fn interval_len(start: i64, end: i64) -> Result<u64> {
    u64::try_from(i128::from(end) - i128::from(start) + 1)
        .map_err(|_| exec_datafusion_err!("Candidate time range count overflow"))
}

fn column<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .and_then(|value| value.as_any().downcast_ref::<T>())
        .ok_or_else(|| {
            exec_datafusion_err!(
                "Semantic search column {name:?} is missing or has the wrong type"
            )
        })
}

fn value<T: ArrowPrimitiveType>(
    column: &PrimitiveArray<T>,
    row: usize,
) -> Option<T::Native> {
    (!column.is_null(row)).then(|| column.value(row))
}

fn text(column: &StringArray, row: usize) -> Option<String> {
    (!column.is_null(row)).then(|| column.value(row).to_owned())
}

struct FrameColumns<'a> {
    ids: &'a UInt64Array,
    pk: &'a StringArray,
    trip: &'a Int64Array,
    second: &'a Int64Array,
    month: &'a StringArray,
    bag_name: &'a StringArray,
    bag_id: &'a Int64Array,
    bag_prefix: &'a StringArray,
    timestamp: &'a Int64Array,
    timestamp_us: &'a Int64Array,
    camera: &'a Int8Array,
    year_month: &'a Int32Array,
}

impl<'a> FrameColumns<'a> {
    fn read(batch: &'a RecordBatch) -> Result<Self> {
        Ok(Self {
            ids: column(batch, ROW_ID)?,
            pk: column(batch, "pk")?,
            trip: column(batch, "trip_id")?,
            second: column(batch, "trip_ts_sec")?,
            month: column(batch, "month")?,
            bag_name: column(batch, "bag_name")?,
            bag_id: column(batch, "bag_id")?,
            bag_prefix: column(batch, "bag_prefix")?,
            timestamp: column(batch, "timestamp")?,
            timestamp_us: column(batch, "timestamp_us")?,
            camera: column(batch, "camera_type")?,
            year_month: column(batch, "year_month")?,
        })
    }

    fn evidence(&self, row: usize) -> Result<FrameEvidence> {
        let pk = self.pk.value(row);
        if self.pk.is_null(row) || pk.is_empty() {
            return exec_err!("Candidate frame contains a null or empty PK");
        }
        Ok(FrameEvidence {
            pk: pk.to_owned(),
            trip_id: self.trip.value(row),
            trip_ts_sec: self.second.value(row),
            month: self.month.value(row).to_owned(),
            bag_name: text(self.bag_name, row),
            bag_id: value(self.bag_id, row),
            bag_prefix: text(self.bag_prefix, row),
            frame_anchor_timestamp: value(self.timestamp, row),
            timestamp_us: value(self.timestamp_us, row),
            camera_type: value(self.camera, row),
            year_month: value(self.year_month, row),
        })
    }
}

#[derive(Clone)]
struct Ranked {
    distance: f32,
    row_id: u64,
    frame: Arc<FrameEvidence>,
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.frame.pk.cmp(&other.frame.pk))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Ranked {}

struct Lane {
    vector: ArrayRef,
    query: CandidateQuery,
    ordered: BTreeSet<Ranked>,
    by_pk: HashMap<String, Ranked>,
}

impl Lane {
    fn new(
        mut query: CandidateQuery,
        element: &DataType,
        dimension: usize,
    ) -> Result<Self> {
        if query.top_k == 0
            || query.vector.len() != dimension
            || query.vector.iter().any(|value| !value.is_finite())
            || query.max_distance.is_some_and(|value| !value.is_finite())
            || query.camera_types.len() > 256
        {
            return plan_err!(
                "Invalid semantic search vector, Top-K, distance or cameras"
            );
        }
        let vector = cast(
            &Float32Array::from(std::mem::take(&mut query.vector)),
            element,
        )?;
        Ok(Self {
            vector,
            query,
            ordered: BTreeSet::new(),
            by_pk: HashMap::new(),
        })
    }

    fn accepts_camera(&self, camera: Option<i8>) -> bool {
        self.query.camera_types.is_empty()
            || camera.is_some_and(|code| self.query.camera_types.contains(&code))
    }

    fn push(&mut self, hit: Ranked) {
        if let Some(old) = self.by_pk.get(&hit.frame.pk) {
            // Match Spark's within-PK sort, then break residual ties by row ID.
            if hit
                .cmp(old)
                .then_with(|| {
                    (
                        hit.frame.frame_anchor_timestamp,
                        hit.frame.camera_type,
                        &hit.frame.bag_name,
                        hit.row_id,
                    )
                        .cmp(&(
                            old.frame.frame_anchor_timestamp,
                            old.frame.camera_type,
                            &old.frame.bag_name,
                            old.row_id,
                        ))
                })
                .is_ge()
            {
                return;
            }
            self.ordered.remove(old);
        } else if self.ordered.len() == self.query.top_k {
            if self.ordered.last().is_some_and(|worst| hit >= *worst) {
                return;
            }
            if let Some(worst) = self.ordered.pop_last() {
                self.by_pk.remove(&worst.frame.pk);
            }
        }
        self.by_pk.insert(hit.frame.pk.clone(), hit.clone());
        self.ordered.insert(hit);
    }

    fn finish(self, candidates: &Candidates) -> Result<Vec<CandidateHit>> {
        drop(self.by_pk);
        self.ordered
            .into_iter()
            .map(|ranked| {
                let frame = Arc::unwrap_or_clone(ranked.frame);
                if !candidates.contains(&frame.month, frame.trip_id, frame.trip_ts_sec) {
                    return exec_err!("Ranked frame failed exact candidate membership");
                }
                Ok(CandidateHit {
                    evidence: frame,
                    distance: f64::from(ranked.distance),
                })
            })
            .collect()
    }
}

/// Score candidate frames on one pinned table. Candidate identity uses
/// (trip_id, month, trip_ts_sec) with inclusive, merged time ranges.
/// Camera and candidate membership restrict vector reads. Each lane keeps
/// up to its requested number of distinct PKs across the whole snapshot.
///
/// # Errors
/// An invalid candidate, schema, query or read fails the whole result, as
/// does exceeding the optional budget on metadata rows emitted by the scan.
pub async fn search_candidates(
    table: &LanceReadOnlyTable,
    candidates: SendableRecordBatchStream,
    expected_candidate_rows: u64,
    queries: Vec<CandidateQuery>,
    max_metadata_rows: Option<u64>,
) -> Result<CandidateSearchResult> {
    if !(1..=8).contains(&queries.len()) {
        return plan_err!("Candidate search needs 1 to 8 queries");
    }
    let dataset = table.dataset();
    let schema = Schema::from(dataset.schema());
    let DataType::FixedSizeList(element, dimension) =
        schema.field_with_name(EMBEDDINGS)?.data_type()
    else {
        return plan_err!("Candidate search requires fixed-size Lance embeddings");
    };
    if !matches!(element.data_type(), DataType::Float16 | DataType::Float32)
        || *dimension < 1
    {
        return plan_err!(
            "Candidate search requires Float16 or Float32 Lance embeddings"
        );
    }
    let mut lanes = queries
        .into_iter()
        .map(|query| Lane::new(query, element.data_type(), *dimension as usize))
        .collect::<Result<Vec<_>>>()?;
    let candidates = Candidates::read(candidates, expected_candidate_rows).await?;
    let month_values = candidates
        .by_month
        .keys()
        .map(|month| format!("'{month}'"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut scanner = dataset.scan();
    scanner
        .project(&FRAME_COLUMNS)
        .map_err(lance_scan_error)?
        .with_row_id()
        .batch_size(BATCH_ROWS)
        .filter(&format!("month IN ({month_values})"))
        .map_err(lance_scan_error)?;
    if max_metadata_rows.is_some() {
        // Keep optional probe read-ahead small. The row ceiling is logical and
        // storage still reads at the granularity of Lance pages and fragments.
        scanner.batch_readahead(1).fragment_readahead(1);
    }
    let mut stream = scanner.try_into_stream().await.map_err(lance_scan_error)?;
    let mut result = CandidateSearchResult {
        lance_version: table.dataset_version(),
        lance_manifest_path: dataset.manifest_location().path.to_string(),
        candidate_row_count: candidates.rows,
        expanded_pair_count: candidates.expanded,
        distinct_key_count: candidates.distinct,
        matched_frame_count: 0,
        metadata_rows_scanned: 0,
        vector_rows_read: 0,
        vector_batches: 0,
        lanes: Vec::new(),
    };
    while let Some(batch) = stream.try_next().await.map_err(lance_scan_error)? {
        result.metadata_rows_scanned =
            add_count(result.metadata_rows_scanned, batch.num_rows() as u64)?;
        if max_metadata_rows.is_some_and(|limit| result.metadata_rows_scanned > limit) {
            return exec_err!("Semantic search metadata row budget exceeded");
        }
        let columns = FrameColumns::read(&batch)?;
        let mut matched = Vec::new();
        let mut ids = Vec::new();
        for (row, ((trip, second), month)) in columns
            .trip
            .iter()
            .zip(columns.second.iter())
            .zip(columns.month.iter())
            .enumerate()
        {
            let (Some(trip), Some(second), Some(month)) = (trip, second, month) else {
                continue;
            };
            if !candidates.contains(month, trip, second) {
                continue;
            }
            result.matched_frame_count = add_count(result.matched_frame_count, 1)?;
            if lanes
                .iter()
                .any(|lane| lane.accepts_camera(value(columns.camera, row)))
            {
                let id = value(columns.ids, row).ok_or_else(|| {
                    exec_datafusion_err!("Candidate frame omitted its Lance row ID")
                })?;
                ids.push(id);
                matched.push(Arc::new(columns.evidence(row)?));
            }
        }
        if ids.is_empty() {
            continue;
        }
        let batch = dataset
            .take_rows(
                &ids,
                ProjectionRequest::from_sql([(EMBEDDINGS, EMBEDDINGS)]),
            )
            .await
            .map_err(lance_scan_error)?;
        let vectors = column::<FixedSizeListArray>(&batch, EMBEDDINGS)?;
        if vectors.len() != ids.len() || vectors.values().null_count() > 0 {
            return exec_err!(
                "Candidate vector read returned incomplete rows or null elements"
            );
        }
        result.vector_rows_read =
            add_count(result.vector_rows_read, vectors.len() as u64)?;
        result.vector_batches = add_count(result.vector_batches, 1)?;
        for lane in &mut lanes {
            let distances = DistanceType::Dot.batch(lane.vector.as_ref(), vectors)?;
            for ((distance, frame), &row_id) in distances.iter().zip(&matched).zip(&ids) {
                let Some(distance) = distance else { continue };
                if !lane.accepts_camera(frame.camera_type) {
                    continue;
                }
                if !distance.is_finite() {
                    return exec_err!(
                        "Candidate vector returned non-finite Dot distance"
                    );
                }
                if lane
                    .query
                    .max_distance
                    .is_none_or(|max| f64::from(distance) <= max)
                {
                    lane.push(Ranked {
                        distance,
                        row_id,
                        frame: Arc::clone(frame),
                    });
                }
            }
        }
    }
    result.lanes = lanes
        .into_iter()
        .map(|lane| lane.finish(&candidates))
        .collect::<Result<_>>()?;
    Ok(result)
}
