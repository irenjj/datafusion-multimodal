// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{Array, Float32Array, RecordBatch, UInt64Array};
use arrow::datatypes::SchemaRef;
use datafusion_common::{Result, exec_datafusion_err, exec_err};
use datafusion_physical_plan::ExecutionPlan;
use futures::TryStreamExt;
use lance::dataset::scanner::Scanner;
use lance_core::datatypes::BlobHandling;
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::scalar::FullTextSearchQuery;
use lance_table::format::Fragment;
use uuid::Uuid;

use crate::lance_table::lance_scan_error;
use crate::{InclusiveRowRange, LanceReadOnlyTable};

use super::{DISTANCE, FusedRow, RankedRow, SCORE, SearchRequest, TextQuery};

#[derive(Debug, Clone, Copy)]
pub(super) struct Candidate {
    pub(super) row: RankedRow,
    pub(super) raw: f32,
}

pub(super) async fn search(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
) -> Result<(Vec<RankedRow>, Vec<RankedRow>)> {
    let mut vector = vector_scan(table, request, None)?;
    table
        .select_vector_index(&request.vector_column, &mut vector)
        .await?;
    let (vector, text) = search_candidates(table, request, None, vector).await?;
    let rows = |hits: Vec<Candidate>| hits.into_iter().map(|hit| hit.row).collect();
    Ok((rows(vector), rows(text)))
}

pub(super) async fn search_shard(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: &[Fragment],
    vector_segments: &[Uuid],
) -> Result<(Vec<Candidate>, Vec<Candidate>)> {
    let mut vector = vector_scan(table, request, Some(fragments))?;
    vector
        .with_index_segments(vector_segments.to_vec())
        .map_err(lance_scan_error)?;
    // FixedSizeList<Float32> IVF-Flat computes actual distances. Probing all
    // partitions makes local truncation independent of the fragment grouping.
    vector.search_effort(1.0).map_err(lance_scan_error)?;
    search_candidates(table, request, Some(fragments), vector).await
}

fn vector_scan(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: Option<&[Fragment]>,
) -> Result<Scanner> {
    let query = Float32Array::from(request.vector.clone());
    let mut vector = narrow_scan(table, request, fragments)?;
    vector
        .nearest(&request.vector_column, &query, request.k)
        .map_err(lance_scan_error)?;
    // Lance's upper bound is exclusive. Move to the next Float32 to accept
    // equality with the caller's threshold. Every finite score fits at f32::MAX.
    let upper = request
        .max_distance
        .filter(|&max| max < f32::MAX)
        .map(f32::next_up);
    if upper.is_some() {
        vector.distance_range(None, upper);
    }
    Ok(vector)
}

async fn search_candidates(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: Option<&[Fragment]>,
    vector: Scanner,
) -> Result<(Vec<Candidate>, Vec<Candidate>)> {
    let vector = scored_rows(vector, DISTANCE, request.k);
    if let Some(text) = &request.text {
        let text = Box::pin(text_search(table, request, fragments, text));
        futures::try_join!(vector, text)
    } else {
        Ok((vector.await?, Vec::new()))
    }
}

async fn text_search(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: Option<&[Fragment]>,
    text: &TextQuery,
) -> Result<Vec<Candidate>> {
    let k = request.k;
    if fragments.is_none() {
        return text_candidates(table, request, fragments, text, k).await;
    }
    // The native posting collector can cut through equal BM25 scores before
    // the scanner sorts by row ID. Fetch past the entire boundary tie before
    // this shard chooses the first k under our global ordering.
    const MAX_FETCH: usize = 100_001;
    let mut fetch = k + 1;
    loop {
        let mut hits = text_candidates(table, request, fragments, text, fetch).await?;
        if hits.len() < fetch || !hits[k - 1].raw.total_cmp(&hits[fetch - 1].raw).is_eq()
        {
            hits.truncate(k);
            return Ok(hits);
        }
        if fetch == MAX_FETCH {
            return exec_err!(
                "Lance BM25 top-k boundary tie exceeds {MAX_FETCH} candidates per shard"
            );
        }
        fetch = (2 * fetch).min(MAX_FETCH);
    }
}

async fn text_candidates(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: Option<&[Fragment]>,
    text: &TextQuery,
    fetch: usize,
) -> Result<Vec<Candidate>> {
    let mut scanner = narrow_scan(table, request, fragments)?;
    // A row Match uses the scanner's entire logical BM25 index. The fragment
    // selection restricts eligible rows, and leaves the corpus statistics global.
    let query = FullTextSearchQuery::new(text.query.clone())
        .with_column(text.column.clone())
        .map_err(lance_scan_error)?
        .limit(Some(fetch as i64));
    scanner.full_text_search(query).map_err(lance_scan_error)?;
    scored_rows(scanner, SCORE, fetch).await
}

fn narrow_scan(
    table: &LanceReadOnlyTable,
    request: &SearchRequest,
    fragments: Option<&[Fragment]>,
) -> Result<Scanner> {
    let mut scanner = table.dataset().scan();
    scanner
        .empty_project()
        .map_err(lance_scan_error)?
        .blob_handling(BlobHandling::BlobsDescriptions)
        .with_row_id()
        .with_row_address()
        .prefilter(true);
    if let Some(fragments) = fragments {
        scanner.with_fragments(fragments.to_vec());
    }
    if let Some(filter) = &request.filter {
        scanner.filter_expr(filter.clone());
    }
    Ok(scanner)
}

pub(super) fn column<'a, T: Array + 'static>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_any().downcast_ref::<T>())
        .ok_or_else(|| {
            exec_datafusion_err!("Lance search omitted or mistyped column {name:?}")
        })
}

async fn scored_rows(scanner: Scanner, score: &str, k: usize) -> Result<Vec<Candidate>> {
    let mut stream = scanner.try_into_stream().await.map_err(lance_scan_error)?;
    let mut ranked = Vec::with_capacity(k);
    while let Some(batch) = stream.try_next().await.map_err(lance_scan_error)? {
        let ids = column::<UInt64Array>(&batch, ROW_ID)?;
        let addresses = column::<UInt64Array>(&batch, ROW_ADDR)?;
        let scores = column::<Float32Array>(&batch, score)?;
        for ((id, addr), raw) in ids.iter().zip(addresses.iter()).zip(scores.iter()) {
            let (Some(row_key), Some(row_addr), Some(raw)) = (id, addr, raw) else {
                return exec_err!("Lance search returned a null score or row identity");
            };
            if !raw.is_finite() {
                return exec_err!("Lance search returned a non-finite score");
            }
            ranked.push(Candidate {
                row: RankedRow {
                    row_key,
                    row_addr: Some(row_addr),
                },
                raw,
            });
            if ranked.len() > k {
                return exec_err!("Lance search exceeded its shard top-k bound");
            }
        }
    }
    ranked.sort_unstable_by(|left, right| compare(*left, *right, score == DISTANCE));
    Ok(ranked)
}

pub(super) fn compare(
    left: Candidate,
    right: Candidate,
    distance: bool,
) -> std::cmp::Ordering {
    let quality = left.raw.total_cmp(&right.raw);
    let best_first = if distance { quality } else { quality.reverse() };
    best_first.then(left.row.row_key.cmp(&right.row.row_key))
}

pub(super) fn scan_with_row_addrs(
    table: &LanceReadOnlyTable,
    schema: SchemaRef,
    rows: &[FusedRow],
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut fragments = BTreeMap::<_, Vec<_>>::new();
    for row in rows {
        let addr = row.row_addr.ok_or_else(|| {
            exec_datafusion_err!(
                "Lance search row {} has no physical address",
                row.row_key
            )
        })?;
        let addr = RowAddress::from(addr);
        let offset = u64::from(addr.row_offset());
        fragments
            .entry(addr.fragment_id())
            .or_default()
            .push(InclusiveRowRange {
                from: offset,
                to: offset,
            });
    }
    for ranges in fragments.values_mut() {
        ranges.sort_unstable_by_key(|range| range.from);
    }
    table.scan_row_ranges(schema, fragments)
}
