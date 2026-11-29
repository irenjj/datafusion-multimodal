// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;

use arrow::array::{AsArray, RecordBatch};
use arrow::datatypes::{Float32Type, Int32Type};
use datafusion_catalog::{Session, TableFunctionArgs, TableFunctionImpl};
use datafusion_expr::Expr;
use datafusion_lake::{LakeTableOptions, RequiredIndexSpec};
use datafusion_physical_plan::collect;
use lance_linalg::distance::DistanceType;
use lance_testing::datafusion::TestSession;

pub(super) fn required(dimension: u32) -> LakeTableOptions {
    LakeTableOptions {
        required_indices: vec![
            RequiredIndexSpec::Vector {
                column: "embedding".into(),
                dimension,
            },
            RequiredIndexSpec::FullText {
                column: "caption".into(),
            },
        ],
    }
}

pub(super) async fn search_rows(
    function: &dyn TableFunctionImpl,
    args: &[Expr],
    columns: &[&str],
) -> Vec<RecordBatch> {
    let session = TestSession::default();
    let provider = function
        .call_with_args(TableFunctionArgs::new(args, &session))
        .unwrap();
    let schema = provider.schema();
    let projection = columns
        .iter()
        .map(|column| schema.index_of(column).unwrap())
        .collect::<Vec<_>>();
    let plan = provider
        .scan(&session, Some(&projection), &[], None)
        .await
        .unwrap();
    collect(plan, session.task_ctx()).await.unwrap()
}

pub(super) fn assert_scores(
    batches: &[RecordBatch],
    score_column: &str,
    expected: &[(i32, f64)],
) {
    let actual = batches
        .iter()
        .flat_map(|batch| {
            batch["id"]
                .as_primitive::<Int32Type>()
                .iter()
                .zip(batch[score_column].as_primitive::<Float32Type>().iter())
                .map(|(id, score)| (id.unwrap(), f64::from(score.unwrap())))
        })
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), expected.len(), "{actual:?}");
    for ((actual_id, actual_score), &(id, score)) in actual.into_iter().zip(expected) {
        assert_eq!(actual_id, id);
        assert!(
            (actual_score - score).abs() < 1e-6,
            "row {id}: {actual_score} != {score}"
        );
    }
}

pub(super) fn exact_distances<const N: usize>(
    vectors: &[(i32, [f32; N])],
    query: [f32; N],
    distance: DistanceType,
) -> Vec<(i32, f64)> {
    let query = query.map(f64::from);
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut distances = vectors
        .iter()
        .map(|(id, vector)| {
            let vector = vector.map(f64::from);
            let dot = || query.iter().zip(vector).map(|(a, b)| a * b).sum::<f64>();
            let distance = match distance {
                DistanceType::L2 => {
                    query.iter().zip(vector).map(|(a, b)| (a - b).powi(2)).sum()
                }
                DistanceType::Cosine => 1.0 - dot() / (norm(&query) * norm(&vector)),
                DistanceType::Dot => 1.0 - dot(),
                _ => unreachable!(),
            };
            (*id, distance)
        })
        .collect::<Vec<_>>();
    distances.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    distances
}

pub(super) fn exact_bm25(documents: &[(i32, &str)], term: &str) -> Vec<(i32, f64)> {
    let counts = documents
        .iter()
        .map(|(id, text)| {
            let tokens: Vec<_> = text.split_whitespace().collect();
            let tf = tokens.iter().filter(|&&token| token == term).count();
            (*id, tokens.len() as f64, tf as f64)
        })
        .collect::<Vec<_>>();
    let n = counts.len() as f64;
    let df = counts.iter().filter(|(_, _, tf)| *tf > 0.0).count() as f64;
    let avg_len = counts.iter().map(|(_, len, _)| len).sum::<f64>() / n;
    let idf = ((n - df + 0.5) / (df + 0.5)).ln_1p();
    let mut scores = counts
        .into_iter()
        .filter(|(_, _, tf)| *tf > 0.0)
        .map(|(id, len, tf)| {
            let denominator = tf + 1.2 * (0.25 + 0.75 * len / avg_len);
            (id, idf * 2.2 * tf / denominator)
        })
        .collect::<Vec<_>>();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scores
}

pub(super) fn exact_rrf(k: usize, routes: &[(&[(i32, f64)], f64)]) -> Vec<(i32, f64)> {
    let mut scores = BTreeMap::new();
    for &(route, weight) in routes {
        for (rank, &(id, _)) in route.iter().take(k).enumerate() {
            *scores.entry(id).or_insert(0.0) += weight / (61 + rank) as f64;
        }
    }
    let mut rows: Vec<(i32, f64)> = scores.into_iter().collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    rows.truncate(k);
    rows
}
