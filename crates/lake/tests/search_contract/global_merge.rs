// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;

fn candidates(rows: &[(u8, u64, u64, f32)]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::clone(&CANDIDATE_SCHEMA),
        vec![
            Arc::new(UInt8Array::from_iter_values(rows.iter().map(|row| row.0))),
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|row| row.1))),
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|row| row.2))),
            Arc::new(Float32Array::from_iter_values(rows.iter().map(|row| row.3))),
        ],
    )
    .unwrap()
}

#[test]
fn merge_deduplicates_routes_before_truncation_and_ranking() {
    let request = SearchRequest {
        vector_column: "embedding".into(),
        vector: vec![1.0],
        text: Some(crate::search::TextQuery {
            column: "caption".into(),
            query: "rain".into(),
            weight: 1.0,
        }),
        k: 2,
        rrf_k: 60,
        vector_weight: 1.0,
        filter: None,
        max_distance: None,
    };
    let left = candidates(&[(0, 1, 31, 0.5), (0, 4, 32, 0.25), (1, 1, 31, 3.0)]);
    let right = candidates(&[(0, 2, 33, 0.25), (0, 4, 32, 0.3), (1, 4, 32, 7.0)]);

    for order in [[&left, &right], [&right, &left]] {
        let mut candidates = GlobalCandidates::new(2, &request);
        for batch in order {
            candidates.merge(batch).unwrap();
        }
        let vector = global_top_k(&mut candidates.vector, request.k, true);
        let text = global_top_k(&mut candidates.text, request.k, false);
        assert_eq!(
            vector.iter().map(|hit| hit.row.row_key).collect::<Vec<_>>(),
            [2, 4]
        );
        assert_eq!(
            text.iter().map(|hit| hit.row.row_key).collect::<Vec<_>>(),
            [4, 1]
        );
        assert_eq!(vector[1].raw, 0.25);
        let vector: Vec<_> = vector.iter().map(|hit| hit.row).collect();
        let text: Vec<_> = text.iter().map(|hit| hit.row).collect();
        let fused = rrf_fuse(60, 2, &[(1.0, &vector), (1.0, &text)]).unwrap();
        assert_eq!(fused[0].row_key, 4);
        assert_eq!(fused[0].score, 1.0 / 62.0 + 1.0 / 61.0);
        assert_eq!(fused[1].row_key, 2);
    }

    let mut global = GlobalCandidates::new(2, &request);
    global.merge(&left).unwrap();
    assert!(
        global
            .merge(&candidates(&[(1, 1, 99, 1.0)]))
            .unwrap_err()
            .to_string()
            .contains("Conflicting physical addresses")
    );
}
