// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{
    ArrayRef, AsArray, FixedSizeListArray, Float32Array, Int32Array, LargeStringArray,
    RecordBatch, StringArray,
};
use arrow::datatypes::{Float32Type, UInt64Type};
use datafusion_expr::lit;
use datafusion_lake::index_build::{
    LanceVectorIndexOptions, build_lance_fts_index, build_lance_vector_index,
};
use datafusion_lake::{
    LakeObjectStores, LakeSearchCatalog, LanceReadOnlyTable, hybrid_search_function,
    vector_search_function,
};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::transaction::{Operation, Transaction};
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance_core::ROW_ID;
use lance_core::utils::address::RowAddress;
use lance_file::version::LanceFileVersion;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::FullTextSearchQuery;
use lance_io::object_store::ObjectStoreParams;
use lance_linalg::distance::DistanceType;
use lance_table_runtime::write::{InsertBuilder, WriteParams};
use lance_table_runtime::{CommitBuilder, Table};

#[path = "support/search.rs"]
mod search;

use search::{
    assert_scores, exact_bm25, exact_distances, exact_rrf, required, search_rows,
};

const LIVE_VECTORS: [(i32, [f32; 2]); 5] = [
    (10, [1., 0.]),
    (13, [2., 1.]),
    (14, [0., 2.]),
    (15, [0., -1.]),
    (17, [-2., 0.]),
];
const DOCUMENTS: [(i32, &str); 5] = [
    (10, "clay quartz"),
    (12, "clay clay"),
    (14, "quartz quartz"),
    (15, "rock dust"),
    (17, "rock rock dust"),
];
const QUERY: [f32; 2] = [2., 0.4];

#[tokio::test]
async fn builds_exact_ivf_flat_and_bm25_on_live_rows() {
    for (distance, partitions, stable_ids, large_text) in [
        (DistanceType::L2, 1, false, false),
        (DistanceType::Cosine, 2, true, true),
        (DistanceType::Dot, 5, false, false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let stores = LakeObjectStores::default();
        let source = write(uri, fixture_rows(large_text), stable_ids).await;
        assert_eq!(source.count_fragments(), 3);
        let first = source.get_fragments().into_iter().next().unwrap();
        let deleted = first.extend_deletions([1]).await.unwrap().unwrap();
        assert!(deleted.metadata().deletion_file.is_some());
        let base = CommitBuilder::new(&source)
            .execute(Transaction::new(
                source.version_id(),
                Operation::Delete {
                    updated_fragments: vec![deleted.into()],
                    deleted_fragment_ids: vec![],
                    predicate: "id = 11".into(),
                },
                None,
            ))
            .await
            .unwrap();
        let vector_version = build_lance_vector_index(
            uri,
            "embedding",
            LanceVectorIndexOptions {
                num_partitions: partitions,
                distance,
                name: Some("vectors"),
            },
            &stores,
        )
        .await
        .unwrap();
        assert_eq!(vector_version, base.version_id() + 1);
        let text_version = build_lance_fts_index(uri, "caption", None, &stores)
            .await
            .unwrap();
        assert_eq!(text_version, vector_version + 1);
        let pinned = LanceReadOnlyTable::open(uri, None, &required(2))
            .await
            .unwrap();
        assert_eq!(pinned.dataset_version(), text_version);

        let dataset = Dataset::open(uri).await.unwrap();
        assert_stored_vector_keys(&dataset, &base, partitions, stable_ids).await;
        let distances = exact_distances(&LIVE_VECTORS, QUERY, distance);
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .nearest("embedding", &Float32Array::from(QUERY.to_vec()), 9)
            .unwrap()
            .distance_metric(distance)
            .nprobes(partitions as usize);
        assert_scores(
            &[scanner.try_into_batch().await.unwrap()],
            "_distance",
            &distances,
        );
        let bm25 = exact_bm25(&DOCUMENTS, "quartz");
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap();
        scanner
            .full_text_search(
                FullTextSearchQuery::new("quartz".into())
                    .with_column("caption".into())
                    .unwrap(),
            )
            .unwrap();
        assert_scores(&[scanner.try_into_batch().await.unwrap()], "_score", &bm25);

        let catalog = Arc::new(LakeSearchCatalog::default());
        catalog.register("items", pinned.into()).unwrap();
        let vector = vector_search_function(Arc::clone(&catalog));
        let hybrid = hybrid_search_function(catalog);
        let query = serde_json::to_string(&QUERY).unwrap();
        let rows = search_rows(
            vector.as_ref(),
            &[lit("items"), lit("embedding"), lit(query.clone()), lit(4)],
            &["id", "_score"],
        )
        .await;
        assert_scores(&rows, "_score", &exact_rrf(4, &[(&distances, 1.0)]));
        let rows = search_rows(
            hybrid.as_ref(),
            &[
                lit("items"),
                lit("embedding"),
                lit(query),
                lit("caption"),
                lit("quartz"),
                lit(4),
                lit(60),
                lit(1.0),
                lit(2.0),
            ],
            &["id", "_score"],
        )
        .await;
        assert_scores(
            &rows,
            "_score",
            &exact_rrf(4, &[(&distances, 1.0), (&bm25, 2.0)]),
        );

        let duplicate = build_lance_fts_index(uri, "caption", Some("vectors"), &stores)
            .await
            .unwrap_err();
        assert!(
            duplicate.to_string().contains("already exists"),
            "{duplicate}"
        );
        assert_eq!(base.latest_version_id().await.unwrap(), text_version);
    }
}

async fn assert_stored_vector_keys(
    dataset: &Dataset,
    base: &Table,
    num_partitions: u32,
    stable_ids: bool,
) {
    let indices = dataset.load_indices().await.unwrap();
    let meta = indices
        .iter()
        .find(|index| index.name == "vectors")
        .unwrap();
    assert_eq!(meta.dataset_version, base.version_id());
    assert_eq!(
        meta.fragment_bitmap.as_ref().unwrap(),
        base.fragment_bitmap().as_ref()
    );
    let persisted = dataset
        .open_vector_index_from_metadata("embedding", meta, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        persisted.ivf_model().num_partitions(),
        num_partitions as usize
    );
    let mut keys = Vec::new();
    for partition in 0..num_partitions as usize {
        let mut stream = persisted
            .partition_reader(partition, false, &NoOpMetricsCollector)
            .await
            .unwrap();
        while let Some(batch) = stream.try_next().await.unwrap() {
            keys.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
        }
    }
    keys.sort_unstable();
    let expected = LIVE_VECTORS.map(|(id, _)| {
        let pos = u32::try_from(id - 10).unwrap();
        if stable_ids {
            u64::from(pos)
        } else {
            let id = u32::try_from(base.fragments()[(pos / 3) as usize].id).unwrap();
            u64::from(RowAddress::new_from_parts(id, pos % 3))
        }
    });
    assert_eq!(keys, expected);
}

#[tokio::test]
async fn invalid_builds_leave_the_dataset_at_its_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base = write(uri, fixture_rows(false), false).await;
    let runtime = ObjectStoreParams::default();
    let options = LanceVectorIndexOptions {
        num_partitions: 1,
        distance: DistanceType::L2,
        name: None,
    };
    for (column, options, message) in [
        ("missing", options, "does not exist"),
        ("id", options, "must be FixedSizeList<Float32>"),
        (
            "embedding",
            LanceVectorIndexOptions {
                num_partitions: 0,
                ..options
            },
            "greater than zero",
        ),
        (
            "embedding",
            LanceVectorIndexOptions {
                num_partitions: 8,
                ..options
            },
            "exceeds the 6 valid live vectors",
        ),
        (
            "embedding",
            LanceVectorIndexOptions {
                distance: DistanceType::Hamming,
                ..options
            },
            "Unsupported Lance IVF distance",
        ),
        (
            "embedding",
            LanceVectorIndexOptions {
                name: Some(" "),
                ..options
            },
            "Invalid Lance index name",
        ),
    ] {
        let error = build_lance_vector_index(uri, column, options, &runtime)
            .await
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    let error = build_lance_fts_index(uri, "id", None, &runtime)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("must be Utf8 or LargeUtf8"),
        "{error}"
    );
    assert_eq!(base.latest_version_id().await.unwrap(), base.version_id());

    for (rows, format, vector_error, text_error) in [
        (
            fixture_rows(false).slice(0, 0),
            LanceFileVersion::V2_2,
            "empty table",
            "empty table",
        ),
        (
            fixture_rows(false).slice(8, 1),
            LanceFileVersion::V2_2,
            "no valid live vectors",
            "no non-null live documents",
        ),
        (
            fixture_rows(false).slice(0, 1),
            LanceFileVersion::Legacy,
            "requires V2 storage",
            "requires V2 storage",
        ),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let base = InsertBuilder::new(uri)
            .with_params(&WriteParams::with_storage_version(format))
            .execute(vec![rows])
            .await
            .unwrap();
        let vector = build_lance_vector_index(uri, "embedding", options, &runtime)
            .await
            .unwrap_err();
        let text = build_lance_fts_index(uri, "caption", None, &runtime)
            .await
            .unwrap_err();
        assert!(vector.to_string().contains(vector_error), "{vector}");
        assert!(text.to_string().contains(text_error), "{text}");
        assert_eq!(base.latest_version_id().await.unwrap(), base.version_id());
    }
}

fn fixture_rows(large_text: bool) -> RecordBatch {
    let vectors = (10..19).map(|id| match id {
        11 => Some([Some(3.), Some(2.)]),
        16 => Some([None, Some(1.)]),
        _ => LIVE_VECTORS
            .iter()
            .find(|(key, _)| *key == id)
            .map(|(_, vector)| vector.map(Some)),
    });
    let vectors: ArrayRef =
        Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, 2),
        );
    let texts = (10..19)
        .map(|id| match id {
            11 => Some("quartz quartz quartz quartz"),
            _ => DOCUMENTS
                .iter()
                .find(|(key, _)| *key == id)
                .map(|(_, text)| *text),
        })
        .collect::<Vec<_>>();
    let text: ArrayRef = if large_text {
        Arc::new(LargeStringArray::from(texts))
    } else {
        Arc::new(StringArray::from(texts))
    };
    RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(10..19)) as _),
        ("embedding", vectors),
        ("caption", text),
    ])
    .unwrap()
}

async fn write(uri: &str, batch: RecordBatch, enable_stable_row_ids: bool) -> Table {
    InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 3,
            enable_stable_row_ids,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap()
}
