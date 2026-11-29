// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use arrow::array::{Array, FixedSizeListArray, RecordBatch, StringArray};
use arrow::compute::concat_batches;
use arrow::datatypes::Float32Type;
use datafusion_ai::MediaRefType;
use datafusion_catalog::{Session, TableProvider};
use datafusion_expr::lit;
use datafusion_lake::backfill::{
    BackfillTarget, finalize_backfill, prepare_backfill, write_backfill_unit,
};
use datafusion_lake::dist::{
    LakeRuntimeConfig, bind_split, decode_split, encode_scan, encode_splits, rebuild_scan,
};
use datafusion_lake::index_build::{
    LanceVectorIndexOptions, build_lance_fts_index, build_lance_vector_index,
};
use datafusion_lake::{
    LakeObjectStores, LakeSearchCatalog, LakeTableOptions, LanceReadOnlyTable,
    hybrid_search_function, vector_search_function,
};
use datafusion_physical_plan::collect;
use futures::stream;
use lance::dataset::transaction::{Operation, Transaction};
use lance_file::version::ConcreteFileVersion;
use lance_linalg::distance::DistanceType;
use lance_table_runtime::{CommitBuilder, Table};
use lance_testing::datafusion::TestSession;
use object_store::{ObjectStore, PutMode, memory::InMemory};
use tokio::sync::Barrier;
use tokio::time::timeout;

#[path = "support/s3.rs"]
mod s3;
#[path = "support/search.rs"]
mod search;

use s3::{
    IDS, IndexReservationProbe, ManifestProbe, ObservedStore, URI, bound_stores,
    file_config, ids, is_blob, next_manifest, object_states, sort_by_id, worker_context,
    write_fixture,
};
use search::{
    assert_scores, exact_bm25, exact_distances, exact_rrf, required, search_rows,
};

const DELETED_OFFSETS: [&[u32]; 3] = [&[1], &[0, 2], &[]];
const VISIBLE_IDS: [&[i32]; 3] = [&[42, 81], &[9], &[30]];
const VECTORS: [(i32, [f32; 3]); 3] =
    [(42, [2., 1., 1.]), (81, [4., 5., 8.]), (9, [0., 1., 1.])];
const DOCUMENTS: [(i32, &str); 3] = [
    (42, "quartz quartz basalt"),
    (9, "basalt shale slate"),
    (30, "quartz clay slate"),
];
const VECTOR_OPTIONS: LanceVectorIndexOptions<'static> = LanceVectorIndexOptions {
    num_partitions: 1,
    distance: DistanceType::L2,
    name: None,
};

#[tokio::test]
async fn s3_replay_backfills_and_searches_without_reading_blob_payload() {
    let inner = Arc::new(InMemory::new());
    let source = write_fixture(Arc::clone(&inner)).await;
    let baseline = delete_rows(&source).await;
    assert_eq!(baseline.version_id(), source.version_id() + 1);
    assert_eq!(baseline.count_fragments(), VISIBLE_IDS.len());
    assert_eq!(
        baseline.manifest().data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_2,
    );
    let original_data = object_states(&inner, &baseline.data_dir()).await;
    let original_dvs = object_states(&inner, &baseline.deletions_dir()).await;
    assert_eq!(original_dvs.len(), 2);
    assert_eq!(
        original_data.keys().filter(|path| is_blob(path)).count(),
        IDS.len()
    );
    assert_eq!(
        original_data
            .keys()
            .filter(|path| path.extension() == Some("lance"))
            .count(),
        VISIBLE_IDS.len(),
    );

    let observed = Arc::new(ObservedStore {
        inner: Arc::clone(&inner),
        ..Default::default()
    });
    let coordinator_stores = bound_stores(observed.clone());
    let worker_stores = bound_stores(observed.clone());
    let coordinator = TestSession::default();
    let source = LanceReadOnlyTable::open_with_stores(
        URI,
        Some(baseline.version_id()),
        &LakeTableOptions::default(),
        &coordinator_stores,
    )
    .await
    .unwrap();
    let scan = source.scan(&coordinator, None, &[], None).await.unwrap();
    let config = file_config(scan.as_ref());
    let template = encode_scan(config).unwrap().unwrap();
    let splits = encode_splits(config).unwrap();
    assert_eq!(splits.len(), VISIBLE_IDS.len());
    let schema = scan.schema();
    schema
        .field_with_name("payload")
        .unwrap()
        .try_extension_type::<MediaRefType>()
        .unwrap();
    let expected = sort_by_id(
        &concat_batches(
            &schema,
            &collect(scan, coordinator.task_ctx()).await.unwrap(),
        )
        .unwrap(),
    );
    observed.assert_no_blob_reads();

    let worker = TestSession::new(worker_context(
        LakeRuntimeConfig::default().with_object_stores(worker_stores.clone()),
    ));
    assert_ne!(worker.session_id(), coordinator.session_id());
    let ctx = worker.task_ctx();
    let reads_before_rebuild = observed.read_ops.load(Ordering::Relaxed);
    let rebuilt = rebuild_scan(&template, schema.clone(), &ctx).unwrap();
    let config = file_config(rebuilt.as_ref());
    assert!(config.file_groups.is_empty());
    let plans = splits
        .iter()
        .map(|bytes| bind_split(config, decode_split(bytes).unwrap()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        observed.read_ops.load(Ordering::Relaxed),
        reads_before_rebuild
    );
    let mut outputs = Vec::new();
    for (plan, visible_ids) in plans.into_iter().zip(VISIBLE_IDS) {
        let batches = collect(plan, Arc::clone(&ctx)).await.unwrap();
        let rows = concat_batches(&schema, &batches).unwrap();
        assert_eq!(ids(&rows).values().as_ref(), visible_ids);
        outputs.push(rows);
    }
    let replayed = sort_by_id(&concat_batches(&schema, &outputs).unwrap());
    assert_eq!(replayed, expected);
    observed.assert_no_blob_reads();

    let physical = outputs.iter().zip(DELETED_OFFSETS).map(|(rows, deleted)| {
        let mut visible = ids(rows).values().iter().copied();
        let physical = (0..(rows.num_rows() + deleted.len()) as u32)
            .map(|offset| {
                if deleted.contains(&offset) {
                    None
                } else {
                    Some(visible.next().unwrap())
                }
            })
            .collect::<Vec<_>>();
        assert!(visible.next().is_none());
        physical
    });
    let backfilled =
        attach_features(&baseline, &coordinator_stores, &worker_stores, physical).await;
    observed.assert_no_blob_reads();
    let data_after_backfill = object_states(&inner, &baseline.data_dir()).await;
    assert_eq!(
        data_after_backfill.len(),
        original_data.len() + VISIBLE_IDS.len()
    );
    for (path, original) in original_data {
        assert_eq!(
            data_after_backfill[&path], original,
            "changed source object {path}"
        );
    }

    let vector_version =
        build_lance_vector_index(URI, "embedding", VECTOR_OPTIONS, &coordinator_stores)
            .await
            .unwrap();
    assert_eq!(vector_version, backfilled.version_id() + 1);
    let text_version = build_lance_fts_index(URI, "caption", None, &coordinator_stores)
        .await
        .unwrap();
    assert_eq!(text_version, vector_version + 1);
    for version in [vector_version, text_version] {
        let transaction = baseline
            .read_transaction_by_version(version)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(transaction.read_version, version - 1);
        let Operation::CreateIndex {
            new_indices,
            removed_indices,
        } = transaction.operation
        else {
            panic!("version {version} did not publish indexes");
        };
        assert_eq!(new_indices.len(), 1);
        assert!(removed_indices.is_empty());
        assert_eq!(
            new_indices[0].fragment_bitmap.as_ref().unwrap(),
            baseline.fragment_bitmap().as_ref(),
        );
    }
    assert_eq!(
        baseline
            .checkout_version(text_version)
            .await
            .unwrap()
            .fragments(),
        backfilled.fragments(),
    );
    observed.assert_no_blob_reads();

    let indexed = LanceReadOnlyTable::open_with_stores(
        URI,
        None,
        &required(3),
        &coordinator_stores,
    )
    .await
    .unwrap();
    assert_eq!(indexed.dataset_version(), text_version);
    let catalog = Arc::new(LakeSearchCatalog::default());
    catalog.register("items", indexed.into()).unwrap();
    let query = [0., 1., 1.];
    let distances = exact_distances(&VECTORS, query, DistanceType::L2);
    let bm25 = exact_bm25(&DOCUMENTS, "quartz");
    let query = serde_json::to_string(&query).unwrap();
    let vector = vector_search_function(Arc::clone(&catalog));
    let hybrid = hybrid_search_function(catalog);
    let columns = ["id", "payload", "_score"];
    let results = search_rows(
        vector.as_ref(),
        &[lit("items"), lit("embedding"), lit(query.clone()), lit(3)],
        &columns,
    )
    .await;
    assert_scores(&results, "_score", &exact_rrf(3, &[(&distances, 1.0)]));
    let results = search_rows(
        hybrid.as_ref(),
        &[
            lit("items"),
            lit("embedding"),
            lit(query),
            lit("caption"),
            lit("quartz"),
            lit(3),
            lit(60),
            lit(1.0),
            lit(1.5),
        ],
        &columns,
    )
    .await;
    assert_scores(
        &results,
        "_score",
        &exact_rrf(3, &[(&distances, 1.0), (&bm25, 1.5)]),
    );
    for result in &results {
        result
            .schema()
            .field(1)
            .try_extension_type::<MediaRefType>()
            .unwrap();
        assert_eq!(result["payload"].null_count(), 0);
    }
    observed.assert_no_blob_reads();
    assert_eq!(
        object_states(&inner, &baseline.data_dir()).await,
        data_after_backfill
    );
    assert_eq!(
        object_states(&inner, &baseline.deletions_dir()).await,
        original_dvs
    );
}

#[tokio::test]
async fn stale_index_build_leaves_only_orphan_files() {
    let (inner, baseline) = indexed_columns_fixture().await;
    let observed = Arc::new(ObservedStore {
        inner: Arc::clone(&inner),
        index_reservation: Some(IndexReservationProbe {
            prefix: baseline.indices_dir(),
            ..Default::default()
        }),
        ..Default::default()
    });
    let stores = bound_stores(observed.clone());
    let probe = observed.index_reservation.as_ref().unwrap();
    let advance = async {
        probe.reached.notified().await;
        let version = delete_rows(&baseline).await.version_id();
        probe.resume.notify_one();
        version
    };
    let (failed, version) = Box::pin(timeout(Duration::from_secs(30), async {
        tokio::join!(
            build_lance_fts_index(URI, "caption", None, &stores),
            advance
        )
    }))
    .await
    .unwrap();
    let failed = failed.unwrap_err();
    assert!(failed.to_string().contains("is stale"), "{failed}");
    assert_eq!(version, baseline.version_id() + 1);
    assert_eq!(baseline.latest_version_id().await.unwrap(), version);
    let latest = baseline.checkout_version(version).await.unwrap();
    assert!(latest.load_index_metadata().await.unwrap().is_empty());
    assert!(object_states(&inner, &baseline.indices_dir()).await.len() > 1);
}

#[tokio::test]
async fn same_baseline_competing_builds_publish_one_index() {
    let (inner, baseline) = indexed_columns_fixture().await;
    let observed = Arc::new(ObservedStore {
        inner: Arc::clone(&inner),
        manifest: Some(ManifestProbe {
            path: next_manifest(&baseline),
            barrier: Some(Barrier::new(2)),
            ..Default::default()
        }),
        ..Default::default()
    });
    let stores = bound_stores(observed.clone());
    let (vector, text) = Box::pin(timeout(Duration::from_secs(30), async {
        tokio::join!(
            build_lance_vector_index(URI, "embedding", VECTOR_OPTIONS, &stores),
            build_lance_fts_index(URI, "caption", None, &stores),
        )
    }))
    .await
    .unwrap();
    let (version, failed, winner) = match (vector, text) {
        (Ok(version), Err(error)) => (version, error, "embedding_ivf_flat"),
        (Err(error), Ok(version)) => (version, error, "caption_fts"),
        results => {
            panic!("expected one commit from the shared baseline, got {results:?}")
        }
    };
    assert_eq!(version, baseline.version_id() + 1);
    assert_eq!(baseline.latest_version_id().await.unwrap(), version);
    assert!(failed.to_string().contains("is stale"), "{failed}");
    let latest = baseline.checkout_version(version).await.unwrap();
    let indices = latest.load_index_metadata().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].name, winner);
    let mut writes = observed
        .manifest
        .as_ref()
        .unwrap()
        .writes
        .lock()
        .unwrap()
        .clone();
    writes.sort_by_key(|&(_, success)| success);
    assert_eq!(writes, [(PutMode::Create, false), (PutMode::Create, true)]);
    let listed = inner
        .list_with_delimiter(Some(&baseline.indices_dir()))
        .await
        .unwrap();
    assert_eq!(listed.common_prefixes.len(), 2);
}

async fn indexed_columns_fixture() -> (Arc<InMemory>, Table) {
    let inner = Arc::new(InMemory::new());
    let baseline = write_fixture(Arc::clone(&inner)).await;
    let stores = bound_stores(inner.clone());
    let physical = IDS
        .chunks(3)
        .map(|ids| ids.iter().copied().map(Some).collect());
    let backfilled = attach_features(&baseline, &stores, &stores, physical).await;
    (inner, backfilled)
}

async fn attach_features(
    baseline: &Table,
    coordinator: &LakeObjectStores,
    worker: &LakeObjectStores,
    fragments: impl IntoIterator<Item = Vec<Option<i32>>>,
) -> Table {
    let (plan, units) = prepare_backfill(
        BackfillTarget::Lance(URI),
        &features(&[]).schema(),
        coordinator,
    )
    .await
    .unwrap();
    assert_eq!(plan.dataset_version(), baseline.version_id());
    let mut receipts = Vec::new();
    for (unit, rows) in units.iter().zip(fragments) {
        assert_eq!(unit.row_count, rows.len() as u64);
        let batch = features(&rows);
        let receipt =
            write_backfill_unit(&plan, unit, "winner", stream::iter([Ok(batch)]), worker)
                .await
                .unwrap();
        receipts.push(receipt);
    }
    assert_eq!(receipts.len(), units.len());
    let version = finalize_backfill(&plan, &receipts, coordinator)
        .await
        .unwrap();
    assert_eq!(version, baseline.version_id() + 1);
    baseline.checkout_version(version).await.unwrap()
}

fn features(rows: &[Option<i32>]) -> RecordBatch {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        rows.iter().map(|id| {
            VECTORS
                .iter()
                .find(|(key, _)| Some(*key) == *id)
                .map(|(_, vector)| vector.map(Some))
        }),
        3,
    );
    let captions = StringArray::from_iter(rows.iter().map(|id| {
        DOCUMENTS
            .iter()
            .find(|(key, _)| Some(*key) == *id)
            .map(|(_, text)| *text)
    }));
    RecordBatch::try_from_iter_with_nullable([
        ("embedding", Arc::new(vectors) as _, true),
        ("caption", Arc::new(captions) as _, true),
    ])
    .unwrap()
}

async fn delete_rows(source: &Table) -> Table {
    let mut updated_fragments = Vec::new();
    for (fragment, offsets) in source.get_fragments().into_iter().zip(DELETED_OFFSETS) {
        if !offsets.is_empty() {
            let deleted = fragment
                .extend_deletions(offsets.iter().copied())
                .await
                .unwrap()
                .unwrap();
            updated_fragments.push(deleted.into());
        }
    }
    CommitBuilder::new(source)
        .execute(Transaction::new(
            source.version_id(),
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids: vec![],
                predicate: "id IN (7, 15, 61)".into(),
            },
            None,
        ))
        .await
        .unwrap()
}
