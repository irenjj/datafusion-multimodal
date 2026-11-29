// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use arrow::array::cast::AsArray;
use arrow::array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, LargeBinaryArray, RecordBatch,
    StringArray, StructArray,
};
use arrow::datatypes::{
    DataType, Field, Int32Type, Int64Type, Schema, SchemaRef, UInt64Type,
};
use datafusion_ai::{MediaRef, MediaRefType, MediaResolver};
use datafusion_catalog::{Session, TableProvider};
use datafusion_lake::backfill::{
    PaimonBackfillPlan, PaimonBackfillReceipt, PaimonBackfillUnit,
    finalize_paimon_backfill, prepare_paimon_backfill, write_paimon_backfill_unit,
};
use datafusion_lake::{LakeMediaResolver, LakeTableOptions, PaimonReadOnlyTable};
use datafusion_physical_plan::collect;
use futures::{TryStreamExt, stream};
use lance_io::object_store::ObjectStoreParams;
use lance_testing::datafusion::TestSession;
use paimon::catalog::Identifier;
use paimon::spec::{
    BlobType, DataType as PaimonType, FileKind, IntType, Manifest, ManifestList,
    ROW_ID_FIELD_NAME, Schema as PaimonSchema, Snapshot,
};
use paimon::{Catalog, CatalogOptions, FileSystemCatalog, Options, Table};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

#[tokio::test]
async fn paimon_backfill_publishes_only_winners_and_preserves_physical_rows() {
    let (_directory, catalog, table) = fixture().await;
    let manager = table.snapshot_manager();
    let baseline = manager.get_latest_snapshot().await.unwrap().unwrap();
    let before = file_digests(&table).await;
    let originals = referenced_files(&table, &baseline).await;
    assert_eq!(
        originals
            .iter()
            .filter(|name| Path::new(name).extension().is_some_and(|ext| ext == "blob"))
            .count(),
        2
    );
    assert_eq!(
        originals
            .iter()
            .filter(|name| name.ends_with(".parquet"))
            .count(),
        2
    );
    let options = LakeTableOptions::default();
    let original = PaimonReadOnlyTable::open_path(table.location(), None, &options)
        .await
        .unwrap();
    let original_rows = scan_by_id(&original).await;

    let (plan, units) = prepare_paimon_backfill(&table, &columns()).await.unwrap();
    assert_eq!(plan.snapshot_id(), baseline.id());
    assert_eq!(
        units
            .iter()
            .map(|unit| (unit.first_row_id(), unit.row_count()))
            .collect::<Vec<_>>(),
        [(0, 2), (2, 4)]
    );
    assert_eq!(file_digests(&table).await, before);

    let worker_a = catalog.get_table(table.identifier()).await.unwrap();
    let worker_b = catalog.get_table(table.identifier()).await.unwrap();
    let (loser, first, second) = tokio::join!(
        stage(&worker_a, &plan, &units[0], "attempt-0", "loser"),
        stage(&worker_a, &plan, &units[0], "attempt-1", "winner"),
        stage(&worker_b, &plan, &units[1], "attempt-0", "winner"),
    );
    let mut winners = [first, second];
    let selected = candidate_names(&winners);
    let rejected = candidate_names(std::slice::from_ref(&loser));
    assert!(!rejected.is_empty());
    assert!(selected.is_disjoint(&rejected));
    let staged = file_digests(&table).await;
    let additions = staged
        .keys()
        .filter(|path| !before.contains_key(*path))
        .map(|path| file_name(path).to_owned())
        .collect::<BTreeSet<_>>();
    assert_eq!(additions, selected.union(&rejected).cloned().collect());
    assert!(additions.iter().all(|name| name.ends_with(".parquet")));
    for (path, digest) in &before {
        assert_eq!(staged.get(path), Some(digest), "{path}");
    }

    let duplicate = [winners[0].clone(), loser.clone()];
    for invalid in [&winners[..1], &duplicate[..]] {
        let error = finalize_paimon_backfill(&table, &plan, invalid)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("exactly once"), "{error}");
    }
    assert_eq!(file_digests(&table).await, staged);

    let published = finalize_paimon_backfill(&table, &round_trip(&plan), &winners)
        .await
        .unwrap();
    assert_eq!(published, baseline.id() + 1);
    let snapshot = manager.get_snapshot(published).await.unwrap();
    assert_eq!(snapshot.schema_id(), baseline.schema_id() + 1);
    assert_eq!(snapshot.next_row_id(), baseline.next_row_id());
    let referenced = referenced_files(&table, &snapshot).await;
    assert_eq!(referenced, originals.union(&selected).cloned().collect());
    assert!(referenced.is_disjoint(&rejected));

    let after = file_digests(&table).await;
    for (path, digest) in &staged {
        let name = file_name(path);
        if originals.contains(name) || additions.contains(name) {
            assert_eq!(after.get(path), Some(digest), "{path}");
        }
    }
    let reloaded = catalog.get_table(table.identifier()).await.unwrap();
    let other_winners = [loser, winners[1].clone()];
    let error = finalize_paimon_backfill(&reloaded, &plan, &other_winners)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("Stale backfill"), "{error}");
    winners.reverse();
    assert_eq!(
        finalize_paimon_backfill(&reloaded, &round_trip(&plan), &winners)
            .await
            .unwrap(),
        published
    );
    assert_eq!(file_digests(&table).await, after);

    let updated = PaimonReadOnlyTable::open_path(table.location(), None, &options)
        .await
        .unwrap();
    assert_eq!(updated.snapshot_id(), published);
    updated
        .schema()
        .field_with_name("payload")
        .unwrap()
        .try_extension_type::<MediaRefType>()
        .unwrap();
    let updated_rows = scan_by_id(&updated).await;
    assert_eq!(original_rows.len(), 6);
    assert_eq!(updated_rows.len(), 6);
    let row_ids = read_row_ids(&reloaded, &snapshot).await;
    assert_eq!(
        row_ids,
        (0..6).map(|row_id| (row_id, old_id(row_id))).collect()
    );
    let resolver = LakeMediaResolver::default();
    for (row_id, id) in row_ids {
        let row = &updated_rows[&id];
        assert_eq!(
            row["payload"].to_data(),
            original_rows[&id]["payload"].to_data()
        );
        let reference = row["payload"].as_struct();
        let payload = resolver
            .resolve(
                &MediaRef {
                    uri: reference.column(0).as_string::<i32>().value(0).to_owned(),
                    byte_offset: Some(
                        reference.column(1).as_primitive::<UInt64Type>().value(0),
                    ),
                    byte_len: Some(
                        reference.column(2).as_primitive::<UInt64Type>().value(0),
                    ),
                    etag: None,
                    mime: None,
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(payload.bytes.as_ref(), blob_value(row_id).as_bytes());
        let expected =
            features(plan.input_schema().unwrap(), row_id..row_id + 1, "winner");
        for (field, values) in expected.schema().fields().iter().zip(expected.columns()) {
            assert_eq!(
                row[field.name().as_str()].to_data(),
                values.to_data(),
                "row ID {row_id}, field {}",
                field.name()
            );
        }
    }
    let old =
        PaimonReadOnlyTable::open_path(table.location(), Some(baseline.id()), &options)
            .await
            .unwrap();
    assert_eq!(old.schema(), original.schema());
    assert_eq!(scan_by_id(&old).await, original_rows);
}

#[tokio::test]
async fn paimon_backfill_rejects_a_stale_baseline_without_changing_the_table() {
    let (_directory, catalog, table) = fixture().await;
    let (plan, units) = prepare_paimon_backfill(&table, &columns()).await.unwrap();
    let winners = [
        stage(&table, &plan, &units[0], "attempt-0", "winner").await,
        stage(&table, &plan, &units[1], "attempt-0", "winner").await,
    ];
    append(&table, 6..8).await;
    let manager = table.snapshot_manager();
    let appended = manager.get_latest_snapshot().await.unwrap().unwrap();
    assert_eq!(appended.id(), plan.snapshot_id() + 1);
    let before = file_digests(&table).await;
    let error = finalize_paimon_backfill(&table, &plan, &winners)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("Stale backfill"), "{error}");
    assert_eq!(file_digests(&table).await, before);
    let current = catalog.get_table(table.identifier()).await.unwrap();
    assert_eq!(current.schema().id(), table.schema().id());
    assert_eq!(
        manager.get_latest_snapshot_id().await.unwrap(),
        Some(appended.id())
    );
    assert_eq!(
        read_row_ids(&current, &appended).await,
        (0..8).map(|row_id| (row_id, old_id(row_id))).collect()
    );
}

#[tokio::test]
async fn paimon_backfill_rejects_bad_columns_and_worker_batches() {
    let (_directory, _catalog, table) = fixture().await;
    let before = file_digests(&table).await;
    for (fields, expected) in [
        (
            vec![Field::new("id", DataType::Utf8, true)],
            "already exists",
        ),
        (
            vec![Field::new("tag", DataType::Utf8, true); 2],
            "duplicate",
        ),
    ] {
        let error = prepare_paimon_backfill(&table, &Schema::new(fields))
            .await
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    let (plan, units) = prepare_paimon_backfill(&table, &columns()).await.unwrap();
    assert_eq!(file_digests(&table).await, before);
    let unit = &units[0];
    let batch = features(plan.input_schema().unwrap(), 0..2, "winner");
    let wrong_schema = features(Arc::new(columns()), 0..2, "winner");
    let runtime = ObjectStoreParams::default();
    for (batches, expected) in [
        (vec![batch.slice(0, 1)], "expected 2 rows"),
        (
            vec![batch.clone(), batch.slice(0, 1)],
            "exceeds the unit row count",
        ),
        (vec![wrong_schema], "schema must exactly match"),
    ] {
        let error = write_paimon_backfill_unit(
            &table,
            &plan,
            unit,
            "invalid",
            stream::iter(batches.into_iter().map(Ok)),
            &runtime,
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    let after = file_digests(&table).await;
    assert!(
        after
            .keys()
            .filter(|path| !before.contains_key(*path))
            .all(|path| path.ends_with(".parquet"))
    );
    for (path, digest) in before {
        assert_eq!(after.get(&path), Some(&digest), "{path}");
    }
}

async fn fixture() -> (TempDir, FileSystemCatalog, Table) {
    let directory = tempfile::tempdir().unwrap();
    let mut options = Options::new();
    options.set(
        CatalogOptions::WAREHOUSE,
        directory.path().to_str().unwrap(),
    );
    let catalog = FileSystemCatalog::new(options).unwrap();
    catalog
        .create_database("test", false, HashMap::new())
        .await
        .unwrap();
    let identifier = Identifier::new("test", "features");
    let schema = PaimonSchema::builder()
        .column("id", PaimonType::Int(IntType::new()))
        .column("payload", PaimonType::Blob(BlobType::new()))
        .option("file.format", "parquet")
        .option("row-tracking.enabled", "true")
        .option("data-evolution.enabled", "true")
        .build()
        .unwrap();
    catalog
        .create_table(&identifier, schema, false)
        .await
        .unwrap();
    let table = catalog.get_table(&identifier).await.unwrap();
    for rows in [0..2, 2..6] {
        append(&table, rows).await;
    }
    (directory, catalog, table)
}

fn old_id(row_id: i64) -> i32 {
    100 - i32::try_from(row_id).unwrap()
}

fn blob_value(row_id: i64) -> String {
    format!("blob-for-row-{row_id}")
}

async fn append(table: &Table, rows: Range<i64>) {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::LargeBinary, true),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(rows.clone().map(old_id))),
            Arc::new(LargeBinaryArray::from_iter_values(rows.map(blob_value))),
        ],
    )
    .unwrap();
    let table =
        table.copy_with_options(HashMap::from([("write-only".into(), "true".into())]));
    let builder = table.new_write_builder();
    let mut writer = builder.new_write().unwrap();
    Box::pin(writer.write_arrow_batch(&batch)).await.unwrap();
    let prepared = writer.prepare_commit().await.unwrap();
    Box::pin(builder.new_commit().commit(prepared))
        .await
        .unwrap();
}

fn columns() -> Schema {
    Schema::new(vec![
        Field::new_fixed_size_list(
            "embedding",
            Field::new("item", DataType::Float32, true),
            2,
            true,
        ),
        Field::new_struct(
            "detail",
            vec![
                Field::new("score", DataType::Float32, true),
                Field::new("label", DataType::Utf8, true),
            ],
            true,
        ),
        Field::new("tag", DataType::Utf8, true),
    ])
}

fn features(schema: SchemaRef, rows: Range<i64>, tag: &str) -> RecordBatch {
    let DataType::FixedSizeList(item, dimension) = schema.field(0).data_type() else {
        panic!("expected a vector");
    };
    let DataType::Struct(detail) = schema.field(1).data_type() else {
        panic!("expected a detail struct");
    };
    let bias = if tag == "winner" { 0.0 } else { 100.0 };
    let scores = Arc::new(Float32Array::from_iter_values(
        rows.clone()
            .map(|row| f32::from(i16::try_from(row).unwrap()) + bias),
    ));
    let vector = FixedSizeListArray::new(
        Arc::clone(item),
        *dimension,
        Arc::new(Float32Array::from_iter_values(
            scores
                .values()
                .iter()
                .flat_map(|&score| [score, score + 0.5]),
        )),
        None,
    );
    let detail = StructArray::new(
        detail.clone(),
        vec![
            scores,
            Arc::new(StringArray::from_iter_values(
                rows.clone().map(|row| format!("detail:{tag}:{row}")),
            )),
        ],
        None,
    );
    let tags = StringArray::from_iter_values(rows.map(|row| format!("{tag}:{row}")));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(vector), Arc::new(detail), Arc::new(tags)],
    )
    .unwrap()
}

async fn stage(
    table: &Table,
    plan: &PaimonBackfillPlan,
    unit: &PaimonBackfillUnit,
    attempt: &str,
    tag: &str,
) -> PaimonBackfillReceipt {
    let plan: PaimonBackfillPlan = round_trip(plan);
    let unit: PaimonBackfillUnit = round_trip(unit);
    let start = unit.first_row_id();
    let batch = features(
        plan.input_schema().unwrap(),
        start..start + unit.row_count(),
        tag,
    );
    let batches = [batch.slice(0, 1), batch.slice(1, batch.num_rows() - 1)];
    let receipt = write_paimon_backfill_unit(
        table,
        &plan,
        &unit,
        attempt,
        stream::iter(batches.into_iter().map(Ok)),
        &ObjectStoreParams::default(),
    )
    .await
    .unwrap();
    let receipt =
        PaimonBackfillReceipt::from_json_bytes(&receipt.to_json_bytes().unwrap())
            .unwrap();
    assert_eq!(receipt.unit(), unit);
    assert_eq!(receipt.attempt_id(), attempt);
    receipt
}

fn round_trip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    serde_json::from_slice(&serde_json::to_vec(value).unwrap()).unwrap()
}

fn candidate_names(receipts: &[PaimonBackfillReceipt]) -> BTreeSet<String> {
    receipts
        .iter()
        .flat_map(|receipt| receipt.files())
        .map(|file| file.file_name.clone())
        .collect()
}

async fn referenced_files(table: &Table, snapshot: &Snapshot) -> BTreeSet<String> {
    let io = table.file_io();
    let manager = table.snapshot_manager();
    let mut files = BTreeSet::new();
    for list in [
        snapshot.base_manifest_list(),
        snapshot.delta_manifest_list(),
    ] {
        for manifest in ManifestList::read(io, &manager.manifest_path(list))
            .await
            .unwrap()
        {
            for entry in Manifest::read(io, &manager.manifest_path(manifest.file_name()))
                .await
                .unwrap()
            {
                assert_eq!(entry.kind(), &FileKind::Add);
                files.insert(entry.file().file_name.clone());
            }
        }
    }
    files
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap()
}

async fn file_digests(table: &Table) -> BTreeMap<String, (u64, [u8; 32])> {
    let io = table.file_io();
    let mut result = BTreeMap::new();
    for file in io.list_status_recursive(table.location()).await.unwrap() {
        if !file.is_dir {
            let content = io.new_input(&file.path).unwrap().read().await.unwrap();
            assert_eq!(u64::try_from(content.len()).unwrap(), file.size);
            result.insert(file.path, (file.size, Sha256::digest(content).into()));
        }
    }
    result
}

async fn scan_by_id(table: &PaimonReadOnlyTable) -> BTreeMap<i32, RecordBatch> {
    let session = TestSession::default();
    let plan = table.scan(&session, None, &[], None).await.unwrap();
    let mut rows = BTreeMap::new();
    for batch in collect(plan, session.task_ctx()).await.unwrap() {
        for (row, id) in batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .enumerate()
        {
            assert!(
                rows.insert(*id, batch.slice(row, 1)).is_none(),
                "duplicate id {id}"
            );
        }
    }
    rows
}

async fn read_row_ids(table: &Table, snapshot: &Snapshot) -> BTreeMap<i64, i32> {
    let table = table.copy_with_resolved_snapshot(snapshot).await.unwrap();
    let mut reader = table.new_read_builder();
    reader.with_projection(&[ROW_ID_FIELD_NAME, "id"]).unwrap();
    let plan = reader.new_scan().plan().await.unwrap();
    let batches: Vec<_> = reader
        .new_read()
        .unwrap()
        .to_arrow(plan.splits())
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut ids = BTreeMap::new();
    for batch in batches {
        let old = batch["id"].as_primitive::<Int32Type>();
        for (row, row_id) in batch[ROW_ID_FIELD_NAME]
            .as_primitive::<Int64Type>()
            .iter()
            .enumerate()
        {
            let row_id = row_id.unwrap();
            assert!(
                ids.insert(row_id, old.value(row)).is_none(),
                "duplicate physical row ID {row_id}"
            );
        }
    }
    ids
}
