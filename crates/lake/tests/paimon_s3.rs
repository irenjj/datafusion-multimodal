// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, resume_unwind};
use std::sync::Arc;

use arrow::array::cast::AsArray;
use arrow::array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, LargeBinaryArray, RecordBatch,
    StringArray, StructArray,
};
use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use arrow::datatypes::{DataType, Field, Int32Type, Schema, SchemaRef, UInt64Type};
use datafusion_ai::MediaRefType;
use datafusion_catalog::{Session, TableProvider};
use datafusion_datasource::{file_scan_config::FileScanConfig, source::DataSourceExec};
use datafusion_execution::{TaskContext, config::SessionConfig};
use datafusion_lake::backfill::{
    PaimonBackfillPlan, PaimonBackfillReceipt, PaimonBackfillUnit,
    finalize_paimon_backfill_with_storage, prepare_paimon_backfill_with_storage,
    write_paimon_backfill_unit_with_storage,
};
use datafusion_lake::dist::{
    LakeRuntimeConfig, bind_split, decode_split, encode_scan, encode_splits, rebuild_scan,
};
use datafusion_lake::paimon_storage::{PaimonStorageConfig, PaimonStorageConfigs};
use datafusion_lake::{LakeTableOptions, PaimonReadOnlyTable};
use datafusion_physical_plan::{ExecutionPlan, collect};
use futures::{FutureExt, TryStreamExt, future::try_join_all, stream};
use lance_testing::datafusion::TestSession;
use object_store::aws::AmazonS3Builder;
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use paimon::catalog::Identifier;
use paimon::io::FileIOBuilder;
use paimon::spec::{BlobType, DataType as PaimonType, IntType, Schema as PaimonSchema};
use paimon::{Catalog, CatalogOptions, FileSystemCatalog, Options, Table};
use url::Url;
use uuid::Uuid;

#[tokio::test]
async fn paimon_scan_and_split_wire_excludes_storage_config() {
    let directory = tempfile::tempdir().unwrap();
    let warehouse = directory.path().to_str().unwrap();
    let cfg = PaimonStorageConfig {
        endpoint: Some("https://sentinel-storage.invalid".into()),
        region: Some("SENTINEL_REGION".into()),
        access_key_id: "SENTINEL_ACCESS_KEY".into(),
        secret_access_key: "SENTINEL_SECRET_VALUE".into(),
        session_token: Some("SENTINEL_SESSION_TOKEN".into()),
        path_style: true,
        allow_http: true,
    };
    let native = create_table(&catalog(warehouse, &cfg)).await;
    let storage = bindings(Url::from_directory_path(warehouse).unwrap().as_str(), &cfg);
    let table = PaimonReadOnlyTable::open_path_with_storage(
        native.location(),
        None,
        &LakeTableOptions::default(),
        &storage,
    )
    .await
    .unwrap();
    let plan = table
        .scan(&TestSession::default(), None, &[], None)
        .await
        .unwrap();
    scan_wire(plan.as_ref(), &cfg);
}

#[tokio::test]
async fn paimon_s3_scan_replay_and_backfill() {
    let [
        Some(endpoint),
        Some(access_key_id),
        Some(secret_access_key),
        Some(bucket),
    ] = [
        "LAKE_S3_TEST_ENDPOINT",
        "LAKE_S3_TEST_ACCESS_KEY",
        "LAKE_S3_TEST_SECRET_KEY",
        "LAKE_S3_TEST_BUCKET",
    ]
    .map(|name| std::env::var(name).ok())
    else {
        eprintln!(
            "SKIP Paimon S3 e2e: set LAKE_S3_TEST_ENDPOINT, LAKE_S3_TEST_ACCESS_KEY, \
             LAKE_S3_TEST_SECRET_KEY, and LAKE_S3_TEST_BUCKET to run against S3"
        );
        return;
    };

    let cfg = PaimonStorageConfig {
        allow_http: Url::parse(&endpoint).unwrap().scheme() == "http",
        endpoint: Some(endpoint.clone()),
        region: Some(
            std::env::var("LAKE_S3_TEST_REGION").unwrap_or_else(|_| "us-east-1".into()),
        ),
        access_key_id,
        secret_access_key,
        session_token: std::env::var("LAKE_S3_TEST_SESSION_TOKEN").ok(),
        path_style: true,
    };
    let prefix = Path::from(format!("lake-paimon-s3-{}", Uuid::new_v4()));
    let warehouse = format!("s3://{bucket}/{prefix}");
    let catalog = catalog(&warehouse, &cfg);

    let mut builder = AmazonS3Builder::new()
        .with_bucket_name(&bucket)
        .with_endpoint(endpoint)
        .with_allow_http(cfg.allow_http)
        .with_virtual_hosted_style_request(!cfg.path_style)
        .with_region(cfg.region.as_deref().unwrap())
        .with_access_key_id(&cfg.access_key_id)
        .with_secret_access_key(&cfg.secret_access_key);
    if let Some(token) = &cfg.session_token {
        builder = builder.with_token(token);
    }
    let store = builder.build().unwrap();
    let result = Box::pin(
        AssertUnwindSafe(s3_round_trip(&catalog, &warehouse, &prefix, &cfg, &store))
            .catch_unwind(),
    )
    .await;
    if catalog.file_io().delete_dir(&warehouse).await.is_err() {
        eprintln!("Paimon S3 e2e: cleanup failed for {warehouse}");
    } else {
        println!("Paimon S3 e2e: removed fixture prefix {warehouse}");
    }
    if let Err(panic) = result {
        resume_unwind(panic);
    }
}

async fn s3_round_trip(
    catalog: &FileSystemCatalog,
    warehouse: &str,
    prefix: &Path,
    cfg: &PaimonStorageConfig,
    store: &dyn ObjectStore,
) {
    let native = create_table(catalog).await;
    let manager = native.snapshot_manager();
    let baseline = manager.get_latest_snapshot().await.unwrap().unwrap();
    let storage = bindings(warehouse, cfg);
    let options = LakeTableOptions::default();
    let table = PaimonReadOnlyTable::open_path_with_storage(
        native.location(),
        Some(baseline.id()),
        &options,
        &storage,
    )
    .await
    .unwrap();
    assert_eq!(table.snapshot_id(), baseline.id());
    table
        .schema()
        .field_with_name("payload")
        .unwrap()
        .try_extension_type::<MediaRefType>()
        .unwrap();

    let coordinator = TestSession::default();
    let local = table.scan(&coordinator, None, &[], None).await.unwrap();
    let schema = local.schema();
    let (wire, splits) = scan_wire(local.as_ref(), cfg);
    let expected = sorted(
        &schema,
        &collect(local, coordinator.task_ctx()).await.unwrap(),
    );
    assert_eq!(
        expected["id"].as_primitive::<Int32Type>().values(),
        &[95, 96, 97, 98, 99, 100]
    );

    let worker = worker(bindings(warehouse, cfg));
    let template = rebuild_scan(&wire, Arc::clone(&schema), &worker).unwrap();
    assert!(file_config(template.as_ref()).file_groups.is_empty());
    let replay = try_join_all(splits.iter().map(|split| {
        let file = decode_split(split).unwrap();
        let plan = bind_split(file_config(template.as_ref()), file).unwrap();
        collect(plan, Arc::clone(&worker))
    }))
    .await
    .unwrap()
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    assert_eq!(sorted(&schema, &replay), expected);

    let before = original_objects(store, prefix).await;
    assert_eq!(before.len(), 4);
    assert_eq!(
        before
            .keys()
            .filter(|path| path.extension() == Some("parquet"))
            .count(),
        2,
    );
    // No usable storage on this handle. Each backfill stage must bind its own FileIO.
    let unbound = Table::from_resolved_schema(
        FileIOBuilder::new("memory").build().unwrap(),
        native.identifier().clone(),
        native.location().into(),
        native.schema().clone(),
        "main",
    )
    .unwrap();
    let (plan, units) =
        prepare_paimon_backfill_with_storage(&unbound, &new_columns(), &storage)
            .await
            .unwrap();
    assert_eq!(plan.snapshot_id(), baseline.id());
    let [first, second] = units.as_slice() else {
        panic!("expected two partition work units")
    };
    assert_eq!((first.first_row_id(), first.row_count()), (0, 2));
    assert_eq!((second.first_row_id(), second.row_count()), (2, 4));

    let plan_bytes = serde_json::to_vec(&plan).unwrap();
    assert_wire_has_no_storage(&plan_bytes, cfg);
    let worker_plan = serde_json::from_slice::<PaimonBackfillPlan>(&plan_bytes).unwrap();
    let [first, second] = [first, second].map(|unit| {
        let bytes = serde_json::to_vec(unit).unwrap();
        assert_wire_has_no_storage(&bytes, cfg);
        serde_json::from_slice::<PaimonBackfillUnit>(&bytes).unwrap()
    });
    let first_storage = bindings(warehouse, cfg);
    let second_storage = bindings(warehouse, cfg);
    let (a, b) = tokio::join!(
        stage(&unbound, &worker_plan, &first, &first_storage),
        stage(&unbound, &worker_plan, &second, &second_storage),
    );
    let receipts = [a, b].map(|receipt| {
        let bytes = receipt.to_json_bytes().unwrap();
        assert_wire_has_no_storage(&bytes, cfg);
        PaimonBackfillReceipt::from_json_bytes(&bytes).unwrap()
    });
    let published =
        finalize_paimon_backfill_with_storage(&unbound, &plan, &receipts, &storage)
            .await
            .unwrap();
    assert_eq!(published, baseline.id() + 1);
    let snapshot = manager.get_snapshot(published).await.unwrap();
    assert_eq!(snapshot.schema_id(), baseline.schema_id() + 1);
    assert_eq!(snapshot.next_row_id(), baseline.next_row_id());

    let updated = PaimonReadOnlyTable::open_path_with_storage(
        native.location(),
        Some(published),
        &options,
        &storage,
    )
    .await
    .unwrap();
    let scan = updated.scan(&coordinator, None, &[], None).await.unwrap();
    let updated = sorted(
        &scan.schema(),
        &collect(scan, coordinator.task_ctx()).await.unwrap(),
    );
    assert_eq!(updated.project(&[0, 1, 2]).unwrap(), expected);
    let features = feature_batch(plan.input_schema().unwrap(), (0..6).rev());
    for (field, column) in features.schema().fields().iter().zip(features.columns()) {
        assert_eq!(updated[field.name().as_str()].to_data(), column.to_data());
    }
    let blob_objects = check_blob_bytes(store, &updated, prefix).await;
    assert_eq!(blob_objects.len(), 2);
    assert!(blob_objects.iter().all(|path| before.contains_key(path)));
    for (path, metadata) in before {
        let after = store.head(&path).await.unwrap();
        assert_eq!((after.size, after.e_tag.unwrap()), metadata, "{path}");
    }

    println!(
        "Paimon S3 e2e: replayed {} splits and {} rows with credential-free wire, \
         backfilled 2 partitions from snapshot {} to {}, preserved 2 Parquet and 2 Blob size/ETag pairs",
        splits.len(),
        updated.num_rows(),
        baseline.id(),
        published,
    );
}

fn catalog(warehouse: &str, cfg: &PaimonStorageConfig) -> FileSystemCatalog {
    let mut options = Options::new();
    options.set(CatalogOptions::WAREHOUSE, warehouse);
    for (name, value) in cfg.to_file_io_props().unwrap() {
        options.set(name, value);
    }
    FileSystemCatalog::new(options).unwrap()
}

fn bindings(prefix: &str, cfg: &PaimonStorageConfig) -> PaimonStorageConfigs {
    let mut storage = PaimonStorageConfigs::default();
    storage.register(prefix, cfg.clone()).unwrap();
    storage
}

async fn create_table(catalog: &FileSystemCatalog) -> Table {
    catalog
        .create_database("test", false, Default::default())
        .await
        .unwrap();
    let identifier = Identifier::new("test", "features");
    let schema = PaimonSchema::builder()
        .column("id", PaimonType::Int(IntType::new()))
        .column("part", PaimonType::Int(IntType::new()))
        .column("payload", PaimonType::Blob(BlobType::new()))
        .partition_keys(["part"])
        .option("file.format", "parquet")
        .option("data-evolution.enabled", "true")
        .option("row-tracking.enabled", "true")
        .build()
        .unwrap();
    catalog
        .create_table(&identifier, schema, false)
        .await
        .unwrap();
    let table = catalog.get_table(&identifier).await.unwrap();
    append(&table, 0, 0..2).await;
    append(&table, 1, 2..6).await;
    table
}

async fn append(table: &Table, partition: i32, rows: Range<i32>) {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("part", DataType::Int32, false),
            Field::new("payload", DataType::LargeBinary, true),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|row| 100 - row),
            )),
            Arc::new(Int32Array::from(vec![partition; rows.len()])),
            Arc::new(LargeBinaryArray::from_iter_values(rows.map(blob_value))),
        ],
    )
    .unwrap();
    let table = table.copy_with_options([("write-only".into(), "true".into())].into());
    let builder = table.new_write_builder();
    let mut writer = builder.new_write().unwrap();
    Box::pin(writer.write_arrow_batch(&batch)).await.unwrap();
    let prepared = writer.prepare_commit().await.unwrap();
    Box::pin(builder.new_commit().commit(prepared))
        .await
        .unwrap();
}

fn blob_value(row: i32) -> String {
    format!("blob-for-row-{row}")
}

fn new_columns() -> Schema {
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

fn feature_batch(
    schema: SchemaRef,
    rows: impl Iterator<Item = i64> + Clone,
) -> RecordBatch {
    let DataType::FixedSizeList(item, width) = schema.field(0).data_type() else {
        panic!("expected a vector");
    };
    let DataType::Struct(fields) = schema.field(1).data_type() else {
        panic!("expected a struct");
    };
    let scores = Arc::new(Float32Array::from_iter_values(
        rows.clone().map(|row| row as f32),
    ));
    let vector = FixedSizeListArray::new(
        Arc::clone(item),
        *width,
        Arc::new(Float32Array::from_iter_values(
            scores
                .values()
                .iter()
                .flat_map(|&score| [score, score + 0.5]),
        )),
        None,
    );
    let detail = StructArray::new(
        fields.clone(),
        vec![
            scores,
            Arc::new(StringArray::from_iter_values(
                rows.clone().map(|row| format!("detail-{row}")),
            )),
        ],
        None,
    );
    let tags = StringArray::from_iter_values(rows.map(|row| format!("tag-{row}")));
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
    storage: &PaimonStorageConfigs,
) -> PaimonBackfillReceipt {
    let first = unit.first_row_id();
    let batch = feature_batch(
        plan.input_schema().unwrap(),
        first..first + unit.row_count(),
    );
    write_paimon_backfill_unit_with_storage(
        table,
        plan,
        unit,
        "attempt-0",
        stream::iter([Ok(batch)]),
        storage,
    )
    .await
    .unwrap()
}

fn worker(storage: PaimonStorageConfigs) -> Arc<TaskContext> {
    let mut config = SessionConfig::new();
    LakeRuntimeConfig::default()
        .with_paimon_storage(storage)
        .register(&mut config);
    Arc::new(TaskContext::new(
        None,
        "paimon-s3-worker".into(),
        config,
        Default::default(),
        Default::default(),
        Default::default(),
        Default::default(),
        Default::default(),
    ))
}

fn file_config(plan: &dyn ExecutionPlan) -> &FileScanConfig {
    plan.downcast_ref::<DataSourceExec>()
        .unwrap()
        .data_source()
        .downcast_ref()
        .unwrap()
}

fn scan_wire(
    plan: &dyn ExecutionPlan,
    cfg: &PaimonStorageConfig,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let config = file_config(plan);
    let template = encode_scan(config).unwrap().unwrap();
    let splits = encode_splits(config).unwrap();
    assert_eq!(splits.len(), 2);
    assert_wire_has_no_storage(&template, cfg);
    for split in &splits {
        assert_wire_has_no_storage(split, cfg);
    }
    (template, splits)
}

fn assert_wire_has_no_storage(bytes: &[u8], cfg: &PaimonStorageConfig) {
    let endpoint = Url::parse(cfg.endpoint.as_deref().unwrap()).unwrap();
    for value in [
        Some(cfg.access_key_id.as_str()),
        Some(cfg.secret_access_key.as_str()),
        cfg.session_token.as_deref(),
        cfg.region.as_deref(),
        endpoint.host_str(),
        Some("endpoint"),
        Some("\"region\""),
        Some("access_key_id"),
        Some("secret_access_key"),
        Some("session_token"),
        Some("path_style"),
        Some("allow_http"),
        Some("s3.region"),
        Some("s3.access-key"),
        Some("s3.secret-key"),
        Some("s3.session-token"),
        Some("s3.path-style-access"),
    ]
    .into_iter()
    .flatten()
    {
        assert!(
            !bytes
                .windows(value.len())
                .any(|chunk| chunk == value.as_bytes()),
            "Paimon wire payload contains storage settings",
        );
    }
}

fn sorted(schema: &SchemaRef, batches: &[RecordBatch]) -> RecordBatch {
    let batch = concat_batches(schema, batches).unwrap();
    take_record_batch(
        &batch,
        &sort_to_indices(batch["id"].as_ref(), None, None).unwrap(),
    )
    .unwrap()
}

async fn original_objects(
    store: &dyn ObjectStore,
    prefix: &Path,
) -> BTreeMap<Path, (u64, String)> {
    let mut files = store.list(Some(prefix));
    let mut originals = BTreeMap::new();
    while let Some(meta) = files.try_next().await.unwrap() {
        let path = meta.location;
        if matches!(path.extension(), Some("parquet" | "blob")) {
            let head = store.head(&path).await.unwrap();
            originals.insert(path, (head.size, head.e_tag.unwrap()));
        }
    }
    originals
}

async fn check_blob_bytes(
    store: &dyn ObjectStore,
    batch: &RecordBatch,
    prefix: &Path,
) -> BTreeSet<Path> {
    let mut paths = BTreeSet::new();
    let refs = batch["payload"].as_struct();
    for (row, &id) in batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .enumerate()
    {
        let url = Url::parse(refs.column(0).as_string::<i32>().value(row)).unwrap();
        assert_eq!(url.scheme(), "s3");
        let path = Path::from_url_path(url.path()).unwrap();
        assert!(path.prefix_matches(prefix));
        assert_eq!(path.extension(), Some("blob"));
        let start = refs.column(1).as_primitive::<UInt64Type>().value(row);
        let len = refs.column(2).as_primitive::<UInt64Type>().value(row);
        let blob = store.get_range(&path, start..start + len).await.unwrap();
        assert_eq!(blob.as_ref(), blob_value(100 - id).as_bytes());
        paths.insert(path);
    }
    paths
}
