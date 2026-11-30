// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#[path = "dist/scan.rs"]
mod dist;
#[path = "readonly_scan/fixtures.rs"]
mod fixtures;
#[path = "readonly_scan/index.rs"]
mod index;
#[path = "readonly_scan/media.rs"]
mod media;
#[path = "readonly_scan/search.rs"]
mod search;
#[path = "readonly_scan/store.rs"]
mod store;

use std::sync::Arc;

use arrow::array::{Int32Array, RecordBatch};
use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_catalog::default_table_source::provider_as_source;
use datafusion_catalog::{Session, TableProvider};
use datafusion_common::DataFusionError;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_expr::{
    Expr, LogicalPlan, LogicalPlanBuilder, TableProviderFilterPushDown, TableType, col,
    lit,
};
use datafusion_lake::{
    InclusiveRowRange, LakeSplitExt, LakeSplitPayload, LakeTableOptions,
    LanceReadOnlyTable, PaimonReadOnlyTable,
};
use datafusion_optimizer::{Optimizer, OptimizerContext};
use datafusion_physical_plan::collect;
use lance_table_runtime::write::WriteMode;
use lance_testing::datafusion::TestSession;
use paimon::spec::{DataType as PaimonType, IntType, SchemaChange};
use paimon::{Catalog, CatalogOptions, FileSystemCatalog, Options};
use url::Url;

use fixtures::{
    file_config, ids, new_paimon, scalar_paimon_schema, scalar_rows, scan, write_lance,
    write_paimon,
};

#[tokio::test]
async fn lance_pins_latest_and_explicit_versions() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let first = write_lance(uri, scalar_rows(0), WriteMode::Create).await;
    let options = LakeTableOptions::default();
    let pinned = LanceReadOnlyTable::open(uri, None, &options).await.unwrap();
    let second = write_lance(uri, scalar_rows(6), WriteMode::Append).await;
    let latest = LanceReadOnlyTable::open(uri, None, &options).await.unwrap();
    let historical =
        LanceReadOnlyTable::open(uri, Some(first.manifest().version), &options)
            .await
            .unwrap();
    assert_eq!(pinned.dataset_version(), first.manifest().version);
    assert_eq!(latest.dataset_version(), second.manifest().version);
    assert_eq!(historical.dataset_version(), pinned.dataset_version());
    assert_eq!(
        ids(&scan(&pinned, Some(&[0]), &[], None).await),
        (0..6).collect::<Vec<_>>()
    );
    assert_eq!(
        ids(&scan(&latest, Some(&[0]), &[], None).await),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(
        ids(&scan(&historical, Some(&[0]), &[], None).await),
        (0..6).collect::<Vec<_>>()
    );
    assert!(matches!(
        LanceReadOnlyTable::open(uri, Some(99), &options).await,
        Err(DataFusionError::Plan(_))
    ));
    let bad = directory.path().join("missing");
    assert!(matches!(
        LanceReadOnlyTable::open(bad.to_str().unwrap(), None, &options).await,
        Err(DataFusionError::Plan(_))
    ));
}

#[tokio::test]
async fn paimon_pins_latest_and_explicit_snapshots() {
    let directory = tempfile::tempdir().unwrap();
    let table =
        new_paimon(directory.path(), scalar_paimon_schema().build().unwrap()).await;
    let options = LakeTableOptions::default();
    assert!(matches!(
        PaimonReadOnlyTable::open(table.clone(), None, &options).await,
        Err(DataFusionError::Plan(_))
    ));
    write_paimon(&table, &scalar_rows(0)).await;
    let pinned = PaimonReadOnlyTable::open(table.clone(), None, &options)
        .await
        .unwrap();
    write_paimon(&table, &scalar_rows(6)).await;
    let latest = PaimonReadOnlyTable::open(table.clone(), None, &options)
        .await
        .unwrap();
    let historical =
        PaimonReadOnlyTable::open(table.clone(), Some(pinned.snapshot_id()), &options)
            .await
            .unwrap();
    assert!(latest.snapshot_id() > pinned.snapshot_id());
    assert_eq!(historical.snapshot_id(), pinned.snapshot_id());
    assert_eq!(
        ids(&scan(&pinned, Some(&[0]), &[], None).await),
        (0..6).collect::<Vec<_>>()
    );
    assert_eq!(
        ids(&scan(&latest, Some(&[0]), &[], None).await),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(
        ids(&scan(&historical, Some(&[0]), &[], None).await),
        (0..6).collect::<Vec<_>>()
    );
    assert!(matches!(
        PaimonReadOnlyTable::open(table, Some(99), &options).await,
        Err(DataFusionError::Plan(_))
    ));
}

#[tokio::test]
async fn paimon_open_path_uses_the_schema_of_the_selected_snapshot() {
    let directory = tempfile::tempdir().unwrap();
    let warehouse = directory.path().join("warehouse with space");
    let table = new_paimon(&warehouse, scalar_paimon_schema().build().unwrap()).await;
    let options = LakeTableOptions::default();
    write_paimon(&table, &scalar_rows(0)).await;
    let first = PaimonReadOnlyTable::open(table.clone(), None, &options)
        .await
        .unwrap();

    let mut catalog_options = Options::new();
    catalog_options.set(CatalogOptions::WAREHOUSE, warehouse.to_str().unwrap());
    let catalog = FileSystemCatalog::new(catalog_options).unwrap();
    catalog
        .alter_table(
            table.identifier(),
            vec![SchemaChange::add_column(
                "note".into(),
                PaimonType::Int(IntType::new()),
            )],
            false,
        )
        .await
        .unwrap();
    let evolved = catalog.get_table(table.identifier()).await.unwrap();
    assert_ne!(evolved.schema().id(), table.schema().id());
    let before_append = PaimonReadOnlyTable::open_path(table.location(), None, &options)
        .await
        .unwrap();
    assert_eq!(before_append.snapshot_id(), first.snapshot_id());
    assert_eq!(before_append.schema(), first.schema());
    assert!(before_append.schema().field_with_name("note").is_err());

    let next = scalar_rows(6);
    let fields = next
        .schema()
        .fields()
        .iter()
        .cloned()
        .chain([Arc::new(Field::new("note", DataType::Int32, true))])
        .collect::<Vec<_>>();
    let mut columns = next.columns().to_vec();
    columns.push(Arc::new(Int32Array::from_iter_values(6..12)));
    let next = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    write_paimon(&evolved, &next).await;
    let local_url = Url::from_file_path(evolved.location()).unwrap();
    for (location, snapshot, expected_rows) in [
        (evolved.location(), Some(first.snapshot_id()), 6),
        (local_url.as_str(), None, 12),
    ] {
        let by_path = PaimonReadOnlyTable::open_path(location, snapshot, &options)
            .await
            .unwrap();
        let by_catalog = PaimonReadOnlyTable::open(evolved.clone(), snapshot, &options)
            .await
            .unwrap();
        assert_eq!(by_path.snapshot_id(), by_catalog.snapshot_id());
        assert_eq!(by_path.schema(), by_catalog.schema());
        assert_eq!(
            by_path.schema().field_with_name("note").is_ok(),
            snapshot.is_none()
        );
        let by_path_rows = scan(&by_path, None, &[], None).await;
        assert_eq!(ids(&by_path_rows), (0..expected_rows).collect::<Vec<_>>());
        let by_catalog_rows = scan(&by_catalog, None, &[], None).await;
        let sort = |batches: &[RecordBatch]| {
            let batch = concat_batches(&by_path.schema(), batches).unwrap();
            let order = sort_to_indices(batch.column(0), None, None).unwrap();
            take_record_batch(&batch, &order).unwrap()
        };
        assert_eq!(sort(&by_path_rows), sort(&by_catalog_rows));
    }
}

#[tokio::test]
async fn paimon_open_path_rejects_unreadable_tables_and_credential_uris() {
    let directory = tempfile::tempdir().unwrap();
    let table =
        new_paimon(directory.path(), scalar_paimon_schema().build().unwrap()).await;
    let options = LakeTableOptions::default();
    let error = PaimonReadOnlyTable::open_path(table.location(), None, &options)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("no readable snapshot"),
        "{error}"
    );
    write_paimon(&table, &scalar_rows(0)).await;
    let error = PaimonReadOnlyTable::open_path(table.location(), Some(99), &options)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("Cannot open Paimon snapshot"),
        "{error}"
    );
    let missing = directory.path().join("missing");
    assert!(
        PaimonReadOnlyTable::open_path(missing.to_str().unwrap(), None, &options)
            .await
            .is_err()
    );
    assert!(
        PaimonReadOnlyTable::open_path("relative/table", None, &options)
            .await
            .is_err()
    );

    for uri in [
        "s3://lake-test-user:lake-test-password@example.invalid/table",
        "s3://@example.invalid/table",
        "file:///tmp/table?token=lake-test-query",
        "file:///tmp/table#lake-test-fragment",
    ] {
        let error = PaimonReadOnlyTable::open_path(uri, None, &options)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("credential-free"), "{error}");
        assert!(!error.contains("lake-test-"), "{error}");
        assert!(!error.contains(uri), "{error}");
    }

    let format_dir = tempfile::tempdir().unwrap();
    let schema = paimon::spec::Schema::builder()
        .column("id", PaimonType::Int(IntType::new()))
        .option("type", "format-table")
        .option("file.format", "parquet")
        .build()
        .unwrap();
    let format = new_paimon(format_dir.path(), schema).await;
    assert!(format.schema().core_options().is_format_table());
    assert!(
        PaimonReadOnlyTable::open_path(format.location(), None, &options)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn paimon_open_without_required_indices_defers_manifest_reads() {
    let directory = tempfile::tempdir().unwrap();
    let table =
        new_paimon(directory.path(), scalar_paimon_schema().build().unwrap()).await;
    write_paimon(&table, &scalar_rows(0)).await;
    let manager = table.snapshot_manager();
    let snapshot = manager.get_latest_snapshot().await.unwrap().unwrap();
    let manifest = manager.manifest_path(snapshot.delta_manifest_list());
    let offline = directory.path().join("offline-manifest");
    std::fs::rename(&manifest, &offline).unwrap();

    let table = PaimonReadOnlyTable::open(table, None, &LakeTableOptions::default())
        .await
        .unwrap();
    assert_eq!(table.snapshot_id(), snapshot.id());
    let session = TestSession::default();
    let error = table
        .scan(&session, Some(&[0]), &[], None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains(snapshot.delta_manifest_list()));

    std::fs::rename(offline, manifest).unwrap();
    assert_eq!(
        ids(&scan(&table, Some(&[0]), &[], None).await),
        [0, 1, 2, 3, 4, 5]
    );
}

async fn check_projection_filter_and_limit(table: Arc<dyn TableProvider>) {
    assert_eq!(table.table_type(), TableType::Base);
    let rows = scan(table.as_ref(), Some(&[2, 0]), &[], None).await;
    assert_eq!(ids(&rows), (0..6).collect::<Vec<_>>());
    for batch in rows {
        assert_eq!(batch.schema().field(0).name(), "part");
        assert_eq!(batch.schema().field(1).name(), "id");
        assert_eq!(batch.num_columns(), 2);
    }
    let repeated_columns = scan(table.as_ref(), Some(&[2, 0, 2]), &[], None).await;
    assert_eq!(ids(&repeated_columns), (0..6).collect::<Vec<_>>());
    for batch in repeated_columns {
        assert_eq!(batch.column(0), batch.column(2));
    }
    let empty = scan(table.as_ref(), Some(&[]), &[], None).await;
    assert!(empty.iter().all(|batch| batch.num_columns() == 0));
    assert_eq!(empty.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);
    let no_rows = scan(table.as_ref(), None, &[], Some(0)).await;
    assert!(no_rows.is_empty());
    assert_eq!(
        ids(&scan(table.as_ref(), Some(&[0]), &[], Some(4)).await).len(),
        4
    );

    let id = col("id");
    let label = col("label");
    let flag = col("flag");
    let cases: Vec<(Expr, &[i32])> = vec![
        (id.clone().eq(lit(4)), &[4]),
        (lit(4).not_eq(id.clone()), &[0, 1, 2, 3, 5]),
        (id.clone().lt(lit(2)), &[0, 1]),
        (id.clone().lt_eq(lit(2)), &[0, 1, 2]),
        (lit(3).lt(id.clone()), &[4, 5]),
        (id.clone().gt_eq(lit(3)), &[3, 4, 5]),
        (id.clone().in_list(vec![lit(3), lit(5)], false), &[3, 5]),
        (label.clone().is_null(), &[1, 4]),
        (label.clone().is_not_null(), &[0, 2, 3, 5]),
        (flag.clone(), &[0, 5]),
        (Expr::Not(Box::new(flag.clone())), &[2, 3]),
        (
            Expr::Not(Box::new(flag.or(label.clone().eq(lit("b"))))),
            &[3],
        ),
        (id.clone().gt(lit(0)).and(id.clone().lt(lit(4))), &[1, 2, 3]),
        (id.clone().eq(lit(0)).or(id.clone().eq(lit(5))), &[0, 5]),
        (Expr::Not(Box::new(label.clone().eq(lit("a")))), &[2, 3]),
        (
            Expr::Not(Box::new(
                label.clone().eq(lit("a")).or(id.clone().eq(lit(2))),
            )),
            &[3],
        ),
        (
            label.in_list(
                vec![lit("b"), lit(datafusion_common::ScalarValue::Null)],
                true,
            ),
            &[],
        ),
        (col("part").eq(lit("p1")), &[3, 4, 5]),
    ];
    for (predicate, expected) in cases {
        assert_eq!(
            table.supports_filters_pushdown(&[&predicate]).unwrap(),
            vec![TableProviderFilterPushDown::Exact],
        );
        let matching = scan(
            table.as_ref(),
            Some(&[0]),
            std::slice::from_ref(&predicate),
            None,
        )
        .await;
        assert_eq!(ids(&matching), expected, "{predicate}");
    }
    let limited = scan(
        table.as_ref(),
        Some(&[]),
        &[col("id").gt_eq(lit(4))],
        Some(1),
    )
    .await;
    assert!(limited.iter().all(|batch| batch.num_columns() == 0));
    assert_eq!(limited.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

    let unsupported = col("label").like(lit("b%"));
    let exact = col("id").gt(lit(0));
    let mixed_or = col("id").eq(lit(1)).or(unsupported.clone());
    let mixed_not = Expr::Not(Box::new(exact.clone().and(unsupported.clone())));
    let session = TestSession::default();
    assert!(matches!(
        table
            .scan(
                &session,
                Some(&[0]),
                std::slice::from_ref(&unsupported),
                None
            )
            .await,
        Err(DataFusionError::NotImplemented(_))
    ));
    assert_eq!(
        table
            .supports_filters_pushdown(&[&unsupported, &exact, &mixed_or, &mixed_not])
            .unwrap(),
        [
            TableProviderFilterPushDown::Unsupported,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Unsupported,
            TableProviderFilterPushDown::Unsupported,
        ],
    );

    let source = provider_as_source(table);
    let logical = LogicalPlanBuilder::scan("lake", Arc::clone(&source), None)
        .unwrap()
        .filter(exact.and(unsupported))
        .unwrap()
        .build()
        .unwrap();
    let optimized = Optimizer::new()
        .optimize(logical, &OptimizerContext::new(), |_, _| {})
        .unwrap();
    let LogicalPlan::Filter(residual) = optimized else {
        panic!("expected a residual filter above the lake scan: {optimized}");
    };
    assert!(matches!(residual.predicate, Expr::Like(_)));
    let LogicalPlan::TableScan(pushed) = residual.input.as_ref() else {
        panic!(
            "expected a pushed filter in the table scan: {}",
            residual.input
        );
    };
    assert_eq!(pushed.filters.len(), 1);
    assert!(matches!(pushed.filters[0], Expr::BinaryExpr(_)));

    let logical = LogicalPlanBuilder::scan("lake", source, None)
        .unwrap()
        .filter(col("id").eq(lit(2)))
        .unwrap()
        .build()
        .unwrap();
    let optimized = Optimizer::new()
        .optimize(logical, &OptimizerContext::new(), |_, _| {})
        .unwrap();
    let LogicalPlan::TableScan(planned) = optimized else {
        panic!("expected an exact filter in the table scan: {optimized}");
    };
    assert_eq!(planned.filters.len(), 1);
}

#[tokio::test]
async fn lance_projection_filter_limit_and_fail_closed() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    write_lance(uri, scalar_rows(0), WriteMode::Create).await;
    let table = LanceReadOnlyTable::open(uri, None, &LakeTableOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        table.validate_prefilter(&[(col("id") * lit(2)).eq(lit(2))]),
        Err(DataFusionError::NotImplemented(_))
    ));
    check_projection_filter_and_limit(Arc::new(table)).await;
}

#[tokio::test]
async fn paimon_projection_filter_limit_and_fail_closed() {
    let directory = tempfile::tempdir().unwrap();
    let table =
        new_paimon(directory.path(), scalar_paimon_schema().build().unwrap()).await;
    write_paimon(&table, &scalar_rows(0)).await;
    let table = PaimonReadOnlyTable::open(table, None, &LakeTableOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        table.validate_prefilter(&[col("vector").is_null()]),
        Err(DataFusionError::NotImplemented(_))
    ));
    check_projection_filter_and_limit(Arc::new(table)).await;
}

async fn check_split_replay(table: &dyn TableProvider) {
    let session = TestSession::default();
    let first = table.scan(&session, Some(&[0]), &[], None).await.unwrap();
    let second = table.scan(&session, Some(&[0]), &[], None).await.unwrap();
    let config = file_config(first.as_ref());
    let files: Vec<_> = config
        .file_groups
        .iter()
        .flat_map(FileGroup::files)
        .collect();
    let repeated: Vec<_> = file_config(second.as_ref())
        .file_groups
        .iter()
        .flat_map(FileGroup::files)
        .collect();
    assert_eq!(files.len(), 2);
    assert!(!config.file_source().supports_repartitioning());
    let keys: Vec<_> = files
        .iter()
        .map(
            |file| match &file.extension::<LakeSplitExt>().unwrap().payload {
                LakeSplitPayload::Lance { fragment_id, .. } => {
                    (String::new(), i64::from(*fragment_id), String::new())
                }
                LakeSplitPayload::Paimon {
                    partition_key_b64,
                    bucket,
                    data_split_json,
                    ..
                } => {
                    let split: paimon::DataSplit =
                        serde_json::from_str(data_split_json).unwrap();
                    (
                        partition_key_b64.clone(),
                        i64::from(*bucket),
                        split.data_files()[0].file_name.clone(),
                    )
                }
            },
        )
        .collect();
    assert!(keys.is_sorted());
    let mut all_rows = vec![];
    for (file, copy) in files.into_iter().zip(repeated) {
        assert_eq!(file.range, None);
        let extension = file.extension::<LakeSplitExt>().unwrap();
        assert_eq!(Some(extension), copy.extension::<LakeSplitExt>());
        let (version, payload) =
            LakeSplitExt::try_encode_from_extensions(&file.extensions)
                .unwrap()
                .unwrap();
        let mut transported =
            PartitionedFile::new(extension.split_id.clone(), file.object_meta.size);
        LakeSplitExt::try_decode_into_extensions(
            version,
            &payload,
            &mut transported.extensions,
        )
        .unwrap();
        let plan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_file_groups(vec![FileGroup::new(vec![transported])])
                .build(),
        );
        let rows = ids(&collect(plan, session.task_ctx()).await.unwrap());
        assert_eq!(rows.len(), 3);
        assert!(rows == [0, 1, 2] || rows == [3, 4, 5]);
        all_rows.extend(rows);
    }
    all_rows.sort_unstable();
    assert_eq!(all_rows, (0..6).collect::<Vec<_>>());

    let missing = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::new(
                "missing", 0,
            )])])
            .build(),
    );
    let err = collect(missing, session.task_ctx()).await.unwrap_err();
    assert!(err.to_string().contains("Missing df.lake.split"), "{err}");
}

#[tokio::test]
async fn lance_fragment_split_replay_and_range_fence() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    write_lance(uri, scalar_rows(0), WriteMode::Create).await;
    let table = LanceReadOnlyTable::open(uri, None, &LakeTableOptions::default())
        .await
        .unwrap();
    check_split_replay(&table).await;

    let session = TestSession::default();
    let plan = table.scan(&session, Some(&[0]), &[], None).await.unwrap();
    let config = file_config(plan.as_ref());
    let file = config.file_groups[0].files()[0].clone();
    let mut ext = file.extension::<LakeSplitExt>().unwrap().clone();
    let LakeSplitPayload::Lance { row_ranges, .. } = &mut ext.payload else {
        unreachable!()
    };
    *row_ranges = Some(vec![InclusiveRowRange { from: 1, to: 1 }]);
    let replay = |file| {
        DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_file_groups(vec![FileGroup::new(vec![file])])
                .build(),
        )
    };
    assert_eq!(
        ids(&collect(
            replay(file.clone().with_extension(ext.clone())),
            session.task_ctx()
        )
        .await
        .unwrap()),
        [1]
    );

    let LakeSplitPayload::Lance {
        deletion_file_rev, ..
    } = &mut ext.payload
    else {
        unreachable!()
    };
    *deletion_file_rev = Some(0);
    let err = collect(replay(file.with_extension(ext)), session.task_ctx())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("deletion revision"), "{err}");
}

#[tokio::test]
async fn paimon_partition_split_replay_and_snapshot_fence() {
    let directory = tempfile::tempdir().unwrap();
    let table =
        new_paimon(directory.path(), scalar_paimon_schema().build().unwrap()).await;
    write_paimon(&table, &scalar_rows(0)).await;
    let table = PaimonReadOnlyTable::open(table, None, &LakeTableOptions::default())
        .await
        .unwrap();
    check_split_replay(&table).await;
    let session = TestSession::default();
    let plan = table.scan(&session, Some(&[0]), &[], None).await.unwrap();
    let config = file_config(plan.as_ref());
    let file = config.file_groups[0].files()[0].clone();
    let mut ext = file.extension::<LakeSplitExt>().unwrap().clone();
    let LakeSplitPayload::Paimon { snapshot_id, .. } = &mut ext.payload else {
        unreachable!()
    };
    *snapshot_id += 1;
    let replay = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![FileGroup::new(vec![file.with_extension(ext)])])
            .build(),
    );
    let err = collect(replay, session.task_ctx()).await.unwrap_err();
    assert!(
        err.to_string()
            .contains("does not match the pinned table scan"),
        "{err}"
    );
}

#[tokio::test]
async fn lance_fragment_ranges_respect_pinned_deletions() {
    use lance_core::utils::deletion::DeletionVector;
    use lance_io::object_store::ObjectStore;
    use lance_table::feature_flags::apply_feature_flags;
    use lance_table::format::Manifest;
    use lance_table::io::commit::write_manifest_file_to_path;
    use lance_table::io::deletion::write_deletion_file;

    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let native = write_lance(uri, scalar_rows(0), WriteMode::Create).await;
    let (store, base) = ObjectStore::from_uri(uri).await.unwrap();
    let mut fragments = native.manifest().fragments.as_ref().clone();
    let version = native.manifest().version;
    let first = &mut fragments[0];
    first.deletion_file = write_deletion_file(
        &base,
        first.id,
        version,
        &DeletionVector::from_iter([1]),
        &store,
        0,
    )
    .await
    .unwrap();
    let mut manifest = Manifest::new_from_previous(
        native.manifest(),
        native.schema().clone(),
        Arc::new(fragments),
    );
    apply_feature_flags(&mut manifest, false, false).unwrap();
    let path = native
        .manifest_location()
        .naming_scheme
        .manifest_path(&base, manifest.version);
    write_manifest_file_to_path(&store, &mut manifest, None, &path, None)
        .await
        .unwrap();

    let table = LanceReadOnlyTable::open(
        uri,
        Some(manifest.version),
        &LakeTableOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        ids(&scan(&table, Some(&[0]), &[], None).await),
        [0, 2, 3, 4, 5]
    );

    let session = TestSession::default();
    let plan = table.scan(&session, Some(&[0]), &[], None).await.unwrap();
    let config = file_config(plan.as_ref());
    let file = config.file_groups[0].files()[0].clone();
    let mut extension = file.extension::<LakeSplitExt>().unwrap().clone();
    let LakeSplitPayload::Lance {
        row_ranges,
        deletion_file_rev,
        ..
    } = &mut extension.payload
    else {
        unreachable!()
    };
    assert_eq!(*deletion_file_rev, Some(version));
    *row_ranges = Some(vec![InclusiveRowRange { from: 1, to: 2 }]);
    let plan = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![FileGroup::new(vec![file.with_extension(extension)])])
            .build(),
    );
    assert_eq!(ids(&collect(plan, session.task_ctx()).await.unwrap()), [2]);
}
