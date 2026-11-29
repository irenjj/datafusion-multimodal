// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, AsArray, BinaryArray, FixedSizeBinaryArray, FixedSizeListArray, Int32Array,
    LargeBinaryArray, LargeListArray, ListArray, RecordBatch, StringArray, StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::concat_batches;
use arrow::datatypes::{
    DataType, Field, Float32Type, Int32Type, Schema, SchemaRef, UInt64Type,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use datafusion_ai::{MediaRef, MediaRefType, MediaResolver};
use datafusion_catalog::{Session, TableProvider};
use datafusion_common::exec_datafusion_err;
use datafusion_execution::object_store::{
    DefaultObjectStoreRegistry, ObjectStoreRegistry,
};
use datafusion_lake::write::{
    LanceFragmentReceipt, LanceWriteMode, LanceWriteOptions, LanceWritePlan,
    commit_lance_write, prepare_lance_write, write_lance_fragment,
};
use datafusion_lake::{
    LakeMediaResolver, LakeObjectStores, LakeTableOptions, LanceReadOnlyTable,
};
use datafusion_physical_plan::collect;
use futures::{TryStreamExt, future::try_join_all, stream};
use lance_file::version::LanceFileVersion;
use lance_io::object_store::ObjectStoreParams;
use lance_io::utils::CachedFileSize;
use lance_table::io::commit::ManifestNamingScheme;
use lance_table_runtime::write::{InsertBuilder, WriteParams};
use lance_testing::datafusion::TestSession;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, path::Path};
use tokio::sync::Barrier;
use tokio::time::timeout;
use url::Url;

#[expect(
    dead_code,
    reason = "The shared S3 fixtures are also used by other integration tests"
)]
#[path = "support/s3.rs"]
mod s3;

use s3::{
    ManifestProbe, ObservedStore, URI, bound_stores, file_config, is_blob, object_states,
    sort_by_id,
};

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("content", DataType::Utf8, false),
    ]))
}

fn batch(ids: &[i32]) -> RecordBatch {
    let text = StringArray::from_iter_values(ids.iter().map(|id| format!("row-{id}")));
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids.iter().copied())),
            Arc::new(text),
        ],
    )
    .unwrap()
}

fn options(partitions: &[(u32, u32)]) -> LanceWriteOptions {
    LanceWriteOptions {
        partition_rows: partitions.iter().copied().collect(),
        ..Default::default()
    }
}

fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
    serde_json::from_slice(&serde_json::to_vec(value).unwrap()).unwrap()
}

async fn scan(
    uri: &str,
    stores: &LakeObjectStores,
    version: Option<u64>,
    projection: Option<&[usize]>,
) -> (RecordBatch, usize, u64) {
    let table = LanceReadOnlyTable::open_with_stores(
        uri,
        version,
        &LakeTableOptions::default(),
        stores,
    )
    .await
    .unwrap();
    let session = TestSession::default();
    let plan = table.scan(&session, projection, &[], None).await.unwrap();
    let fragments = file_config(plan.as_ref())
        .file_groups
        .iter()
        .map(|group| group.files().len())
        .sum();
    let schema = plan.schema();
    let batches = collect(plan, session.task_ctx()).await.unwrap();
    (
        concat_batches(&schema, &batches).unwrap(),
        fragments,
        table.dataset_version(),
    )
}

async fn assert_table(
    uri: &str,
    stores: &LakeObjectStores,
    version: Option<u64>,
    expected_version: u64,
    fragments: usize,
    ids: &[i32],
) {
    let (rows, count, version) = scan(uri, stores, version, None).await;
    assert_eq!(version, expected_version);
    assert_eq!(count, fragments);
    assert_eq!(sort_by_id(&rows), batch(ids));
}

async fn write_partitions(
    plan: &LanceWritePlan,
    stores: &LakeObjectStores,
    partitions: &[(u32, &[i32])],
) -> Vec<LanceFragmentReceipt> {
    let start = Arc::new(Barrier::new(partitions.len()));
    try_join_all(partitions.iter().map(|&(id, ids)| {
        let start = Arc::clone(&start);
        let rows = ids.iter().map(|id| Ok(batch(&[*id]))).collect::<Vec<_>>();
        async move {
            start.wait().await;
            write_lance_fragment(plan, id, "try/1", stream::iter(rows), stores).await
        }
    }))
    .await
    .unwrap()
}

async fn create_append_overwrite(uri: &str, stores: &LakeObjectStores) {
    let create_options = options(&[(0, 2), (5, 1), (20, 2), (44, 0)]);
    let create = prepare_lance_write(
        uri,
        &schema(),
        LanceWriteMode::Create,
        &create_options,
        stores,
    )
    .await
    .unwrap();
    let create = round_trip(&create);
    assert_eq!(create.baseline_version(), 0);
    let receipts = write_partitions(
        &create,
        stores,
        &[(20, &[40, 50]), (5, &[10]), (0, &[20, 30]), (44, &[])],
    )
    .await;
    assert!(receipts[3].fragment.is_none());
    assert!(receipts[3].artifact_uri.is_none());
    assert_eq!(receipts[3].row_count, 0);
    assert_eq!(receipts[3].data_file_size_bytes, 0);
    assert!(
        LanceReadOnlyTable::open_with_stores(
            uri,
            None,
            &LakeTableOptions::default(),
            stores
        )
        .await
        .is_err()
    );
    let receipts: Vec<_> = receipts.iter().map(round_trip).collect();
    assert_eq!(
        commit_lance_write(&create, &receipts, stores)
            .await
            .unwrap(),
        1
    );
    assert_table(uri, stores, None, 1, 3, &[10, 20, 30, 40, 50]).await;
    assert!(
        prepare_lance_write(
            uri,
            &schema(),
            LanceWriteMode::Create,
            &create_options,
            stores
        )
        .await
        .unwrap_err()
        .to_string()
        .contains("already exists")
    );

    let append = prepare_lance_write(
        uri,
        &schema(),
        LanceWriteMode::Append,
        &options(&[(1, 2), (3, 1)]),
        stores,
    )
    .await
    .unwrap();
    assert_eq!(append.baseline_version(), 1);
    let mut additions =
        write_partitions(&append, stores, &[(1, &[60, 70]), (3, &[80])]).await;
    assert_eq!(
        commit_lance_write(&append, &additions, stores)
            .await
            .unwrap(),
        2
    );
    additions.reverse();
    assert_eq!(
        commit_lance_write(&append, &additions, stores)
            .await
            .unwrap(),
        2
    );
    assert_table(uri, stores, None, 2, 5, &[10, 20, 30, 40, 50, 60, 70, 80]).await;
    assert_table(uri, stores, Some(1), 1, 3, &[10, 20, 30, 40, 50]).await;

    let overwrite = prepare_lance_write(
        uri,
        &schema(),
        LanceWriteMode::Overwrite,
        &options(&[(2, 2)]),
        stores,
    )
    .await
    .unwrap();
    assert_eq!(overwrite.baseline_version(), 2);
    let replacements = write_partitions(&overwrite, stores, &[(2, &[5, 7])]).await;
    assert_eq!(
        commit_lance_write(&overwrite, &replacements, stores)
            .await
            .unwrap(),
        3
    );
    assert_table(uri, stores, None, 3, 1, &[5, 7]).await;
    assert_eq!(
        commit_lance_write(&create, &receipts, stores)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        commit_lance_write(&append, &additions, stores)
            .await
            .unwrap(),
        2
    );
}

#[tokio::test]
async fn local_create_append_overwrite() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("table with spaces.lance");
    Box::pin(create_append_overwrite(
        path.to_str().unwrap(),
        &LakeObjectStores::default(),
    ))
    .await;
    assert_eq!(
        std::fs::read_dir(path.join("_write_staging"))
            .unwrap()
            .count(),
        0
    );
}

#[tokio::test]
async fn bound_s3_create_append_overwrite() {
    let observed = Arc::new(ObservedStore::default());
    Box::pin(create_append_overwrite(
        URI,
        &bound_stores(observed.clone()),
    ))
    .await;
    let data = base().join("data");
    let objects = object_states(&observed.inner, &data).await;
    assert_eq!(objects.len(), 6);
}

fn base() -> Path {
    Path::from_url_path(Url::parse(URI).unwrap().path()).unwrap()
}

async fn race(mode: LanceWriteMode, version: u64) {
    let observed = Arc::new(ObservedStore {
        manifest: Some(ManifestProbe {
            path: ManifestNamingScheme::V2.manifest_path(&base(), version),
            barrier: Some(Barrier::new(2)),
            ..Default::default()
        }),
        ..Default::default()
    });
    let stores = bound_stores(observed.clone());
    let layout = options(&[(17, 1)]);
    if mode == LanceWriteMode::Append {
        let baseline =
            prepare_lance_write(URI, &schema(), LanceWriteMode::Create, &layout, &stores)
                .await
                .unwrap();
        let initial = write_partitions(&baseline, &stores, &[(17, &[1])]).await;
        assert_eq!(
            commit_lance_write(&baseline, &initial, &stores)
                .await
                .unwrap(),
            1
        );
    }
    let plan = prepare_lance_write(URI, &schema(), mode, &layout, &stores)
        .await
        .unwrap();
    assert_eq!(plan.baseline_version(), version - 1);
    let (a, b) = tokio::join!(
        write_lance_fragment(
            &plan,
            17,
            "attempt-a",
            stream::iter([Ok(batch(&[2]))]),
            &stores
        ),
        write_lance_fragment(
            &plan,
            17,
            "attempt-b",
            stream::iter([Ok(batch(&[3]))]),
            &stores
        ),
    );
    let a = [a.unwrap()];
    let b = [b.unwrap()];
    let concurrent = Box::pin(async {
        tokio::join!(
            commit_lance_write(&plan, &a, &stores),
            commit_lance_write(&plan, &b, &stores),
        )
    });
    let (a_commit, b_commit) = timeout(Duration::from_secs(20), concurrent)
        .await
        .expect("both writers must reach the conditional manifest put");
    let (winner, loser, value, rejected) = match (a_commit, b_commit) {
        (Ok(committed), Err(rejected)) => {
            assert_eq!(committed, version);
            (&a, &b, 2, rejected)
        }
        (Err(rejected), Ok(committed)) => {
            assert_eq!(committed, version);
            (&b, &a, 3, rejected)
        }
        results => {
            panic!("expected exactly one commit at version {version}, got {results:?}")
        }
    };
    let error = rejected.to_string().to_ascii_lowercase();
    assert!(
        error.contains("conflict") || error.contains("already exists"),
        "{error}"
    );
    assert_eq!(
        commit_lance_write(&plan, winner, &stores).await.unwrap(),
        version
    );
    assert!(commit_lance_write(&plan, loser, &stores).await.is_err());
    let writes = observed
        .manifest
        .as_ref()
        .unwrap()
        .writes
        .lock()
        .unwrap()
        .clone();
    assert_eq!(writes.len(), 2);
    assert!(writes.contains(&(PutMode::Create, true)));
    assert!(writes.contains(&(PutMode::Create, false)));
    let expected = if version == 1 {
        vec![value]
    } else {
        vec![1, value]
    };
    assert_table(URI, &stores, None, version, expected.len(), &expected).await;
    let orphan_url = Url::parse(loser[0].artifact_uri.as_deref().unwrap()).unwrap();
    assert!(
        observed
            .inner
            .head(&Path::from_url_path(orphan_url.path()).unwrap())
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn append_compare_and_swap_rejects_one_committer() {
    Box::pin(race(LanceWriteMode::Append, 2)).await;
}

#[tokio::test]
async fn concurrent_create_uses_one_conditional_first_manifest() {
    Box::pin(race(LanceWriteMode::Create, 1)).await;
}

#[tokio::test]
async fn rejects_tampered_or_incomplete_receipts() {
    let observed = Arc::new(ObservedStore::default());
    let stores = bound_stores(observed.clone());
    let plan = prepare_lance_write(
        URI,
        &schema(),
        LanceWriteMode::Create,
        &options(&[(1, 1), (2, 2)]),
        &stores,
    )
    .await
    .unwrap();
    let winners = write_partitions(&plan, &stores, &[(1, &[5]), (2, &[6, 7])]).await;
    let rejected = |changed: Vec<LanceFragmentReceipt>| {
        let stores = &stores;
        let plan = &plan;
        async move {
            commit_lance_write(plan, &changed, stores)
                .await
                .unwrap_err()
                .to_string()
        }
    };
    let mut changed = winners.clone();
    changed[0].plan_fingerprint.push('0');
    assert!(rejected(changed).await.contains("fingerprint"));
    let mut changed = winners.clone();
    changed[0].partition_id = 3;
    assert!(
        rejected(changed)
            .await
            .contains("Unknown Lance write partition")
    );
    let mut changed = winners.clone();
    changed[0].row_count += 1;
    assert!(rejected(changed).await.contains("row count"));
    let mut changed = winners.clone();
    changed[0].data_file_size_bytes += 1;
    changed[0].fragment.as_mut().unwrap().files[0].file_size_bytes =
        CachedFileSize::new(changed[0].data_file_size_bytes);
    assert!(rejected(changed).await.contains("size differs"));
    assert!(rejected(vec![winners[0].clone()]).await.contains("Missing"));
    assert!(
        rejected(vec![winners[0].clone(); 2])
            .await
            .contains("Duplicate")
    );

    let url = Url::parse(winners[0].artifact_uri.as_deref().unwrap()).unwrap();
    let path = Path::from_url_path(url.path()).unwrap();
    observed.inner.delete(&path).await.unwrap();
    assert!(rejected(winners).await.contains("not found"));
    assert!(
        observed
            .inner
            .list(Some(&base().join("_versions")))
            .try_next()
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn failed_writes_remove_private_data_and_sidecars() {
    for reject_conditional_copy in [false, true] {
        let observed = Arc::new(ObservedStore {
            reject_conditional_copy,
            ..Default::default()
        });
        let stores = bound_stores(observed.clone());
        let media = BinaryArray::from_iter_values([JPEG]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("media", DataType::Binary, false).with_metadata(HashMap::from([
                ("lance-encoding:blob".into(), "true".into()),
            ])),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(media)]).unwrap();
        let plan = prepare_lance_write(
            URI,
            &schema,
            LanceWriteMode::Create,
            &options(&[(9, 1)]),
            &stores,
        )
        .await
        .unwrap();
        let mut input = vec![Ok(batch)];
        if !reject_conditional_copy {
            input.push(Err(exec_datafusion_err!("partition stream failed")));
        }
        let error =
            write_lance_fragment(&plan, 9, "failure", stream::iter(input), &stores)
                .await
                .unwrap_err()
                .to_string();
        let expected = if reject_conditional_copy {
            "CopyMode::Create"
        } else {
            "partition stream failed"
        };
        assert!(error.contains(expected), "{error}");
        assert!(
            observed
                .inner
                .list(Some(&base()))
                .try_next()
                .await
                .unwrap()
                .is_none()
        );
    }
}

#[tokio::test]
async fn create_empty_then_append_and_overwrite_schema() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("empty.lance");
    let uri = path.to_str().unwrap();
    let params = ObjectStoreParams::default();
    let plan = prepare_lance_write(
        uri,
        &schema(),
        LanceWriteMode::Create,
        &options(&[(1, 0)]),
        &params,
    )
    .await
    .unwrap();
    let receipt = write_lance_fragment(&plan, 1, "none", stream::empty(), &params)
        .await
        .unwrap();
    assert!(receipt.fragment.is_none());
    assert_eq!(
        commit_lance_write(&plan, &[receipt], &params)
            .await
            .unwrap(),
        1
    );
    let stores = LakeObjectStores::default();
    assert_table(uri, &stores, None, 1, 0, &[]).await;

    let reordered = batch(&[11, 12]).project(&[1, 0]).unwrap();
    let plan = prepare_lance_write(
        uri,
        reordered.schema_ref(),
        LanceWriteMode::Append,
        &options(&[(1, 2)]),
        &params,
    )
    .await
    .unwrap();
    let receipt =
        write_lance_fragment(&plan, 1, "append", stream::iter([Ok(reordered)]), &params)
            .await
            .unwrap();
    assert_eq!(
        commit_lance_write(&plan, &[receipt], &params)
            .await
            .unwrap(),
        2
    );
    assert_table(uri, &stores, None, 2, 1, &[11, 12]).await;

    let replacement = batch(&[22]).project(&[1]).unwrap();
    let plan = prepare_lance_write(
        uri,
        replacement.schema_ref(),
        LanceWriteMode::Overwrite,
        &options(&[(1, 1)]),
        &params,
    )
    .await
    .unwrap();
    let receipt = write_lance_fragment(
        &plan,
        1,
        "overwrite",
        stream::iter([Ok(replacement.clone())]),
        &params,
    )
    .await
    .unwrap();
    assert_eq!(
        commit_lance_write(&plan, &[receipt], &params)
            .await
            .unwrap(),
        3
    );
    assert_eq!(scan(uri, &stores, None, None).await.0, replacement);
}

#[tokio::test]
async fn append_retains_existing_legacy_file_format() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.lance");
    let uri = path.to_str().unwrap();
    InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        })
        .execute(vec![batch(&[7])])
        .await
        .unwrap();
    let stores = LakeObjectStores::default();
    let plan = prepare_lance_write(
        uri,
        &schema(),
        LanceWriteMode::Append,
        &options(&[(1, 3)]),
        &stores,
    )
    .await
    .unwrap();
    let receipts = write_partitions(&plan, &stores, &[(1, &[8, 9, 10])]).await;
    assert_eq!(
        commit_lance_write(&plan, &receipts, &stores).await.unwrap(),
        2
    );
    assert_table(uri, &stores, None, 2, 2, &[7, 8, 9, 10]).await;
}

#[tokio::test]
async fn invalid_blob_declarations_and_missing_baseline_fail_closed() {
    let stores = bound_stores(Arc::new(ObservedStore::default()));
    let false_blob = Field::new("payload", DataType::Binary, true).with_metadata(
        HashMap::from([("lance-encoding:blob".into(), "false".into())]),
    );
    let options = LanceWriteOptions {
        blob_columns: vec!["payload".into()],
        ..Default::default()
    };
    let extension = MediaRefType::field("media", true).unwrap();
    let inputs = [
        (Schema::new(vec![false_blob]), "Conflicting"),
        (
            Schema::new(vec![Field::new("payload", DataType::Utf8, false)]),
            "Binary or LargeBinary",
        ),
        (
            Schema::new(vec![Field::new("renamed", DataType::Binary, false)]),
            "does not exist",
        ),
        (
            Schema::new(vec![Field::new(
                "outer",
                DataType::Struct(vec![extension].into()),
                true,
            )]),
            "Unsupported Lance write extension",
        ),
    ];
    for (schema, message) in inputs {
        let error =
            prepare_lance_write(URI, &schema, LanceWriteMode::Create, &options, &stores)
                .await
                .unwrap_err()
                .to_string();
        assert!(error.contains(message), "{error}");
    }
    for mode in [LanceWriteMode::Append, LanceWriteMode::Overwrite] {
        assert!(
            prepare_lance_write(
                URI,
                &schema(),
                mode,
                &LanceWriteOptions::default(),
                &stores
            )
            .await
            .unwrap_err()
            .to_string()
            .contains("no baseline manifest")
        );
    }
}

#[tokio::test]
async fn nullable_composite_and_binary_values_survive_the_write() {
    let masks = NullBuffer::from(vec![false, true, true]);
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    let lists = ListArray::try_new(
        item,
        OffsetBuffer::new(vec![0, 1, 2, 3].into()),
        Arc::new(Int32Array::from(vec![Some(90), None, Some(7)])),
        Some(masks.clone()),
    )
    .unwrap();
    let annotations = StructArray::try_new(
        vec![Field::new("score", DataType::Int32, true)].into(),
        vec![Arc::new(Int32Array::from(vec![None, Some(6), None]))],
        Some(masks),
    )
    .unwrap();
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [None, Some([Some(1.0), None]), Some([None, Some(3.0)])],
        2,
    );
    let large = LargeListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(1), None]),
        None,
        Some(vec![]),
    ]);
    let fixed = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        [Some([4u8, 5]), None, Some([1, 2])].into_iter(),
        2,
    )
    .unwrap();
    let input = RecordBatch::try_from_iter([
        ("list", Arc::new(lists) as _),
        ("large", Arc::new(large) as _),
        ("struct", Arc::new(annotations) as _),
        ("vector", Arc::new(vectors) as _),
        ("fixed", Arc::new(fixed) as _),
    ])
    .unwrap();
    let stores = bound_stores(Arc::new(ObservedStore::default()));
    let plan = prepare_lance_write(
        URI,
        input.schema_ref(),
        LanceWriteMode::Create,
        &options(&[(0, 3)]),
        &stores,
    )
    .await
    .unwrap();
    let receipt = write_lance_fragment(
        &plan,
        0,
        "composites",
        stream::iter([Ok(input.clone())]),
        &stores,
    )
    .await
    .unwrap();
    assert_eq!(
        commit_lance_write(&plan, &[receipt], &stores)
            .await
            .unwrap(),
        1
    );
    let (actual, _, _) = scan(URI, &stores, None, None).await;
    for (actual, expected) in actual.columns().iter().zip(input.columns()) {
        actual.to_data().validate_full().unwrap();
        assert_eq!(actual.as_ref(), expected.as_ref());
    }
}

const JPEG: &[u8] = include_bytes!("../../ai/tests/fixtures/vision.jpeg");

fn blobs(mp4: &[u8]) -> RecordBatch {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (1..=3).map(|id| Some((0..1024).map(move |i| Some((i + id) as f32)))),
        1024,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("vector", vectors.data_type().clone(), false),
        Field::new("jpeg", DataType::Binary, true).with_metadata(HashMap::from([(
            "df.media.mime".into(),
            "image/jpeg".into(),
        )])),
        Field::new("clip", DataType::LargeBinary, true).with_metadata(HashMap::from([
            ("lance-encoding:blob".into(), "true".into()),
            ("df.media.mime".into(), "video/mp4".into()),
        ])),
    ]));
    let images = BinaryArray::from_iter([Some(JPEG), Some(&[]), None]);
    let clips = LargeBinaryArray::from_iter([Some(mp4), None, None]);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(vectors),
            Arc::new(images),
            Arc::new(clips),
        ],
    )
    .unwrap()
}

fn media_at(column: &dyn Array, index: usize) -> MediaRef {
    let values = column.as_struct();
    assert!(values.is_valid(index));
    MediaRef {
        uri: values.column(0).as_string::<i32>().value(index).to_owned(),
        byte_offset: Some(values.column(1).as_primitive::<UInt64Type>().value(index)),
        byte_len: Some(values.column(2).as_primitive::<UInt64Type>().value(index)),
        etag: None,
        mime: Some(values.column(4).as_string::<i32>().value(index).to_owned()),
    }
}

async fn lazy_blob_roundtrip(
    uri: &str,
    stores: &LakeObjectStores,
    observed: Option<&Arc<ObservedStore>>,
) {
    let mp4 = STANDARD.decode(MP4).unwrap();
    let input = blobs(&mp4);
    let options = LanceWriteOptions {
        blob_columns: vec!["jpeg".into()],
        blob_inline_size_threshold: Some(0),
        blob_dedicated_size_threshold: NonZeroUsize::new(256),
        ..options(&[(0, 3)])
    };
    let plan = prepare_lance_write(
        uri,
        input.schema_ref(),
        LanceWriteMode::Create,
        &options,
        stores,
    )
    .await
    .unwrap();
    let receipt = write_lance_fragment(
        &plan,
        0,
        "media",
        stream::iter([Ok(input.clone())]),
        stores,
    )
    .await
    .unwrap();
    assert_eq!(
        commit_lance_write(&plan, &[receipt], stores).await.unwrap(),
        1
    );
    for index in [0, 1] {
        if let Some(observed) = observed {
            observed.fetched.lock().unwrap().clear();
        }
        let (projected, fragments, _) = scan(uri, stores, None, Some(&[index])).await;
        assert_eq!(fragments, 1);
        assert_eq!(projected, input.project(&[index]).unwrap());
        if let Some(observed) = observed {
            observed.assert_no_blob_reads();
        }
    }

    let (projected, _, _) = scan(uri, stores, None, Some(&[2, 3])).await;
    let registry = Arc::new(DefaultObjectStoreRegistry::new());
    if let Some(observed) = observed {
        observed.assert_no_blob_reads();
        registry.register_store(&Url::parse(uri).unwrap(), observed.clone());
    }
    let resolver = LakeMediaResolver::new(registry);
    for (index, mime, bytes) in
        [(0, "image/jpeg", JPEG), (1, "video/mp4", mp4.as_slice())]
    {
        projected
            .schema_ref()
            .field(index)
            .try_extension_type::<MediaRefType>()
            .unwrap();
        let column = projected.column(index);
        let media = media_at(column.as_ref(), 0);
        assert_eq!(media.mime.as_deref(), Some(mime));
        assert_eq!(media.byte_len, Some(bytes.len() as u64));
        let uri = Url::parse(&media.uri).unwrap();
        assert!(is_blob(&Path::from_url_path(uri.path()).unwrap()));
        assert_eq!(
            resolver
                .resolve(&media, Some(bytes.len() as u64))
                .await
                .unwrap()
                .bytes,
            bytes
        );
        assert!(column.is_null(2));
    }
    let empty = media_at(projected.column(0).as_ref(), 1);
    assert_eq!(empty.byte_len, Some(0));
    assert!(
        resolver
            .resolve(&empty, Some(0))
            .await
            .unwrap()
            .bytes
            .is_empty()
    );
    assert!(projected.column(1).is_null(1));
    if let Some(observed) = observed {
        let fetched = observed.fetched.lock().unwrap();
        let byte_count: u64 = fetched
            .iter()
            .filter(|(path, _)| is_blob(path))
            .map(|(_, bytes)| bytes)
            .sum();
        assert_eq!(byte_count, (JPEG.len() + mp4.len()) as u64);
    }

    let append = LanceWriteOptions {
        blob_columns: options.blob_columns,
        ..self::options(&[(0, 3)])
    };
    let plan = prepare_lance_write(
        uri,
        input.schema_ref(),
        LanceWriteMode::Append,
        &append,
        stores,
    )
    .await
    .unwrap();
    let receipt =
        write_lance_fragment(&plan, 0, "media-append", stream::iter([Ok(input)]), stores)
            .await
            .unwrap();
    assert_eq!(
        commit_lance_write(&plan, &[receipt], stores).await.unwrap(),
        2
    );
    let (projected, fragments, _) = scan(uri, stores, None, Some(&[2])).await;
    assert_eq!(fragments, 2);
    assert_eq!(projected.num_rows(), 6);
}

#[tokio::test]
async fn blob_v2_media_refs_resolve_local_jpeg_and_mp4() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("media with spaces.lance");
    Box::pin(lazy_blob_roundtrip(
        path.to_str().unwrap(),
        &LakeObjectStores::default(),
        None,
    ))
    .await;
}

#[tokio::test]
async fn blob_v2_media_refs_are_lazy_on_bound_s3() {
    let observed = Arc::new(ObservedStore::default());
    Box::pin(lazy_blob_roundtrip(
        URI,
        &bound_stores(observed.clone()),
        Some(&observed),
    ))
    .await;
}

// Single 16x16 MPEG-4 frame in a progressive MP4 container.
const MP4: &str = concat!(
    "AAAAHGZ0eXBpc29tAAACAGlzb21pc28ybXA0MQAAAy1tb292AAAAbG12aGQAAAAAAAAAAAAA",
    "AAAAAAPoAAAD6AABAAABAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAA",
    "AAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAACV3RyYWsAAABcdGtoZAAA",
    "AAMAAAAAAAAAAAAAAAEAAAAAAAAD6AAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAA",
    "AAEAAAAAAAAAAAAAAAAAAEAAAAAAEAAAABAAAAAAACRlZHRzAAAAHGVsc3QAAAAAAAAAAQAA",
    "A+gAAAAAAAEAAAAAAc9tZGlhAAAAIG1kaGQAAAAAAAAAAAAAAAAAAEAAAABAAFXEAAAAAAAt",
    "aGRscgAAAAAAAAAAdmlkZQAAAAAAAAAAAAAAAFZpZGVvSGFuZGxlcgAAAAF6bWluZgAAABR2",
    "bWhkAAAAAQAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAAAAAAAAABAAAADHVybCAAAAABAAAB",
    "OnN0YmwAAADWc3RzZAAAAAAAAAABAAAAxm1wNHYAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAA",
    "EAAQAEgAAABIAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAY//8A",
    "AABgZXNkcwAAAAADgICATwABAASAgIBBIBEAAAAAAw1AAAAAmAWAgIAvAAABsAEAAAG1iRMA",
    "AAEAAAABIADEjYgADQCEAhRjAAABskxhdmM1OC41NC4xMDAGgICAAQIAAAAQcGFzcAAAAAEA",
    "AAABAAAAGHN0dHMAAAAAAAAAAQAAAAEAAEAAAAAAHHN0c2MAAAAAAAAAAQAAAAEAAAABAAAA",
    "AQAAABRzdHN6AAAAAAAAABMAAAABAAAAFHN0Y28AAAAAAAAAAQAAA1kAAABidWR0YQAAAFpt",
    "ZXRhAAAAAAAAACFoZGxyAAAAAAAAAABtZGlyYXBwbAAAAAAAAAAAAAAAAC1pbHN0AAAAJal0",
    "b28AAAAdZGF0YQAAAAEAAAAATGF2ZjU4LjI5LjEwMAAAAAhmcmVlAAAAG21kYXQAAAGzABAH",
    "AAABthYRGFRtgbQi",
);
