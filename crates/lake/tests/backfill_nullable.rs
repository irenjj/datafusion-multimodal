// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::fs;
use std::future::ready;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, AsArray, FixedSizeBinaryArray, FixedSizeListArray, Float32Array, Int32Array,
    Int64Array, LargeListArray, ListArray, RecordBatch, StringArray, StructArray,
    new_null_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::concat;
use arrow::datatypes::{
    DataType, Field, Float32Type, Int32Type, Int64Type, Metadata, Schema, UInt64Type,
};
use datafusion_catalog::TableProvider;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_lake::backfill::{
    BackfillTarget, bridge_backfill_stage, finalize_backfill, prepare_backfill,
    write_backfill_unit,
};
use datafusion_lake::dist::encode_splits;
use datafusion_lake::index_build::{DistanceType, LanceVectorIndexOptions};
use datafusion_lake::{LakeTableOptions, LanceReadOnlyTable};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{TryStreamExt, stream};
use lance::dataset::Dataset;
use lance::dataset::transaction::{Operation, Transaction};
use lance::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
use lance_file::version::LanceFileVersion;
use lance_io::object_store::ObjectStoreParams;
use lance_table_runtime::write::{InsertBuilder, WriteParams};
use lance_table_runtime::{CommitBuilder, Table};
use lance_testing::datafusion::TestSession;
use sha2::{Digest, Sha256};

const DIMENSION: i16 = 1024;
const LIVE_IDS: [i32; 4] = [0, 2, 3, 5];

#[tokio::test]
async fn lance_backfill_keeps_nullable_composites_aligned_with_the_deletion_vector() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path();
    let uri = path.to_str().unwrap();
    let baseline = write_source_with_deletions(uri).await;
    let fragment = &baseline.manifest().fragments[0];
    assert_eq!(fragment.physical_rows, Some(6));
    assert!(fragment.deletion_file.is_some());

    let mut original_files = file_hashes(&path.join("data"));
    for (extension, count) in [("lance", 1), ("blob", 6)] {
        assert_eq!(
            original_files
                .keys()
                .filter(|path| path.extension().is_some_and(|ext| ext == extension))
                .count(),
            count,
        );
    }
    let deletion_files = file_hashes(&path.join("_deletions"));
    assert_eq!(deletion_files.len(), 1);
    original_files.extend(deletion_files);

    let runtime = ObjectStoreParams::default();
    let input = worker_output();
    let (plan, units) =
        prepare_backfill(BackfillTarget::Lance(uri), input.schema_ref(), &runtime)
            .await
            .unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].row_count, 6);
    let source = LanceReadOnlyTable::open(uri, None, &LakeTableOptions::default())
        .await
        .unwrap();
    let scan = source
        .scan(&TestSession::default(), None, &[], None)
        .await
        .unwrap();
    let scan = scan.downcast_ref::<DataSourceExec>().unwrap();
    let splits =
        encode_splits(scan.data_source().downcast_ref::<FileScanConfig>().unwrap())
            .unwrap();
    assert_eq!(splits.len(), 1);

    let mut stage = bridge_backfill_stage(
        &plan,
        [(0, splits[0].as_slice())],
        [(0, input.clone())],
        |batch: RecordBatch| {
            ready(Ok(Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter([Ok(batch)]),
            )) as SendableRecordBatchStream))
        },
    )
    .unwrap();
    let (unit, batches) = stage.pop().unwrap();
    assert_eq!(unit, units[0]);
    let batches: Vec<_> = batches.try_collect().await.unwrap();
    assert_eq!(
        batches
            .iter()
            .map(RecordBatch::num_rows)
            .collect::<Vec<_>>(),
        [1, 1, 2, 1, 1]
    );
    for batch in &batches {
        for column in batch.columns() {
            column.to_data().validate_full().unwrap();
        }
    }
    for deleted in [&batches[1], &batches[3]] {
        let vector = deleted["embedding"].as_fixed_size_list();
        assert!(vector.is_null(0));
        let values = vector.values().as_primitive::<Float32Type>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.values().as_ref(), &[0.0; DIMENSION as usize]);
        let annotation = deleted["annotation"].as_struct();
        assert!(annotation.is_null(0));
        assert!(
            annotation
                .columns()
                .iter()
                .all(|child| child.null_count() == 0)
        );
        assert_eq!(annotation.column(0).as_string::<i32>().value(0), "");
        assert_eq!(annotation.column(1).as_primitive::<Int64Type>().value(0), 0);
        for name in ["tags", "notes"] {
            assert!(deleted[name].is_null(0));
            assert!(deleted[name].to_data().child_data()[0].is_empty());
        }
        assert_eq!(deleted["code"].as_fixed_size_binary().value(0), [0, 0]);
    }
    let live_nulls = &batches[2];
    let vector = live_nulls["embedding"].as_fixed_size_list();
    assert!(vector.is_null(0));
    assert_eq!(vector.values().null_count(), DIMENSION as usize);
    assert!(live_nulls["annotation"].as_struct().column(0).is_null(0));
    assert_eq!(live_nulls["tags"].as_list::<i32>().value_length(0), 1);

    let receipt = write_backfill_unit(
        &plan,
        &unit,
        "worker",
        stream::iter(batches.into_iter().map(Ok)),
        &runtime,
    )
    .await
    .unwrap();
    let version = finalize_backfill(&plan, &[receipt], &runtime)
        .await
        .unwrap();
    assert_eq!(version, baseline.version_id() + 1);
    let updated = Arc::new(Dataset::open(uri).await.unwrap());
    assert_eq!(updated.manifest().version, version);
    let updated_fragment = &updated.manifest().fragments[0];
    assert_eq!(updated_fragment.id, fragment.id);
    assert_eq!(updated_fragment.physical_rows, fragment.physical_rows);
    assert_eq!(updated_fragment.deletion_file, fragment.deletion_file);
    assert_eq!(updated_fragment.files.len(), fragment.files.len() + 1);
    assert_eq!(
        &updated_fragment.files[..fragment.files.len()],
        &fragment.files
    );
    assert_eq!(updated.count_deleted_rows().await.unwrap(), 2);

    let visible = updated
        .scan()
        .project(&["id", "embedding", "annotation", "tags", "notes", "code"])
        .unwrap()
        .scan_in_order(true)
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(visible.num_rows(), LIVE_IDS.len());
    assert_eq!(
        visible["id"].as_primitive::<Int32Type>().values().as_ref(),
        LIVE_IDS
    );
    assert_eq!(
        visible["_rowaddr"]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        LIVE_IDS.map(|offset| (fragment.id << 32) | u64::try_from(offset).unwrap()),
    );
    for column in visible.columns() {
        column.to_data().validate_full().unwrap();
    }
    let actual_vectors = visible["embedding"].as_fixed_size_list();
    let expected_vectors = input["embedding"].as_fixed_size_list();
    assert_eq!(actual_vectors.value_length(), i32::from(DIMENSION));
    assert_eq!(actual_vectors.nulls(), expected_vectors.nulls());
    for row in [0, 2, 3] {
        assert_eq!(
            actual_vectors.value(row).to_data(),
            expected_vectors.value(row).to_data()
        );
    }
    for name in ["annotation", "tags", "notes", "code"] {
        assert_eq!(visible[name].to_data(), input[name].to_data(), "{name}");
    }
    for (path, hash) in original_files {
        assert_eq!(file_hash(&path), hash, "{}", path.display());
    }
}

#[test]
fn vector_index_options_accept_the_lake_distance_type() {
    let options = LanceVectorIndexOptions {
        num_partitions: 1,
        distance: DistanceType::Cosine,
        name: None,
    };
    assert_eq!(options.distance, DistanceType::Cosine);
}

#[tokio::test]
async fn lance_backfill_rejects_blobs_and_nested_extensions() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    write_source_with_deletions(uri).await;
    let runtime = ObjectStoreParams::default();
    for (extension, message) in
        [("df.ai_error", "df.ai_error"), ("test.custom", "extension")]
    {
        let item = Field::new("item", DataType::Utf8, true)
            .with_metadata(Metadata::from([("ARROW:extension:name", extension)]));
        let columns = Schema::new(vec![Field::new_list("tags", item, true)]);
        let error = prepare_backfill(BackfillTarget::Lance(uri), &columns, &runtime)
            .await
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    let blob = blob_field_with_options("new_payload", true, BlobFieldOptions::default());
    assert!(
        prepare_backfill(
            BackfillTarget::Lance(uri),
            &Schema::new(vec![blob]),
            &runtime
        )
        .await
        .is_err()
    );
}

async fn write_source_with_deletions(uri: &str) -> Table {
    let mut payloads = BlobArrayBuilder::new(6);
    for id in 0..6u8 {
        payloads.push_bytes(vec![id; 32]).unwrap();
    }
    let payload = blob_field_with_options(
        "payload",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(1)
            .with_dedicated_size_threshold(NonZeroUsize::new(8).unwrap()),
    );
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            payload,
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(0..6)),
            payloads.finish().unwrap(),
        ],
    )
    .unwrap();
    let source = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    let fragment = source.get_fragments().remove(0);
    let deleted = fragment
        .extend_deletions(vec![1, 4])
        .await
        .unwrap()
        .unwrap();
    CommitBuilder::new(&source)
        .execute(Transaction::new(
            source.version_id(),
            Operation::Delete {
                updated_fragments: vec![deleted.into()],
                deleted_fragment_ids: Vec::new(),
                predicate: "id IN (1, 4)".into(),
            },
            None,
        ))
        .await
        .unwrap()
}

fn worker_output() -> RecordBatch {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let vector = |id| {
        FixedSizeListArray::try_new(
            Arc::clone(&item),
            i32::from(DIMENSION),
            Arc::new(Float32Array::from_iter_values(
                (0..DIMENSION).map(|i| id + f32::from(i)),
            )),
            None,
        )
        .unwrap()
    };
    let first = vector(0.0);
    let null_embedding = new_null_array(first.data_type(), 1);
    let embedding =
        concat(&[&first, null_embedding.as_ref(), &vector(3.0), &vector(5.0)]).unwrap();
    let nulls = Some(NullBuffer::from(vec![true, false, true, true]));
    let annotation = Arc::new(
        StructArray::try_new(
            vec![
                Field::new("caption", DataType::Utf8, false),
                Field::new("score", DataType::Int64, false),
            ]
            .into(),
            vec![
                Arc::new(StringArray::from(vec![
                    Some("zero"),
                    None,
                    Some("three"),
                    Some("five"),
                ])),
                Arc::new(Int64Array::from(vec![Some(0), None, Some(30), Some(50)])),
            ],
            nulls.clone(),
        )
        .unwrap(),
    );
    let tags = ListArray::try_new(
        Arc::new(Field::new("item", DataType::Utf8, false)),
        OffsetBuffer::new(vec![0, 2, 3, 3, 4].into()),
        Arc::new(StringArray::from(vec!["zero", "first", "hidden", "five"])),
        nulls.clone(),
    )
    .unwrap();
    let notes = LargeListArray::try_new(
        Arc::new(Field::new("item", annotation.data_type().clone(), true)),
        OffsetBuffer::new(vec![0, 2, 3, 3, 4].into()),
        annotation.clone(),
        nulls,
    )
    .unwrap();
    let code =
        FixedSizeBinaryArray::try_from_iter([b"00", b"22", b"33", b"55"].into_iter())
            .unwrap();
    RecordBatch::try_from_iter_with_nullable([
        ("embedding", embedding, true),
        ("annotation", annotation, true),
        ("tags", Arc::new(tags), true),
        ("notes", Arc::new(notes), true),
        ("code", Arc::new(code), false),
    ])
    .unwrap()
}

fn file_hash(path: &Path) -> [u8; 32] {
    Sha256::digest(fs::read(path).unwrap()).into()
}

fn file_hashes(path: &Path) -> BTreeMap<PathBuf, [u8; 32]> {
    let mut hashes = BTreeMap::new();
    for entry in fs::read_dir(path).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            hashes.extend(file_hashes(&path));
        } else {
            let hash = file_hash(&path);
            hashes.insert(path, hash);
        }
    }
    hashes
}
