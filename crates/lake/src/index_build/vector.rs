// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BinaryHeap;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::sync::Arc;

use arrow::array::{
    Array, AsArray, BooleanArray, FixedSizeListArray, Float32Array, RecordBatch,
    UInt32Array,
};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, Field, Float32Type, Schema, UInt64Type};
use datafusion_common::{Result, exec_datafusion_err, exec_err, plan_err};
use futures::{StreamExt, TryStreamExt};
use lance::table::format::IndexFile;
use lance_core::ROW_ID_FIELD;
use lance_core::utils::tokio::spawn_cpu;
use lance_file::versions::create_writer;
use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
use lance_index::vector::flat::storage::FLAT_COLUMN;
use lance_index::vector::ivf::storage::{IVF_METADATA_KEY, IvfModel};
use lance_index::vector::kmeans::{KMeans, KMeansParams, compute_partitions_arrow_array};
use lance_index::vector::quantizer::Quantization;
use lance_index::vector::shared::{
    SupportedIvfIndexType, write_unified_ivf_and_index_metadata,
};
use lance_index::vector::storage::STORAGE_METADATA_KEY;
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_index::vector::{DISTANCE_TYPE_KEY, PART_ID_FIELD};
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, VECTOR_INDEX_VERSION, pb};
use lance_io::stream::{BatchStream, RecordBatchStreamAdapter};
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_fsl;
use prost::Message;
use prost_types::Any;

use crate::lance_table::lance_scan_error;
use crate::media::external;

use super::{FORMAT, IndexBuild};

const SAMPLES_PER_PARTITION: usize = 256;
const TRAINING_SAMPLE_BYTES: usize = 64 * 1024 * 1024;

pub(super) async fn build(
    build: IndexBuild,
    dimension: i32,
    num_partitions: u32,
    distance: DistanceType,
) -> Result<u64> {
    let partitions = num_partitions as usize;
    let width = dimension as usize;
    // Lance's cosine IVF probes use L2 over unit-normalized vectors.
    let partition_distance = if distance == DistanceType::Cosine {
        DistanceType::L2
    } else {
        distance
    };
    let (sample, rows) = training_sample(&build, width, partitions, distance).await?;
    let centroids = spawn_cpu(move || {
        let field = Arc::new(Field::new("item", DataType::Float32, false));
        let sample = FixedSizeListArray::try_new(
            field.clone(),
            dimension,
            Arc::new(sample),
            None,
        )?;
        if sample.len() == partitions {
            return Ok(sample);
        }
        let params = KMeansParams {
            distance_type: partition_distance,
            seed: Some(0),
            ..Default::default()
        };
        let trained = KMeans::new_with_params(&sample, partitions, &params)?;
        FixedSizeListArray::try_new(field, dimension, trained.centroids, None)
    })
    .await?;

    let vector_field = Field::new(FLAT_COLUMN, build.data_type(), false);
    let flat_schema = Schema::new(vec![ROW_ID_FIELD.as_ref().clone(), vector_field]);
    let shuffle_schema = Arc::new(Schema::new(
        flat_schema
            .fields()
            .iter()
            .cloned()
            .chain([Arc::new(PART_ID_FIELD.clone())])
            .collect::<Vec<_>>(),
    ));
    let trained_centroids = centroids.clone();
    let assigned_schema = Arc::clone(&shuffle_schema);
    let assigned = vector_rows(&build, width, distance)
        .map_ok(move |batch| {
            let centroids = trained_centroids.clone();
            let schema = Arc::clone(&assigned_schema);
            spawn_cpu(move || {
                let vectors = batch.column(0).as_fixed_size_list();
                let (membership, _) = compute_partitions_arrow_array(
                    &centroids,
                    vectors,
                    partition_distance,
                )?;
                let membership = UInt32Array::from(membership);
                if membership.null_count() != 0 {
                    return Err(lance::Error::invalid_input(
                        "Could not assign all live Lance vectors to IVF partitions",
                    ));
                }
                Ok(RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::clone(batch.column(1)),
                        Arc::clone(batch.column(0)),
                        Arc::new(membership),
                    ],
                )?)
            })
        })
        .try_buffered(super::READ_AHEAD)
        .boxed();
    let shuffler =
        create_owned_ivf_shuffler(partitions, FORMAT, None).map_err(lance_scan_error)?;
    let shuffled = shuffler
        .shuffle(Box::new(RecordBatchStreamAdapter::new(
            shuffle_schema,
            assigned,
        )))
        .await
        .map_err(lance_scan_error)?;

    let (store, root) = build.reserve().await?;
    let auxiliary_path = root.clone().join(INDEX_AUXILIARY_FILE_NAME);
    let mut auxiliary = create_writer(
        FORMAT,
        store
            .create(&auxiliary_path)
            .await
            .map_err(lance_scan_error)?,
        (&flat_schema).try_into().map_err(lance_scan_error)?,
        Default::default(),
    )
    .map_err(lance_scan_error)?;
    let mut storage_model = IvfModel::empty();
    let mut index_model = IvfModel::new(centroids, None);
    for partition in 0..partitions {
        let mut count = 0u32;
        if let Some(mut batches) = shuffled
            .read_partition(partition)
            .await
            .map_err(lance_scan_error)?
        {
            while let Some(batch) = batches.try_next().await.map_err(lance_scan_error)? {
                count = u32::try_from(u64::from(count) + batch.num_rows() as u64)
                    .map_err(|_| {
                        exec_datafusion_err!(
                            "Lance IVF partition {partition} exceeds u32 rows"
                        )
                    })?;
                auxiliary
                    .write_batch(&batch)
                    .await
                    .map_err(lance_scan_error)?;
            }
        }
        storage_model.add_partition(count);
        index_model.add_partition(0);
    }
    if storage_model.num_rows() != rows {
        return exec_err!(
            "Lance IVF stored {} vectors, expected {rows} from the pinned snapshot",
            storage_model.num_rows()
        );
    }

    let model = pb::Ivf::try_from(&storage_model).map_err(lance_scan_error)?;
    let slot = auxiliary
        .add_global_buffer(model.encode_to_vec().into())
        .await
        .map_err(lance_scan_error)?;
    auxiliary.add_schema_metadata(IVF_METADATA_KEY, slot.to_string());
    auxiliary.add_schema_metadata(DISTANCE_TYPE_KEY, distance.to_string());
    let quantizer = FlatQuantizer::new(width, distance);
    let metadata = serde_json::to_string(&quantizer.metadata(None)).map_err(external)?;
    auxiliary.add_schema_metadata(
        STORAGE_METADATA_KEY,
        serde_json::to_string(&[metadata]).map_err(external)?,
    );

    let index_path = root.join(INDEX_FILE_NAME);
    let mut index = create_writer(
        FORMAT,
        store.create(&index_path).await.map_err(lance_scan_error)?,
        FlatIndex::schema()
            .as_ref()
            .try_into()
            .map_err(lance_scan_error)?,
        Default::default(),
    )
    .map_err(lance_scan_error)?;
    write_unified_ivf_and_index_metadata(
        &mut index,
        &index_model,
        distance,
        SupportedIvfIndexType::IvfFlat,
    )
    .await
    .map_err(lance_scan_error)?;
    index.add_schema_metadata(
        FlatIndex::metadata_key(),
        serde_json::to_string(&vec![""; partitions]).map_err(external)?,
    );
    let details = Any::from_msg(&pb::VectorIndexDetails {
        metric_type: pb::VectorMetricType::from(distance).into(),
        ..Default::default()
    })
    .map_err(external)?;
    let files = vec![
        IndexFile {
            path: INDEX_FILE_NAME.to_owned(),
            size_bytes: index.finish().await.map_err(lance_scan_error)?.size_bytes,
            file_metadata_size_bytes: None,
        },
        IndexFile {
            path: INDEX_AUXILIARY_FILE_NAME.to_owned(),
            size_bytes: auxiliary
                .finish()
                .await
                .map_err(lance_scan_error)?
                .size_bytes,
            file_metadata_size_bytes: None,
        },
    ];
    build.publish(details, VECTOR_INDEX_VERSION, files).await
}

async fn training_sample(
    build: &IndexBuild,
    width: usize,
    partitions: usize,
    distance: DistanceType,
) -> Result<(Float32Array, u64)> {
    let budget = TRAINING_SAMPLE_BYTES / width / size_of::<f32>();
    let limit = partitions
        .saturating_mul(SAMPLES_PER_PARTITION)
        .min(budget)
        .max(partitions);
    // Keep the smallest row-key hashes so every fragment can contribute to a
    // bounded sample even when similar vectors are physically clustered.
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    let mut ranks = BinaryHeap::<(u64, usize)>::new();
    let mut sample = Vec::new();
    let mut rows = 0u64;
    let mut batches = vector_rows(build, width, distance);
    while let Some(batch) = batches.try_next().await.map_err(lance_scan_error)? {
        rows += batch.num_rows() as u64;
        let keys = batch.column(1).as_primitive::<UInt64Type>().values();
        let vectors = batch.column(0).as_fixed_size_list();
        let values = vectors.values().as_primitive::<Float32Type>().values();
        for (&key, vector) in keys.iter().zip(values.chunks_exact(width)) {
            let rank = hasher.hash_one(key);
            if ranks.len() < limit {
                ranks.push((rank, sample.len()));
                sample.extend_from_slice(vector);
            } else if let Some(mut worst) = ranks.peek_mut()
                && rank < worst.0
            {
                let slot = worst.1;
                sample[slot..slot + width].copy_from_slice(vector);
                *worst = (rank, slot);
            }
        }
    }
    if rows == 0 {
        return plan_err!("Lance vector column has no valid live vectors");
    }
    if rows < partitions as u64 {
        return plan_err!(
            "Lance IVF partition count {partitions} exceeds the {rows} valid live vectors"
        );
    }
    Ok((Float32Array::from(sample), rows))
}

fn vector_rows(build: &IndexBuild, width: usize, distance: DistanceType) -> BatchStream {
    build
        .scan()
        .try_filter_map(move |mut batch| async move {
            let values = batch.column(0).as_fixed_size_list().values();
            if values.null_count() != 0 {
                let valid = BooleanArray::from(
                    (0..batch.num_rows())
                        .map(|row| {
                            (row * width..(row + 1) * width).all(|i| values.is_valid(i))
                        })
                        .collect::<Vec<_>>(),
                );
                batch = filter_record_batch(&batch, &valid)?;
            }
            if batch.num_rows() == 0 {
                return Ok(None);
            }
            let vectors = batch.column(0).as_fixed_size_list();
            let values = vectors.values().as_primitive::<Float32Type>();
            if values.values().iter().any(|value| !value.is_finite()) {
                return Err(lance::Error::invalid_input(
                    "Lance IVF cannot index non-finite vectors",
                ));
            }
            if distance == DistanceType::Cosine {
                let normalized = normalize_fsl(vectors)?;
                let values = normalized.values().as_primitive::<Float32Type>();
                if values.values().iter().any(|value| !value.is_finite()) {
                    return Err(lance::Error::invalid_input(
                        "Lance cosine IVF requires vectors with nonzero norm",
                    ));
                }
                batch = RecordBatch::try_new(
                    batch.schema(),
                    vec![Arc::new(normalized), Arc::clone(batch.column(1))],
                )?;
            }
            Ok(Some(batch))
        })
        .boxed()
}
