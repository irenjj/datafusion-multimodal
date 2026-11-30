// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::datatypes::{DataType, Schema};
use datafusion_catalog::TableProvider;
use datafusion_common::{Result, exec_err, not_impl_err, plan_datafusion_err, plan_err};
use datafusion_execution::TaskContext;
use lance::Dataset;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance_index::IndexCriteria;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::inverted::tokenizer::DocumentGranularity;
use lance_index::vector::{quantizer::QuantizationType, v3::subindex::SubIndexType};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::dist::{LakeRuntimeConfig, validate_uri};
use crate::lance_table::{lance_scan_error, manifest_identity, validate_indices};
use crate::{LakeTableOptions, LanceReadOnlyTable};

use super::{SearchRequest, validate};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SearchSnapshot {
    pub(super) uri: String,
    pub(super) version: u64,
    pub(super) manifest: String,
    pub(super) fragments: Vec<u32>,
    pub(super) vector_segments: Vec<Uuid>,
    pub(super) text_segments: Vec<Uuid>,
}

impl SearchSnapshot {
    pub(super) async fn pin(
        table: &LanceReadOnlyTable,
        request: &SearchRequest,
    ) -> Result<Self> {
        let dataset = table.dataset();
        let uri = dataset.uri().to_owned();
        validate_uri(&uri)?;
        let fragments = fragment_ids(dataset)?;
        let required = validate::index_requirements(&table.schema(), request)?;
        let names =
            validate_indices(dataset, &Schema::from(dataset.schema()), &required).await?;
        let indexed_fields = required
            .iter()
            .map(|index| {
                dataset
                    .schema()
                    .field_id(index.column())
                    .map_err(lance_scan_error)
            })
            .collect::<Result<BTreeSet<_>>>()?;
        if dataset.fragments().iter().any(|fragment| {
            fragment.overlays.iter().any(|overlay| {
                overlay
                    .data_file
                    .fields
                    .iter()
                    .any(|field| indexed_fields.contains(field))
            })
        }) {
            return not_impl_err!(
                "Distributed Lance search requires indexed columns without data overlays"
            );
        }

        let vector = dataset
            .load_indices_by_name(&names[0])
            .await
            .map_err(lance_scan_error)?;
        let vector_segments = covered_segments(&fragments, &vector)?;
        let mut metric = None;
        for segment in &vector {
            let index = dataset
                .open_vector_index_from_metadata(
                    &request.vector_column,
                    segment,
                    &NoOpMetricsCollector,
                )
                .await
                .map_err(lance_scan_error)?;
            if !matches!(
                index.sub_index_type(),
                (SubIndexType::Flat, QuantizationType::Flat)
            ) || !matches!(
                index.metric_type(),
                DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
            ) {
                return not_impl_err!(
                    "Distributed Lance search requires a Float32 IVF-Flat L2, cosine or dot index"
                );
            }
            let current = index.metric_type();
            if metric
                .replace(current)
                .is_some_and(|previous| previous != current)
            {
                return not_impl_err!(
                    "Distributed Lance search requires one metric across all vector index segments"
                );
            }
        }
        if metric == Some(DistanceType::Cosine) {
            let query_norm: f64 = request
                .vector
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum();
            if query_norm == 0.0 {
                return plan_err!("Lance cosine search requires a nonzero query vector");
            }
        }

        let text_segments = if let Some(text) = &request.text {
            if !matches!(
                table.schema().field_with_name(&text.column)?.data_type(),
                DataType::Utf8 | DataType::LargeUtf8
            ) {
                return not_impl_err!(
                    "Distributed Lance search requires a row-level scalar text index"
                );
            }
            let selected = dataset
                .load_scalar_index(
                    IndexCriteria::default()
                        .for_column(&text.column)
                        .supports_fts()
                        .with_fts_document_granularity(DocumentGranularity::Row),
                )
                .await
                .map_err(lance_scan_error)?;
            let selected = selected.filter(|index| index.name == names[1]).ok_or_else(|| {
                plan_datafusion_err!("The Lance BM25 index selected by the scanner is not the validated row index")
            })?;
            let segments = dataset
                .load_indices_by_name(&selected.name)
                .await
                .map_err(lance_scan_error)?;
            covered_segments(&fragments, &segments)?
        } else {
            Vec::new()
        };
        Ok(Self {
            uri,
            version: table.dataset_version(),
            manifest: manifest_identity(dataset.manifest()),
            fragments,
            vector_segments,
            text_segments,
        })
    }

    pub(super) fn validate(&self, has_text: bool) -> Result<()> {
        validate_uri(&self.uri)?;
        if self.version == 0
            || self.manifest.len() != 64
            || !self.manifest.bytes().all(|byte| byte.is_ascii_hexdigit())
            || !ordered(&self.fragments)
            || self.vector_segments.is_empty()
            || !ordered(&self.vector_segments)
            || self.text_segments.is_empty() == has_text
            || !ordered(&self.text_segments)
        {
            return plan_err!("Invalid distributed Lance snapshot or index inventory");
        }
        Ok(())
    }

    pub(super) async fn vector_scope(
        &self,
        dataset: &Dataset,
        fragments: &[u32],
    ) -> Result<Vec<Uuid>> {
        let indices = dataset.load_indices().await.map_err(lance_scan_error)?;
        let selected = indices
            .iter()
            .filter(|index| {
                self.vector_segments.binary_search(&index.uuid).is_ok()
                    && index.fragment_bitmap.as_ref().is_some_and(|coverage| {
                        fragments
                            .iter()
                            .any(|fragment| coverage.contains(*fragment))
                    })
            })
            .map(|index| index.uuid)
            .collect::<Vec<_>>();
        if selected.is_empty() {
            return exec_err!(
                "Lance snapshot has no validated vector segments for this shard"
            );
        }
        Ok(selected)
    }

    pub(super) async fn open(
        &self,
        ctx: &TaskContext,
    ) -> Result<Arc<LanceReadOnlyTable>> {
        let runtime = LakeRuntimeConfig::get(ctx.session_config()).unwrap_or_default();
        let builder = runtime.lance_builder(&self.uri)?.with_version(self.version);
        let table =
            LanceReadOnlyTable::open_with_builder(builder, &LakeTableOptions::default())
                .await?;
        let dataset = table.dataset();
        if table.dataset_version() != self.version
            || manifest_identity(dataset.manifest()) != self.manifest
            || fragment_ids(dataset)? != self.fragments
        {
            return exec_err!("Distributed Lance search reopened a different snapshot");
        }
        let indices = dataset.load_indices().await.map_err(lance_scan_error)?;
        let ids: BTreeSet<_> = indices.iter().map(|index| index.uuid).collect();
        if self
            .vector_segments
            .iter()
            .chain(&self.text_segments)
            .any(|id| !ids.contains(id))
        {
            return exec_err!("Distributed Lance search index inventory changed");
        }
        Ok(Arc::new(table))
    }
}

fn fragment_ids(dataset: &Dataset) -> Result<Vec<u32>> {
    let mut fragments = dataset
        .fragments()
        .iter()
        .map(|frag| {
            u32::try_from(frag.id).map_err(|_| {
                plan_datafusion_err!("Lance fragment ID exceeds the row address width")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    fragments.sort_unstable();
    Ok(fragments)
}

fn ordered<T: Ord>(values: &[T]) -> bool {
    values.windows(2).all(|window| window[0] < window[1])
}

fn covered_segments(fragments: &[u32], indices: &[IndexMetadata]) -> Result<Vec<Uuid>> {
    if indices.is_empty() {
        return plan_err!("Distributed Lance index has no segments");
    }
    let mut remaining: BTreeSet<_> = fragments.iter().copied().collect();
    for index in indices {
        let Some(coverage) = &index.fragment_bitmap else {
            return not_impl_err!(
                "Distributed Lance search requires known index segment coverage"
            );
        };
        for fragment in coverage.iter() {
            if fragments.binary_search(&fragment).is_ok() && !remaining.remove(&fragment)
            {
                return not_impl_err!(
                    "Distributed Lance search requires disjoint index segment coverage"
                );
            }
        }
    }
    if !remaining.is_empty() {
        return plan_err!(
            "Distributed Lance index does not cover every snapshot fragment"
        );
    }
    let mut ids: Vec<_> = indices.iter().map(|index| index.uuid).collect();
    ids.sort_unstable();
    Ok(ids)
}
