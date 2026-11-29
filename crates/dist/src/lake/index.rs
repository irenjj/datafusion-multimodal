// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion_lake::LakeObjectStores;
use datafusion_lake::index_build::{
    LanceVectorIndexOptions, build_lance_fts_index, build_lance_vector_index,
};

use super::{backfill::dataset_url, storage_error::storage_error};

/// Index requested by the distributed worker CLI.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub enum LanceIndexKind<'a> {
    /// Train an IVF-Flat vector index.
    Vector {
        /// Requested number of IVF partitions.
        num_partitions: u32,
        /// L2, cosine or dot distance in the worker's wire format.
        metric: &'a str,
    },
    /// Train a BM25 full-text index.
    Fts,
}

/// Build and publish a Lance index through the worker's object stores.
/// Returns the new dataset version and the published index name.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn build_lance_index(
    dataset: &str,
    column: &str,
    kind: LanceIndexKind<'_>,
    name: Option<&str>,
    stores: &LakeObjectStores,
) -> Result<(u64, String)> {
    let dataset = dataset_url(dataset, "Lance index build")?;
    let suffix = match kind {
        LanceIndexKind::Vector { .. } => "ivf_flat",
        LanceIndexKind::Fts => "fts",
    };
    let name = name.map_or_else(|| format!("{column}_{suffix}"), str::to_owned);
    let result = match kind {
        LanceIndexKind::Vector {
            num_partitions,
            metric,
        } => {
            if !matches!(metric, "l2" | "cosine" | "dot") {
                return plan_err!("--metric must be l2, cosine, or dot");
            }
            let options = LanceVectorIndexOptions {
                num_partitions,
                distance: metric
                    .try_into()
                    .map_err(|_| plan_datafusion_err!("Invalid Lance vector distance"))?,
                name: Some(&name),
            };
            build_lance_vector_index(dataset.as_str(), column, options, stores).await
        }
        LanceIndexKind::Fts => {
            build_lance_fts_index(dataset.as_str(), column, Some(&name), stores).await
        }
    };
    let version =
        result.map_err(|error| storage_error(&dataset, "Build Lance index", error))?;
    Ok((version, name))
}
