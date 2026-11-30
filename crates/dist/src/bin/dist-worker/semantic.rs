// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::io::{self, Read};

use datafusion::common::{Result, exec_datafusion_err, exec_err, plan_err};
use datafusion::prelude::ParquetReadOptions;
use datafusion_lake::semantic::{
    CandidateQuery, CandidateSearchResult, search_candidates,
};
use datafusion_lake::{LakeTableOptions, LanceReadOnlyTable};
use futures::{StreamExt, TryStreamExt};
use object_store::{ObjectMeta, ObjectStore, path::Path};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::job::{Location, connect_lake};
use super::{read_json, write_json};

const PROTOCOL: &str = "df-lance-candidate-search-v1";
const MAX_REQUEST_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    protocol: String,
    dataset: String,
    lance_version: Option<u64>,
    candidate_parquet_uri: String,
    candidate_row_count: u64,
    max_metadata_rows: Option<u64>,
    queries: Vec<CandidateQuery>,
}

#[derive(Serialize)]
struct Receipt {
    protocol: &'static str,
    dataset: String,
    candidate_manifest_sha256: String,
    candidate_object_count: usize,
    candidate_total_bytes: u64,
    #[serde(flatten)]
    result: CandidateSearchResult,
}

async fn candidate_manifest(
    store: &dyn ObjectStore,
    prefix: &Path,
) -> Result<Vec<ObjectMeta>> {
    let mut files = store
        .list(Some(prefix))
        .try_filter(|file| {
            std::future::ready(file.location.as_ref().ends_with(".parquet"))
        })
        .map(|result| {
            result.map_err(|_| {
                exec_datafusion_err!("Cannot list candidate Parquet objects")
            })
        })
        .try_collect::<Vec<_>>()
        .await?;
    files.sort_unstable_by(|left, right| left.location.cmp(&right.location));
    if files.is_empty()
        || files.iter().any(|file| {
            file.size == 0 || file.e_tag.as_ref().is_none_or(String::is_empty)
        })
    {
        return exec_err!("Candidate export has no complete Parquet object set");
    }
    Ok(files)
}

async fn execute(request: Request) -> Result<Receipt> {
    if request.protocol != PROTOCOL
        || request.lance_version == Some(0)
        || request.candidate_row_count == 0
        || request.max_metadata_rows == Some(0)
        || !(1..=8).contains(&request.queries.len())
    {
        return plan_err!(
            "Invalid candidate search protocol, version, row count, lane count or row budget"
        );
    }
    let dataset = Location::parse(&request.dataset)?;
    let candidate = Location::parse(&request.candidate_parquet_uri)?;
    let (ctx, stores) = connect_lake(&[&dataset, &candidate])?;
    ctx.state_ref()
        .write()
        .config_mut()
        .options_mut()
        .execution
        .parquet
        .schema_force_view_types = false;
    let prefix = candidate.store_path()?;
    if prefix.as_ref().is_empty() {
        return plan_err!("Candidate Parquet requires a task-specific prefix");
    }
    let store = ctx.runtime_env().object_store(&candidate.store_url()?)?;
    let sealed = candidate_manifest(store.as_ref(), &prefix).await?;
    let table = LanceReadOnlyTable::open_with_stores(
        dataset.as_str(),
        request.lance_version,
        &LakeTableOptions::default(),
        &stores,
    )
    .await
    .map_err(|_| exec_datafusion_err!("Cannot open the requested Lance snapshot"))?;

    let candidate_path = format!("{}/", candidate.input_path()?.trim_end_matches('/'));
    let candidates = ctx
        .read_parquet(candidate_path, ParquetReadOptions::default())
        .await
        .map_err(|_| exec_datafusion_err!("Cannot open the candidate Parquet dataset"))?
        .execute_stream()
        .await
        .map_err(|_| exec_datafusion_err!("Cannot plan the candidate Parquet scan"))?;
    let result = search_candidates(
        &table,
        candidates,
        request.candidate_row_count,
        request.queries,
        request.max_metadata_rows,
    )
    .await
    .map_err(|err| match err.find_root() {
        datafusion::common::DataFusionError::Execution(message)
            if message.starts_with("Candidate ") || message.starts_with("Semantic ") =>
        {
            err
        }
        datafusion::common::DataFusionError::Plan(message)
            if message.starts_with("Candidate ")
                || message.starts_with("Invalid semantic ") =>
        {
            err
        }
        _ => {
            exec_datafusion_err!("Cannot execute the candidate-constrained Lance search")
        }
    })?;
    if candidate_manifest(store.as_ref(), &prefix).await? != sealed {
        return exec_err!("Candidate Parquet object set changed during search");
    }
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    for file in &sealed {
        let identity = (
            file.location.as_ref(),
            file.size,
            &file.e_tag,
            &file.version,
        );
        hash.update(serde_json::to_vec(&identity).map_err(|_| {
            exec_datafusion_err!("Cannot encode candidate object identity")
        })?);
        bytes = bytes
            .checked_add(file.size)
            .ok_or_else(|| exec_datafusion_err!("Candidate export size overflow"))?;
    }
    Ok(Receipt {
        protocol: PROTOCOL,
        dataset: dataset.as_str().to_owned(),
        candidate_manifest_sha256: hex::encode(hash.finalize()),
        candidate_total_bytes: bytes,
        candidate_object_count: sealed.len(),
        result,
    })
}

pub(super) async fn run() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_REQUEST_BYTES {
        return plan_err!("Semantic search request exceeds 2 MiB");
    }
    let request = read_json(raw.as_slice())?;
    let receipt = execute(request).await?;
    write_json(io::stdout().lock(), &receipt)
}
