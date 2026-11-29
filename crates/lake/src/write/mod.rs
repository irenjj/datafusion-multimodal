// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Plan, write and atomically publish distributed Lance fragments.
//!
//! # Public Only for Internal Use

#![doc(hidden)]

mod fragment;
mod plan;

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use datafusion_common::{Result, plan_datafusion_err, plan_err};
use futures::Stream;
use lance::dataset::transaction::{Operation, TransactionBuilder};
use lance::table::format::{DataStorageFormat, ManifestBuildConfig};
use lance_table::io::commit::{CommitConfig, ManifestNamingScheme};
use lance_table_runtime::commit::{
    CommitHooks, CommitTransactionOptions, commit_new_dataset, commit_transaction,
};
use lance_table_runtime::paths::DATA_DIR;
use lance_table_runtime::{Table, TableSession};

use crate::backfill::BackfillRuntime;
use crate::lance_table::lance_scan_error;

use fragment::{validate_receipts, verify_files};
use plan::{fingerprint, open_latest};

pub use fragment::LanceFragmentReceipt;
pub use plan::{LanceWriteMode, LanceWriteOptions, LanceWritePlan};

const RECEIPT_PROPERTY: &str = "df.lake.write.receipts.v1";

/// Prepare a write using an absolute path or credential-free URI. Every partition
/// in the options has an exact row count. An empty partition map describes a
/// write with no fragments.
///
/// # Errors
/// Returns an error for unsupported schemas, conflicting declarations or an
/// invalid target for the selected mode.
///
/// # Public Only for Internal Use
#[doc(hidden)]
pub async fn prepare_lance_write<'a>(
    uri: &str,
    schema: &Schema,
    mode: LanceWriteMode,
    options: &LanceWriteOptions,
    runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<LanceWritePlan> {
    plan::prepare(uri, schema, mode, options, runtime.into()).await
}

/// Stream a partition into one immutable data file and its Blob v2 sidecars.
/// Each invocation has a separate artifact name, including retries using the
/// same attempt ID. Unselected successful artifacts remain unreferenced.
///
/// # Errors
/// Returns an error for invalid input, an incomplete partition or failed
/// artifact publication. The store must support create-only object copy.
///
/// # Public Only for Internal Use
#[doc(hidden)]
pub async fn write_lance_fragment<'a>(
    plan: &LanceWritePlan,
    partition_id: u32,
    attempt_id: &str,
    batches: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
    runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<LanceFragmentReceipt> {
    let uri = plan.validate()?;
    let builder = runtime.into().lance_builder(&uri);
    Box::pin(fragment::write_partition(
        plan,
        partition_id,
        attempt_id,
        batches,
        &uri,
        builder,
    ))
    .await
}

/// Publish exactly one attempt for each planned partition. Identical receipts
/// replay to the committed version for as long as its manifest and transaction
/// are retained.
///
/// # Errors
/// Returns an error for invalid or incomplete receipts, storage failures, or
/// a competing change to the pinned baseline. The store must support atomic
/// manifest creation.
///
/// # Public Only for Internal Use
#[doc(hidden)]
pub async fn commit_lance_write<'a>(
    plan: &LanceWritePlan,
    receipts: &[LanceFragmentReceipt],
    runtime: impl Into<BackfillRuntime<'a>>,
) -> Result<u64> {
    let uri = plan.validate()?;
    let winners = validate_receipts(plan, receipts, &uri)?;
    let key = fingerprint(&(&plan.plan_fingerprint, &winners))?;
    let baseline_version = plan.baseline_version();
    let target_version = baseline_version.checked_add(1).ok_or_else(|| {
        plan_datafusion_err!("Lance write baseline exceeds the version limit")
    })?;
    let builder = runtime.into().lance_builder(&uri);
    let latest = open_latest(builder.clone()).await?;
    let actual = latest.as_ref().map_or(0, Table::version_id);
    if actual != baseline_version {
        if is_replay(latest.as_ref(), target_version, baseline_version, &key).await? {
            return Ok(target_version);
        }
        return plan_err!(
            "Lance write conflict: expected baseline version {baseline_version}, latest is {actual}"
        );
    }
    if let Some(table) = &latest {
        plan.check_baseline(table)?;
    }

    let schema = plan.lance_schema(latest.as_ref())?;
    let (store, base, handler) = builder
        .clone()
        .build_object_store()
        .await
        .map_err(lance_scan_error)?;
    verify_files(
        &store,
        &base.clone().join(DATA_DIR),
        plan,
        &schema,
        &winners,
    )
    .await?;
    let fragments = winners
        .iter()
        .filter_map(|receipt| receipt.fragment.clone())
        .collect();
    let operation = match plan.payload.mode {
        LanceWriteMode::Append => Operation::Append { fragments },
        LanceWriteMode::Create | LanceWriteMode::Overwrite => Operation::Overwrite {
            schema,
            fragments,
            config_upsert_values: None,
            initial_bases: None,
        },
    };
    let transaction = TransactionBuilder::new(baseline_version, operation)
        .transaction_properties(Some(Arc::new(HashMap::from([(
            RECEIPT_PROPERTY.to_owned(),
            key.clone(),
        )]))))
        .build();
    let build_config = ManifestBuildConfig::default()
        .with_storage_format(DataStorageFormat::new(plan.file_version()?));
    let published = if let Some(table) = &latest {
        let config = CommitConfig {
            skip_auto_cleanup: true,
            ..Default::default()
        };
        let options = CommitTransactionOptions::new(
            &build_config,
            &config,
            table.manifest_location().naming_scheme,
        )
        .with_expected_latest_version(baseline_version);
        Box::pin(commit_transaction(
            table,
            &store,
            handler.as_ref(),
            &transaction,
            options,
            CommitHooks::default(),
        ))
        .await
    } else {
        // Without a baseline the Lance create path conditionally publishes
        // the version-1 manifest. The URI CommitBuilder can open and overwrite a racer.
        let session = Arc::new(TableSession::default());
        let cache = session.metadata_cache().for_dataset(uri.as_str());
        Box::pin(commit_new_dataset(
            &store,
            None,
            &handler,
            &base,
            uri.as_str(),
            &transaction,
            &build_config,
            ManifestNamingScheme::V2,
            &cache,
            session,
            false,
            CommitHooks::default(),
        ))
        .await
    };
    match published {
        Ok((manifest, _)) => Ok(manifest.version),
        Err(error) => {
            let original = lance_scan_error(error).context(format!(
                "Lance write could not publish version {target_version} from baseline {baseline_version} using atomic manifest creation"
            ));
            let replay = async {
                let latest = open_latest(builder).await?;
                is_replay(latest.as_ref(), target_version, baseline_version, &key).await
            }
            .await;
            match replay {
                Ok(true) => Ok(target_version),
                Ok(false) => Err(original),
                Err(error) => Err(original
                    .context(format!("Could not verify Lance write outcome: {error}"))),
            }
        }
    }
}

async fn is_replay(
    latest: Option<&Table>,
    version: u64,
    baseline: u64,
    key: &str,
) -> Result<bool> {
    let Some(table) = latest.filter(|table| table.version_id() >= version) else {
        return Ok(false);
    };
    let transaction = match table.read_transaction_by_version(version).await {
        Ok(transaction) => transaction,
        Err(
            lance::Error::DatasetNotFound { .. } | lance::Error::VersionNotFound { .. },
        ) => return Ok(false),
        Err(error) => return Err(lance_scan_error(error)),
    };
    Ok(transaction.is_some_and(|transaction| {
        transaction.read_version == baseline
            && transaction
                .transaction_properties
                .as_deref()
                .and_then(|properties| properties.get(RECEIPT_PROPERTY))
                .is_some_and(|stored| stored == key)
    }))
}
