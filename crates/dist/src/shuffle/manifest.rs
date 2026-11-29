// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{Result, exec_datafusion_err, exec_err, not_impl_err, plan_err};
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_plan::Partitioning;
use datafusion_proto::physical_plan::{
    DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter,
    to_proto::serialize_physical_sort_exprs,
};
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{MANIFEST_NAME, MAX_SINGLE_PUT_BYTES, attempt_path, checksum};
use crate::sink::{stage_path, write_immutable};

const VERSION: u32 = 1;

/// One bucket's byte and row counts and range checksum.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct ShufflePartitionRange {
    /// Byte offset in the consolidated object.
    pub offset: u64,
    /// Byte length. An empty partition occupies zero bytes.
    pub len: u64,
    /// Logical rows in the IPC stream.
    pub rows: u64,
    /// SHA-256 of this range, including IPC framing.
    pub sha256: String,
}

/// The immutable consolidated object produced by a map attempt.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct ShuffleSplitCheckpoint {
    /// Map split identifier, scoped to the shuffle stage.
    pub split_id: u64,
    /// Attempt that produced this object.
    pub attempt_id: u32,
    /// Object path relative to the stage root.
    pub object_path: String,
    /// Byte size of the consolidated object.
    pub total_len: u64,
    /// Contiguous ranges in ascending partition order.
    pub partitions: Vec<ShufflePartitionRange>,
    /// SHA-256 of the entire consolidated object.
    pub sha256: String,
}

impl ShuffleSplitCheckpoint {
    fn validate(&self, partitions: usize) -> Result<()> {
        if self.attempt_id > u32::from(u16::MAX)
            || self.object_path != attempt_path(self.split_id, self.attempt_id)
            || self.partitions.len() != partitions
            || self.total_len > MAX_SINGLE_PUT_BYTES
            || !valid_sha256(&self.sha256)
        {
            return exec_err!("Invalid shuffle checkpoint for split {}", self.split_id);
        }
        let mut end = 0_u64;
        let empty_sha = checksum(&[]);
        for (partition, range) in self.partitions.iter().enumerate() {
            if range.offset != end
                || (range.len == 0) != (range.rows == 0)
                || (range.len == 0 && range.sha256 != empty_sha)
                || !valid_sha256(&range.sha256)
            {
                return exec_err!(
                    "Invalid shuffle range for split {} partition {partition}",
                    self.split_id
                );
            }
            end = end
                .checked_add(range.len)
                .ok_or_else(|| exec_datafusion_err!("Shuffle range overflow"))?;
        }
        if self.total_len != end || (end == 0 && self.sha256 != empty_sha) {
            return exec_err!(
                "Invalid shuffle object length or empty checksum for split {}",
                self.split_id
            );
        }
        Ok(())
    }
}

/// Distribution used when writing the producer's shuffle buckets.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[doc(hidden)]
pub enum ShufflePartitioning {
    /// Hash shuffle with DataFusion's seeded partitioner.
    Hash,
    /// Whole-batch round robin.
    RoundRobinBatch,
    /// Every input row goes to bucket zero.
    Gather,
}

impl TryFrom<&Partitioning> for ShufflePartitioning {
    type Error = datafusion::common::DataFusionError;

    fn try_from(partitioning: &Partitioning) -> Result<Self> {
        match partitioning {
            Partitioning::Hash(keys, count) if !keys.is_empty() && *count > 0 => {
                Ok(Self::Hash)
            }
            Partitioning::RoundRobinBatch(count) if *count > 0 => {
                Ok(Self::RoundRobinBatch)
            }
            Partitioning::UnknownPartitioning(1) => Ok(Self::Gather),
            other => not_impl_err!("Unsupported shuffle partitioning {other:?}"),
        }
    }
}

/// Storage-relative address and SHA-256 of a published shuffle manifest.
///
/// The store itself is supplied by the worker. This reference carries no connection settings.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct ShuffleManifestRef {
    /// Path to `SHUFFLE_MANIFEST.json` in the worker's configured object store.
    pub path: String,
    /// SHA-256 of the immutable JSON bytes.
    pub sha256: String,
}

impl ShuffleManifestRef {
    pub(super) fn path(&self) -> Result<Path> {
        let path = Path::parse(&self.path).map_err(object_store::Error::from)?;
        if path.as_ref() != self.path
            || path.filename() != Some(MANIFEST_NAME)
            || !valid_sha256(&self.sha256)
        {
            return exec_err!("Invalid shuffle manifest reference");
        }
        Ok(path)
    }
}

/// Version-one shuffle manifest. Winners are sorted by split ID.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct ShuffleManifest {
    /// On-disk manifest schema version.
    pub schema_version: u32,
    /// Fingerprint of the producing stage plan.
    pub upstream_plan_fingerprint: String,
    /// Schema of each Arrow IPC stream.
    pub schema: SchemaRef,
    /// Number of output buckets per winner.
    pub partitions: usize,
    /// Distribution used when writing the buckets.
    pub partitioning: ShufflePartitioning,
    /// Protobuf sort expressions. When present, each winner is a separate sorted stream.
    pub ordering: Vec<Vec<u8>>,
    /// First accepted checkpoint for each producer split.
    pub winners: Vec<ShuffleSplitCheckpoint>,
}

impl ShuffleManifest {
    pub(super) fn validate(&self) -> Result<()> {
        if self.schema_version != VERSION
            || !valid_sha256(&self.upstream_plan_fingerprint)
            || self.partitions == 0
            || (self.partitioning == ShufflePartitioning::Gather && self.partitions != 1)
        {
            return exec_err!(
                "Invalid shuffle manifest header (version {})",
                self.schema_version
            );
        }

        let mut previous = None;
        for winner in &self.winners {
            if previous.is_some_and(|id| id >= winner.split_id) {
                return exec_err!(
                    "Shuffle manifest winners must have unique ascending split IDs"
                );
            }
            winner.validate(self.partitions)?;
            previous = Some(winner.split_id);
        }
        Ok(())
    }
}

/// Elects one winner per split and publishes the stage manifest after all splits commit.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Debug)]
#[doc(hidden)]
pub struct ShuffleStageCoordinator {
    store: Arc<dyn ObjectStore>,
    stage_root: Path,
    manifest: ShuffleManifest,
    expected_splits: BTreeSet<u64>,
    winners: BTreeMap<u64, ShuffleSplitCheckpoint>,
}

impl ShuffleStageCoordinator {
    /// Start a stage over the supplied split IDs. An ordering describes each
    /// producer stream independently and must hold on every producer partition.
    pub fn try_new(
        store: Arc<dyn ObjectStore>,
        stage_root: Path,
        upstream_plan_fingerprint: String,
        schema: SchemaRef,
        partitioning: &Partitioning,
        expected_splits: impl IntoIterator<Item = u64>,
        ordering: Option<&LexOrdering>,
    ) -> Result<Self> {
        let mut expected = BTreeSet::new();
        for id in expected_splits {
            if !expected.insert(id) {
                return plan_err!("Duplicate shuffle split ID {id}");
            }
        }
        let ordering = serialize_physical_sort_exprs(
            ordering.into_iter().flat_map(|order| order.iter().cloned()),
            &DefaultPhysicalExtensionCodec {},
            &DefaultPhysicalProtoConverter {},
        )?
        .into_iter()
        .map(|expr| expr.encode_to_vec())
        .collect();
        let manifest = ShuffleManifest {
            schema_version: VERSION,
            upstream_plan_fingerprint,
            schema,
            partitions: partitioning.partition_count(),
            partitioning: ShufflePartitioning::try_from(partitioning)?,
            ordering,
            winners: vec![],
        };
        manifest.validate()?;
        Ok(Self {
            store,
            stage_root,
            manifest,
            expected_splits: expected,
            winners: BTreeMap::new(),
        })
    }

    /// Accept an already-fenced attempt. An identical replay also returns
    /// true, and a later competing attempt returns false.
    pub async fn submit(&mut self, checkpoint: ShuffleSplitCheckpoint) -> Result<bool> {
        checkpoint.validate(self.manifest.partitions)?;
        let split_id = checkpoint.split_id;
        if !self.expected_splits.contains(&split_id) {
            return exec_err!("Unexpected shuffle split {split_id}");
        }
        if let Some(winner) = self.winners.get(&split_id) {
            if winner.attempt_id == checkpoint.attempt_id && winner != &checkpoint {
                return exec_err!(
                    "Conflicting shuffle checkpoint for split {split_id} attempt {}",
                    checkpoint.attempt_id
                );
            }
            return Ok(winner == &checkpoint);
        }

        // Check the complete object once when accepting a winner. Reduce readers
        // verify just the requested range, even for concurrently read buckets.
        let path = stage_path(&self.stage_root, &checkpoint.object_path);
        let object = self.store.get(&path).await?;
        if object.meta.size != checkpoint.total_len {
            return exec_err!(
                "Shuffle object length does not match checkpoint at {path}"
            );
        }
        let mut bytes = object.into_stream();
        let mut sha256 = Sha256::new();
        while let Some(chunk) = bytes.try_next().await? {
            sha256.update(chunk);
        }
        if hex::encode(sha256.finalize()) != checkpoint.sha256 {
            return exec_err!(
                "Shuffle object checksum does not match checkpoint at {path}"
            );
        }
        self.winners.insert(split_id, checkpoint);
        Ok(true)
    }

    /// Publish once with create-only semantics. A byte-identical publication
    /// succeeds on replay. Publishing a conflicting manifest returns an error.
    pub async fn publish(&self) -> Result<ShuffleManifestRef> {
        if self.winners.len() != self.expected_splits.len() {
            return exec_err!(
                "Shuffle stage is incomplete ({} of {} splits)",
                self.winners.len(),
                self.expected_splits.len()
            );
        }

        let mut manifest = self.manifest.clone();
        manifest.winners = self.winners.values().cloned().collect();
        let path = self.stage_root.clone().join(MANIFEST_NAME);
        let bytes = serde_json::to_vec(&manifest).map_err(|error| {
            exec_datafusion_err!("Cannot encode shuffle manifest: {error}")
        })?;
        let sha256 = checksum(&bytes);
        write_immutable(self.store.as_ref(), &path, bytes, &sha256).await?;
        Ok(ShuffleManifestRef {
            path: path.to_string(),
            sha256,
        })
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
