// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::fmt::{self, Debug, Formatter};
use std::io::{self, Read};
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::ipc::{MessageHeader, root_as_message};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    Result, exec_datafusion_err, exec_err, plan_datafusion_err, plan_err,
};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, LexOrdering, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion_proto::physical_plan::{
    DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter, PhysicalExtensionCodec,
    PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
    from_proto::parse_physical_sort_exprs,
};
use datafusion_proto::protobuf::PhysicalSortExprNode;
use futures::{StreamExt, TryStreamExt, stream};
use object_store::path::Path;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use super::{
    IPC_END, ShuffleManifest, ShuffleManifestRef, ShufflePartitioning,
    ShuffleSplitCheckpoint, checksum,
};
use crate::sink::stage_path;
use crate::{ExtensionOperatorPolicy, NamedPhysicalExtensionCodec};

const VERSION: u32 = 1;

/// Prepared worker-side input. Loading verifies the manifest before synchronous
/// physical-plan decoding, and reads share one range-request concurrency limit.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct ShuffleStageReader {
    store: Arc<dyn ObjectStore>,
    reference: ShuffleManifestRef,
    manifest: Arc<ShuffleManifest>,
    stage_root: Path,
    read_concurrency: usize,
    permits: Arc<Semaphore>,
}

impl ShuffleStageReader {
    /// Fetch and authenticate the referenced manifest using the worker's store.
    pub async fn load(
        store: Arc<dyn ObjectStore>,
        reference: ShuffleManifestRef,
        read_concurrency: usize,
    ) -> Result<Self> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&read_concurrency) {
            return plan_err!(
                "Shuffle read concurrency must be in 1..={}",
                Semaphore::MAX_PERMITS
            );
        }
        let path = reference.path()?;
        let bytes = store.get(&path).await?.bytes().await?;
        if checksum(&bytes) != reference.sha256 {
            return exec_err!("Shuffle manifest checksum does not match at {path}");
        }
        let manifest = ShuffleManifest::decode(&path, &bytes)?;
        let stage_root = path.parent().expect("shuffle manifest has a filename");
        Ok(Self {
            store,
            reference,
            manifest: Arc::new(manifest),
            stage_root,
            read_concurrency,
            permits: Arc::new(Semaphore::new(read_concurrency)),
        })
    }

    /// Return the verified manifest.
    pub fn manifest(&self) -> &ShuffleManifest {
        &self.manifest
    }

    pub(crate) fn ordering(&self, ctx: &TaskContext) -> Result<Option<LexOrdering>> {
        let order = self
            .manifest
            .ordering
            .iter()
            .map(|bytes| {
                PhysicalSortExprNode::decode(bytes.as_slice()).map_err(|error| {
                    exec_datafusion_err!("Invalid shuffle ordering: {error}")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let decode_ctx =
            PhysicalPlanDecodeContext::new(ctx, &DefaultPhysicalExtensionCodec {});
        Ok(LexOrdering::new(parse_physical_sort_exprs(
            &order,
            &decode_ctx,
            &self.manifest.schema,
            &DefaultPhysicalProtoConverter {},
        )?))
    }

    pub(crate) fn read(
        &self,
        partition_id: usize,
        winner: Option<usize>,
    ) -> SendableRecordBatchStream {
        let reader = self.clone();
        let schema = Arc::clone(&self.manifest.schema);
        let indices = match winner {
            Some(index) => index..(index + 1).min(self.manifest.winners.len()),
            None => 0..self.manifest.winners.len(),
        };
        let futures = stream::iter(indices).filter_map(move |index| {
            let reader = reader.clone();
            async move {
                (reader.manifest.winners[index].partitions[partition_id].len != 0)
                    .then_some(async move {
                        reader
                            .fetch(&reader.manifest.winners[index], partition_id)
                            .await
                            .map(stream::iter)
                    })
            }
        });
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures.buffered(self.read_concurrency).try_flatten(),
        ))
    }

    async fn fetch(
        &self,
        winner: &ShuffleSplitCheckpoint,
        partition: usize,
    ) -> Result<impl Iterator<Item = Result<RecordBatch>> + Send + use<>> {
        let range = &winner.partitions[partition];
        let relative = winner
            .segments
            .first()
            .map_or(winner.object_path.as_str(), |segment| {
                segment.object_path.as_str()
            });
        let path = stage_path(&self.stage_root, relative);
        let mut buffers = Vec::with_capacity(range.slices.len().max(1));
        if winner.segments.is_empty() {
            buffers.push(
                self.fetch_range(
                    &path,
                    range.offset..range.offset + range.len,
                    winner.total_len,
                    &range.sha256,
                    partition,
                )
                .await?,
            );
        } else {
            let mut hash = Sha256::new();
            for slice in &range.slices {
                let object = &winner.segments[slice.segment_idx];
                let object_path = stage_path(&self.stage_root, &object.object_path);
                let bytes = self
                    .fetch_range(
                        &object_path,
                        slice.offset..slice.offset + slice.len,
                        object.len,
                        &slice.sha256,
                        partition,
                    )
                    .await?;
                hash.update(bytes.as_slice());
                buffers.push(bytes);
            }
            if hex::encode(hash.finalize()) != range.sha256 {
                return exec_err!(
                    "Shuffle bucket checksum does not match at {path} partition {partition}"
                );
            }
        }
        let bytes = IpcBytes {
            buffers: buffers.into(),
            ..Default::default()
        };
        check_ipc_rows(bytes.clone(), range.len, range.rows)?;
        let mut stream = StreamReader::try_new(bytes, None)?;
        if stream.schema() != self.manifest.schema {
            return exec_err!(
                "Shuffle IPC schema mismatch at {path} partition {partition}"
            );
        }
        let mut remaining = range.rows;
        let len = range.len;
        let mut finished = false;
        Ok(std::iter::from_fn(move || {
            if finished {
                return None;
            }
            let result = match stream.next() {
                Some(Ok(batch)) => {
                    if let Some(left) = remaining.checked_sub(batch.num_rows() as u64) {
                        remaining = left;
                        return Some(Ok(batch));
                    }
                    exec_err!(
                        "Shuffle IPC decoded too many rows at {path} partition {partition}"
                    )
                }
                Some(Err(error)) => Err(error.into()),
                None if remaining != 0 || stream.get_ref().position != len => {
                    exec_err!(
                        "Shuffle IPC row count or stream length mismatch at {path} partition {partition}"
                    )
                }
                None => {
                    finished = true;
                    return None;
                }
            };
            finished = true;
            Some(result)
        }))
    }

    async fn fetch_range(
        &self,
        path: &Path,
        bytes: Range<u64>,
        object_len: u64,
        sha256: &str,
        partition: usize,
    ) -> Result<Buffer> {
        let len = bytes.end - bytes.start;
        let permit = self.permits.acquire().await.map_err(|error| {
            exec_datafusion_err!("Shuffle range concurrency limiter closed: {error}")
        })?;
        let options = GetOptions::new().with_range(Some(bytes.clone()));
        let result = self.store.get_opts(path, options).await?;
        if result.meta.location != *path
            || result.meta.size != object_len
            || result.range != bytes
        {
            return exec_err!(
                "Shuffle object or range length does not match at {path} partition {partition}"
            );
        }
        let bytes = result.bytes().await?;
        drop(permit);
        if bytes.len() as u64 != len || checksum(&bytes) != sha256 {
            return exec_err!(
                "Shuffle range length or checksum does not match at {path} partition {partition}"
            );
        }
        Ok(bytes.into())
    }
}

// Present the verified slices as one byte stream. IPC readers can read across a
// slice boundary without allocating another copy of the full bucket.
#[derive(Clone, Default)]
struct IpcBytes {
    buffers: Arc<[Buffer]>,
    index: usize,
    offset: usize,
    position: u64,
}

impl IpcBytes {
    fn available(&self) -> &[u8] {
        self.buffers
            .get(self.index)
            .map_or(&[], |buffer| &buffer[self.offset..])
    }

    fn advance(&mut self, count: usize) {
        self.offset += count;
        self.position += count as u64;
        if self
            .buffers
            .get(self.index)
            .is_some_and(|current| self.offset == current.len())
        {
            self.index += 1;
            self.offset = 0;
        }
    }

    fn skip_body(&mut self, mut len: u64) -> Result<()> {
        while len != 0 {
            let count = len.min(self.available().len() as u64) as usize;
            if count == 0 {
                return exec_err!("Truncated shuffle IPC message body");
            }
            self.advance(count);
            len -= count as u64;
        }
        Ok(())
    }
}

impl Read for IpcBytes {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let bytes = self.available();
        let count = bytes.len().min(output.len());
        output[..count].copy_from_slice(&bytes[..count]);
        self.advance(count);
        Ok(count)
    }
}

// Check row counts from IPC message metadata before emitting anything, including
// when SortPreservingMerge stops polling a matched range after reaching Top-K.
fn check_ipc_rows(mut bytes: IpcBytes, total_len: u64, expected: u64) -> Result<()> {
    let mut rows = 0_u64;
    let mut metadata = Vec::new();
    loop {
        let mut prefix = [0; 8];
        bytes
            .read_exact(&mut prefix)
            .map_err(|_| exec_datafusion_err!("Truncated shuffle IPC message prefix"))?;
        if prefix == IPC_END {
            if bytes.position != total_len || rows != expected {
                return exec_err!(
                    "Shuffle IPC row count or stream length mismatch, expected {expected} rows, found {rows}"
                );
            }
            return Ok(());
        }
        if prefix[..4] != IPC_END[..4] {
            return exec_err!("Invalid shuffle IPC continuation marker");
        }
        let len =
            u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
        if len as u64 > total_len - bytes.position {
            return exec_err!("Truncated shuffle IPC metadata");
        }
        metadata
            .try_reserve(len.saturating_sub(metadata.len()))
            .map_err(|error| {
                exec_datafusion_err!("Cannot allocate shuffle IPC metadata: {error}")
            })?;
        metadata.resize(len, 0);
        bytes.read_exact(&mut metadata)?;
        let message = root_as_message(&metadata).map_err(|error| {
            exec_datafusion_err!("Invalid shuffle IPC metadata: {error}")
        })?;
        if message.header_type() == MessageHeader::RecordBatch {
            let count = message
                .header_as_record_batch()
                .and_then(|batch| u64::try_from(batch.length()).ok())
                .ok_or_else(|| {
                    exec_datafusion_err!("Invalid shuffle IPC batch row count")
                })?;
            rows = rows
                .checked_add(count)
                .ok_or_else(|| exec_datafusion_err!("Shuffle IPC row count overflow"))?;
        }
        let body = u64::try_from(message.bodyLength()).map_err(|_| {
            exec_datafusion_err!("Invalid shuffle IPC message body length")
        })?;
        bytes.skip_body(body)?;
    }
}

/// Reads one bucket. Ordered input exposes one partition per winner, allowing
/// `SortPreservingMergeExec` to merge the independently sorted streams.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct ShufflePartitionExec {
    reader: ShuffleStageReader,
    partition_id: usize,
    ordered: bool,
    properties: Arc<PlanProperties>,
}

impl ShufflePartitionExec {
    /// Bind a bucket from an authenticated manifest. The task context resolves sort expressions.
    pub fn try_new(
        reader: ShuffleStageReader,
        partition_id: usize,
        ctx: &TaskContext,
    ) -> Result<Self> {
        let ordering = reader.ordering(ctx)?;
        Self::new(reader, partition_id, ordering)
    }

    pub(crate) fn new(
        reader: ShuffleStageReader,
        partition_id: usize,
        ordering: Option<LexOrdering>,
    ) -> Result<Self> {
        if partition_id >= reader.manifest.partitions {
            return plan_err!(
                "Shuffle partition {partition_id} exceeds {} buckets",
                reader.manifest.partitions
            );
        }
        let ordered = ordering.is_some();
        let count = if ordered {
            reader.manifest.winners.len().max(1)
        } else {
            1
        };
        let properties = leaf_properties(
            Arc::clone(&reader.manifest.schema),
            Partitioning::UnknownPartitioning(count),
            ordering,
        );
        Ok(Self {
            reader,
            partition_id,
            ordered,
            properties,
        })
    }
}

impl DisplayAs for ShufflePartitionExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ShufflePartitionExec: bucket={}, ordered={}",
            self.partition_id, self.ordered
        )
    }
}

impl ExecutionPlan for ShufflePartitionExec {
    fn name(&self) -> &str {
        "ShufflePartitionExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        no_children(self, &children)
    }

    fn execute(
        &self,
        partition: usize,
        _: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition >= self.properties.partitioning.partition_count() {
            return exec_err!(
                "Invalid ShufflePartitionExec output partition {partition}"
            );
        }
        Ok(self
            .reader
            .read(self.partition_id, self.ordered.then_some(partition)))
    }
}

/// Provides the one-bucket build materialization to a probe task.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct BroadcastStageExec(ShufflePartitionExec);

impl BroadcastStageExec {
    /// Bind the verified gather manifest for the build side.
    pub fn try_new(reader: ShuffleStageReader) -> Result<Self> {
        if reader.manifest.partitioning != ShufflePartitioning::Gather
            || !reader.manifest.ordering.is_empty()
        {
            return plan_err!("BroadcastStageExec requires an unordered gather manifest");
        }
        Ok(Self(ShufflePartitionExec::new(reader, 0, None)?))
    }
}

impl DisplayAs for BroadcastStageExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("BroadcastStageExec")
    }
}

impl ExecutionPlan for BroadcastStageExec {
    fn name(&self) -> &str {
        "BroadcastStageExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.0.properties()
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        no_children(self, &children)
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.0.execute(partition, ctx)
    }
}

pub(crate) fn no_children<T: ExecutionPlan + 'static>(
    node: Arc<T>,
    children: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    if !children.is_empty() {
        return plan_err!("{} requires no children", node.name());
    }
    Ok(node)
}

pub(crate) fn leaf_properties(
    schema: SchemaRef,
    partitioning: Partitioning,
    ordering: Option<LexOrdering>,
) -> Arc<PlanProperties> {
    Arc::new(PlanProperties::new(
        EquivalenceProperties::new_with_orderings(schema, ordering),
        partitioning,
        EmissionType::Incremental,
        Boundedness::Bounded,
    ))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadPayload {
    manifest: ShuffleManifestRef,
    partition_id: usize,
}

impl ReadPayload {
    fn encode(node: &ShufflePartitionExec) -> Result<Option<(u32, Vec<u8>)>> {
        let payload = Self {
            manifest: node.reader.reference.clone(),
            partition_id: node.partition_id,
        };
        let bytes = serde_json::to_vec(&payload).map_err(|error| {
            plan_datafusion_err!("Cannot encode shuffle read: {error}")
        })?;
        Ok(Some((VERSION, bytes)))
    }
}

/// Named codec for `df.dist.shuffle_read` v1. Supply the referenced manifests
/// on each worker before decoding. An empty codec can still encode plans.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Default)]
#[doc(hidden)]
pub struct ShuffleReadCodec {
    readers: BTreeMap<ShuffleManifestRef, ShuffleStageReader>,
}

impl ShuffleReadCodec {
    /// Build a registry scoped to the worker's authenticated manifest inputs.
    pub fn new(readers: impl IntoIterator<Item = ShuffleStageReader>) -> Result<Self> {
        let mut registry = BTreeMap::new();
        for reader in readers {
            if registry.insert(reader.reference.clone(), reader).is_some() {
                return plan_err!("Duplicate prepared shuffle manifest");
            }
        }
        Ok(Self { readers: registry })
    }

    fn resolve(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
    ) -> Result<(ShuffleStageReader, usize)> {
        if version != VERSION || !inputs.is_empty() {
            return plan_err!("Shuffle read requires version {VERSION} and no children");
        }
        let payload: ReadPayload = serde_json::from_slice(payload)
            .map_err(|error| plan_datafusion_err!("Invalid shuffle read: {error}"))?;
        let reader = self.readers.get(&payload.manifest).ok_or_else(|| {
            plan_datafusion_err!(
                "Missing prepared shuffle manifest '{}'",
                payload.manifest.path
            )
        })?;
        Ok((reader.clone(), payload.partition_id))
    }
}

fn leaf_policy(matches: bool) -> Option<ExtensionOperatorPolicy> {
    matches.then_some(ExtensionOperatorPolicy {
        map_only: false,
        speculation_allowed: true,
    })
}

impl NamedPhysicalExtensionCodec for ShuffleReadCodec {
    fn extension_name(&self) -> &str {
        "df.dist.shuffle_read"
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        leaf_policy(node.is::<ShufflePartitionExec>())
    }

    fn try_encode(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        node.downcast_ref::<ShufflePartitionExec>()
            .map_or(Ok(None), ReadPayload::encode)
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (reader, partition) = self.resolve(version, payload, inputs)?;
        Ok(Arc::new(ShufflePartitionExec::try_new(
            reader, partition, ctx,
        )?))
    }
}

/// Named codec for `df.dist.broadcast_read` v1.
///
/// # Public Only for Internal Use:
///
/// See the [API policy](https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis).
#[derive(Clone, Debug, Default)]
#[doc(hidden)]
pub struct BroadcastReadCodec(ShuffleReadCodec);

impl BroadcastReadCodec {
    /// Reuse the worker's prepared manifest registry.
    pub fn new(registry: ShuffleReadCodec) -> Self {
        Self(registry)
    }
}

impl NamedPhysicalExtensionCodec for BroadcastReadCodec {
    fn extension_name(&self) -> &str {
        "df.dist.broadcast_read"
    }

    fn operator_policy(
        &self,
        node: &dyn ExecutionPlan,
    ) -> Option<ExtensionOperatorPolicy> {
        leaf_policy(node.is::<BroadcastStageExec>())
    }

    fn try_encode(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Option<(u32, Vec<u8>)>> {
        node.downcast_ref::<BroadcastStageExec>()
            .map_or(Ok(None), |node| ReadPayload::encode(&node.0))
    }

    fn try_decode(
        &self,
        version: u32,
        payload: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        _: &TaskContext,
        _: &dyn PhysicalProtoConverterExtension,
        _: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (reader, partition) = self.0.resolve(version, payload, inputs)?;
        if partition != 0 {
            return plan_err!("BroadcastStageExec requires bucket zero");
        }
        Ok(Arc::new(BroadcastStageExec::try_new(reader)?))
    }
}
