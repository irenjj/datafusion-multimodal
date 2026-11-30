// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::task::Poll;
use std::time::Duration;

use datafusion::arrow::array::BinaryBuilder;
use futures::{Stream, stream, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PutMultipartOptions, PutOptions, PutResult, UploadPart,
};
use tokio::sync::Notify;
use tokio::time::timeout;

use super::*;
use crate::sink::stream::INCOMPLETE_PARQUET;

#[cfg(feature = "ai")]
mod inference;

const ROWS: usize = 128;
const VALUE_BYTES: usize = 256 * 1024;
const DEADLINE: Duration = Duration::from_secs(30);

#[derive(Debug, PartialEq, Eq)]
enum Stall {
    SecondPart,
    Complete,
    BeforeReserve,
    LoseReserveAck,
}

#[derive(Debug)]
struct UploadGate {
    stall: Stall,
    entered: Notify,
    release: Notify,
    fail: AtomicBool,
    aborted: Notify,
    parts: AtomicUsize,
    acknowledged: AtomicUsize,
    completions: AtomicUsize,
    reservation_attempts: AtomicUsize,
}

impl UploadGate {
    fn new(stall: Stall) -> Arc<Self> {
        Arc::new(Self {
            stall,
            entered: Notify::new(),
            release: Notify::new(),
            fail: AtomicBool::new(false),
            aborted: Notify::new(),
            parts: AtomicUsize::new(0),
            acknowledged: AtomicUsize::new(0),
            completions: AtomicUsize::new(0),
            reservation_attempts: AtomicUsize::new(0),
        })
    }

    async fn wait<T>(
        &self,
        mut write: std::pin::Pin<&mut impl Future<Output = Result<T>>>,
    ) {
        timeout(DEADLINE, async {
            tokio::select! {
                _ = self.entered.notified() => (),
                result = &mut write => panic!("Attempt ended before upload blocked: {:?}", result.err()),
            }
        })
        .await
        .expect("upload reaches the gate");
    }
}

#[derive(Debug)]
struct GatedStore {
    inner: Arc<dyn ObjectStore>,
    gate: Arc<UploadGate>,
}

impl fmt::Display for GatedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GatedStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for GatedStore {
    async fn put_opts(
        &self,
        path: &Path,
        data: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        if self.gate.stall == Stall::BeforeReserve
            && data.content_length() == INCOMPLETE_PARQUET.len()
            && self.gate.reservation_attempts.fetch_add(1, Relaxed) == 0
        {
            self.gate.entered.notify_one();
            self.gate.release.notified().await;
        }
        let lose_ack = self.gate.stall == Stall::LoseReserveAck
            && data.content_length() == INCOMPLETE_PARQUET.len();
        let result = self.inner.put_opts(path, data, options).await?;
        if lose_ack {
            return Err(StoreError::Generic {
                store: "GatedStore",
                source: std::io::Error::other("lost reservation acknowledgement").into(),
            });
        }
        Ok(result)
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let upload = self.inner.put_multipart_opts(path, options).await?;
        Ok(Box::new(GatedUpload {
            upload,
            gate: Arc::clone(&self.gate),
        }))
    }

    async fn get_opts(
        &self,
        path: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(path, options).await
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }
}

#[derive(Debug)]
struct GatedUpload {
    upload: Box<dyn MultipartUpload>,
    gate: Arc<UploadGate>,
}

#[async_trait::async_trait]
impl MultipartUpload for GatedUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let gate = Arc::clone(&self.gate);
        let part = self.upload.put_part(data);
        Box::pin(async move {
            let index = gate.parts.fetch_add(1, Relaxed);
            if index == 1 && gate.stall == Stall::SecondPart {
                gate.entered.notify_one();
                gate.release.notified().await;
            }
            part.await?;
            gate.acknowledged.fetch_add(1, Relaxed);
            Ok(())
        })
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        if self.gate.completions.fetch_add(1, Relaxed) == 0
            && self.gate.stall == Stall::Complete
        {
            self.gate.entered.notify_one();
            self.gate.release.notified().await;
            if self.gate.fail.load(Relaxed) {
                return Err(StoreError::Generic {
                    store: "GatedStore",
                    source: std::io::Error::other("injected completion failure").into(),
                });
            }
        }
        self.upload.complete().await
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        let result = self.upload.abort().await;
        self.gate.aborted.notify_one();
        result
    }
}

fn large_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Binary, false),
    ]))
}

fn payload_batch(schema: &SchemaRef, ids: std::ops::Range<usize>) -> Result<RecordBatch> {
    let mut builder = BinaryBuilder::with_capacity(ids.len(), ids.len() * VALUE_BYTES);
    let mut payload = vec![0; VALUE_BYTES];
    for id in ids.clone() {
        payload[..8].copy_from_slice(&(id as u64).to_le_bytes());
        builder.append_value(&payload);
    }
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int64Array::from_iter_values(ids.map(|id| id as i64))),
            Arc::new(builder.finish()),
        ],
    )?)
}

fn fixture(gate: &Arc<UploadGate>) -> Result<Fixture> {
    let mut fixture = Fixture::new(large_schema(), &SinkOptions::default())?;
    fixture.sink.store = Arc::new(GatedStore {
        inner: fixture.store.clone(),
        gate: Arc::clone(gate),
    });
    Ok(fixture)
}

fn input(
    fixture: &Fixture,
    pulls: &AtomicUsize,
    eof: &AtomicBool,
    offset: usize,
) -> impl Stream<Item = Result<RecordBatch>> + Unpin + Send {
    stream::poll_fn(move |_| {
        let first = pulls.load(Relaxed);
        if first == ROWS {
            eof.store(true, Relaxed);
            return Poll::Ready(None);
        }
        let rows = 4;
        pulls.fetch_add(rows, Relaxed);
        Poll::Ready(Some(payload_batch(
            &fixture.stage.output_schema,
            first + offset..first + offset + rows,
        )))
    })
}

#[tokio::test]
async fn parquet_upload_acknowledges_a_part_before_eof_and_backpressures_the_stream()
-> Result<()> {
    let gate = UploadGate::new(Stall::SecondPart);
    let fixture = fixture(&gate)?;
    let split = fixture.split(0, 0);
    let pulls = AtomicUsize::new(0);
    let eof = AtomicBool::new(false);
    let mut write = Box::pin(fixture.sink.write_attempt_stream(
        &split,
        input(&fixture, &pulls, &eof, 0),
        |_| Ok(()),
    ));
    gate.wait(write.as_mut()).await;
    let before = pulls.load(Relaxed);
    assert!((1..ROWS).contains(&before));
    assert!(!eof.load(Relaxed));
    assert_eq!(gate.acknowledged.load(Relaxed), 1);
    for _ in 0..5 {
        assert!(futures::poll!(&mut write).is_pending());
        assert_eq!(pulls.load(Relaxed), before);
    }
    assert!(fixture.sink.read_checkpoint(&split).await?.is_none());
    let data = fixture.object(&attempt_path(0, 0, DATA_FILE));
    assert!(matches!(
        fixture.store.head(&data).await,
        Err(StoreError::NotFound { .. })
    ));
    gate.release.notify_one();
    let artifact = timeout(DEADLINE, write).await.expect("upload resumes")?;
    assert!(eof.load(Relaxed));
    assert_eq!(artifact.files.output_rows, ROWS as u64);
    let batches = fixture.batches(&artifact.files.data_rel_path).await?;
    let ids: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert!(ids.into_iter().eq(0..ROWS as i64));
    fixture.sink.commit_split(&split, artifact).await?;
    assert_eq!(
        fixture.sink.finalize_stage(&[split]).await?.output_rows,
        ROWS as u64
    );
    println!(
        "first part acknowledged and second held after pulling {before}/{ROWS} rows"
    );
    Ok(())
}

#[tokio::test]
async fn dropping_blocked_attempt_aborts_parts_and_a_new_attempt_can_commit() -> Result<()>
{
    let gate = UploadGate::new(Stall::SecondPart);
    let fixture = fixture(&gate)?;
    let split = fixture.split(1, 0);
    let pulls = AtomicUsize::new(0);
    let eof = AtomicBool::new(false);
    let mut write = Box::pin(fixture.sink.write_attempt_stream(
        &split,
        input(&fixture, &pulls, &eof, 0),
        |_| Ok(()),
    ));
    gate.wait(write.as_mut()).await;
    drop(write);
    timeout(DEADLINE, gate.aborted.notified())
        .await
        .expect("multipart abort on drop");
    assert!(!eof.load(Relaxed));
    assert_eq!(gate.completions.load(Relaxed), 0);
    assert!(fixture.sink.read_checkpoint(&split).await?.is_none());
    assert!(
        fixture
            .store
            .list(Some(&fixture.object("attempts")))
            .try_next()
            .await?
            .is_none()
    );
    let retry = fixture.split(1, 1);
    let artifact = fixture
        .sink
        .write_attempt_stream(
            &retry,
            input(&fixture, &AtomicUsize::new(0), &AtomicBool::new(false), 0),
            |_| Ok(()),
        )
        .await?;
    fixture.sink.commit_split(&retry, artifact).await?;
    let manifest = fixture.sink.finalize_stage(&[split]).await?;
    assert_eq!(manifest.splits[0].winning_attempt_id, 1);
    assert_eq!(manifest.output_rows, ROWS as u64);
    Ok(())
}

#[tokio::test]
async fn failed_completion_leaves_no_winner_and_fences_concurrent_same_id() -> Result<()>
{
    let gate = UploadGate::new(Stall::Complete);
    let fixture = fixture(&gate)?;
    let split = fixture.split(1, 0);
    let pulls = AtomicUsize::new(0);
    let eof = AtomicBool::new(false);
    let mut write = Box::pin(fixture.sink.write_attempt_stream(
        &split,
        input(&fixture, &pulls, &eof, 0),
        |_| Ok(()),
    ));
    gate.wait(write.as_mut()).await;
    let path = fixture.object(&attempt_path(1, 0, DATA_FILE));
    assert_eq!(
        fixture.store.get(&path).await?.bytes().await?,
        INCOMPLETE_PARQUET
    );
    let small = payload_batch(&fixture.stage.output_schema, 0..1)?;
    let (legacy, bytes) = legacy_artifact(&fixture, &split, &small)?;
    assert!(!put_create(fixture.store.as_ref(), &path, bytes).await?);
    assert!(fixture.sink.commit_split(&split, legacy).await.is_err());
    let other = fixture
        .sink
        .write_attempt(&split, &[small])
        .await
        .unwrap_err();
    assert!(other.to_string().contains("checksum"), "{other}");
    assert!(
        fixture
            .sink
            .finalize_stage(std::slice::from_ref(&split))
            .await
            .is_err()
    );
    assert_eq!(gate.completions.load(Relaxed), 1);
    gate.fail.store(true, Relaxed);
    gate.release.notify_one();
    let error = timeout(DEADLINE, write)
        .await
        .expect("completion returns")
        .unwrap_err();
    assert!(error.to_string().contains("injected completion failure"));
    assert!(fixture.sink.read_checkpoint(&split).await?.is_none());
    let pending = fixture
        .sink
        .resume_filter(std::slice::from_ref(&split))
        .await?;
    assert_eq!(pending[0].attempt_id, 1);
    let retry = &pending[0];
    let artifact = fixture
        .sink
        .write_attempt_stream(
            retry,
            input(&fixture, &AtomicUsize::new(0), &AtomicBool::new(false), 0),
            |_| Ok(()),
        )
        .await?;
    let repeated = fixture
        .sink
        .write_attempt_stream(
            retry,
            input(&fixture, &AtomicUsize::new(0), &AtomicBool::new(false), 0),
            |_| Ok(()),
        )
        .await?;
    assert_eq!(artifact, repeated);
    assert_eq!(gate.completions.load(Relaxed), 2);
    fixture.sink.commit_split(retry, artifact).await?;
    fixture.sink.finalize_stage(&[split]).await?;
    let gc =
        crate::gc_stage(fixture.store.clone(), &fixture.sink.stage_root, false).await?;
    assert_eq!(gc.deleted_objects, 1);
    assert_eq!(gc.retained_objects, 3);
    Ok(())
}

fn legacy_artifact(
    fixture: &Fixture,
    split: &Split,
    batch: &RecordBatch,
) -> Result<(AttemptArtifact, Vec<u8>)> {
    let bytes = encode_parquet(&batch.schema(), std::slice::from_ref(batch), None)?;
    Ok((
        AttemptArtifact {
            split_id: split.split_id,
            attempt_id: split.attempt_id,
            plan_fingerprint: fixture.stage.plan_fingerprint.clone(),
            split_fingerprint: split.fingerprint.clone(),
            files: ArtifactFiles {
                data_rel_path: attempt_path(split.split_id, split.attempt_id, DATA_FILE),
                data_sha256: checksum(&bytes),
                data_bytes: bytes.len() as u64,
                output_rows: batch.num_rows() as u64,
                dlq_rel_path: None,
                dlq_sha256: None,
                dlq_rows: 0,
                dlq_by_code: BTreeMap::new(),
            },
        },
        bytes,
    ))
}

#[tokio::test]
async fn legacy_writer_can_publish_before_multipart_reserves_the_same_key() -> Result<()>
{
    let gate = UploadGate::new(Stall::BeforeReserve);
    let fixture = fixture(&gate)?;
    let split = fixture.split(0, 0);
    let pulls = AtomicUsize::new(0);
    let eof = AtomicBool::new(false);
    let mut write = Box::pin(fixture.sink.write_attempt_stream(
        &split,
        input(&fixture, &pulls, &eof, 0),
        |_| Ok(()),
    ));
    gate.wait(write.as_mut()).await;
    let small = payload_batch(&fixture.stage.output_schema, 0..1)?;
    let (legacy, bytes) = legacy_artifact(&fixture, &split, &small)?;
    let path = fixture.object(&legacy.files.data_rel_path);
    assert!(put_create(fixture.store.as_ref(), &path, bytes.clone()).await?);
    fixture.sink.commit_split(&split, legacy).await?;
    let manifest = fixture
        .sink
        .finalize_stage(std::slice::from_ref(&split))
        .await?;
    gate.release.notify_one();
    let error = timeout(DEADLINE, write)
        .await
        .expect("reservation returns")
        .unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
    assert_eq!(gate.completions.load(Relaxed), 0);
    assert_eq!(fixture.store.get(&path).await?.bytes().await?, bytes);
    assert_eq!(fixture.sink.finalize_stage(&[split]).await?, manifest);
    Ok(())
}

#[tokio::test]
async fn lost_reservation_ack_never_authorizes_completion_or_takeover() -> Result<()> {
    let gate = UploadGate::new(Stall::LoseReserveAck);
    let fixture = fixture(&gate)?;
    let split = fixture.split(0, 0);
    for expected in ["lost reservation acknowledgement", "checksum"] {
        let error = fixture
            .sink
            .write_attempt_stream(
                &split,
                input(&fixture, &AtomicUsize::new(0), &AtomicBool::new(false), 0),
                |_| Ok(()),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(gate.completions.load(Relaxed), 0);
    }
    let path = fixture.object(&attempt_path(0, 0, DATA_FILE));
    assert_eq!(
        fixture.store.get(&path).await?.bytes().await?,
        INCOMPLETE_PARQUET
    );
    assert!(fixture.sink.read_checkpoint(&split).await?.is_none());
    Ok(())
}

#[tokio::test]
async fn empty_stream_publishes_a_parquet_footer_with_the_stage_schema() -> Result<()> {
    let fixture = Fixture::plain()?;
    let split = fixture.split(1, 0);
    let artifact = fixture.sink.write_attempt(&split, &[]).await?;
    let object = fixture
        .store
        .get(&fixture.object(&artifact.files.data_rel_path))
        .await?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(object.bytes().await?)?;
    assert_eq!(reader.schema(), &fixture.stage.output_schema);
    assert_eq!(reader.metadata().file_metadata().num_rows(), 0);
    assert!(artifact.files.dlq_rel_path.is_none());
    fixture.sink.commit_split(&split, artifact).await?;
    assert_eq!(fixture.sink.finalize_stage(&[split]).await?.output_rows, 0);
    Ok(())
}
