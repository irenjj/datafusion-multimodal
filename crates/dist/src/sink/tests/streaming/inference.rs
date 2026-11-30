// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::File;
use std::pin::Pin;
use std::sync::Mutex;

use datafusion::arrow::array::{Array, AsArray};
use datafusion::physical_plan::collect;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_ai::llm::{
    CancellationToken, LlmBackend, LlmBackendError, LlmProviderRegistry, LlmRequest,
    LlmResponse, MockLlmBackend,
};
use datafusion_ai::session_context_with_ai_config;

use super::*;
use crate::{
    DagExecutor, DagOptions, DagPlan, DagTask, DistCodecs, LlmExecCodec, LocalWorker,
    ShufflePartitionExec, ShuffleStageReader, plan_dag,
    split_plan_for_distribution_with_codecs,
};

#[derive(Debug, Default)]
struct CountedLlm {
    calls: Mutex<Vec<usize>>,
    changed: Notify,
}

impl CountedLlm {
    fn len(&self) -> usize {
        self.calls.lock().unwrap().len()
    }

    fn assert_exactly_once(&self) {
        assert!(self.calls.lock().unwrap().iter().copied().eq(0..ROWS));
    }

    async fn check_stalled<T>(
        &self,
        gate: &UploadGate,
        mut write: Pin<&mut impl Future<Output = Result<T>>>,
    ) {
        gate.wait(write.as_mut()).await;
        let started = self.len();
        assert!((1..ROWS - 2).contains(&started));
        assert_eq!(gate.acknowledged.load(Relaxed), 1);
        // The AI driver can fill its single output slot and finish one request
        // while waiting to send. It must never drain the rest while storage stalls.
        let growing = async {
            while self.len() <= started + 2 {
                self.changed.notified().await;
            }
        };
        assert!(
            timeout(Duration::from_millis(100), async {
                tokio::select! {
                    _ = growing => panic!("inference exceeded its lookahead"),
                    result = &mut write => panic!("blocked attempt ended: {:?}", result.err()),
                }
            })
            .await
            .is_err()
        );
        println!(
            "inference while the second part was held: {started} -> {}/{}",
            self.len(),
            ROWS
        );
        gate.release.notify_one();
    }
}

#[async_trait::async_trait]
impl LlmBackend for CountedLlm {
    async fn generate(
        &self,
        request: LlmRequest,
        cancel: CancellationToken,
    ) -> std::result::Result<LlmResponse, LlmBackendError> {
        let [prompt] = request.prompts.as_slice() else {
            panic!("test requests one row at a time");
        };
        let id = prompt.parse::<usize>().unwrap();
        self.calls.lock().unwrap().push(id);
        self.changed.notify_one();
        if id.is_multiple_of(16) {
            Err(LlmBackendError::Permanent {
                status: None,
                message: "fixture failure".into(),
            })
        } else {
            MockLlmBackend.generate(request, cancel).await
        }
    }
}

struct Query {
    _dir: TempDir,
    ctx: SessionContext,
    llm: Arc<CountedLlm>,
    plan: Arc<dyn ExecutionPlan>,
    codecs: DistCodecs,
    options: SinkOptions,
}

impl Query {
    async fn new() -> Result<Self> {
        let dir = tempdir()?;
        let source = dir.path().join("source.parquet");
        let schema = large_schema();
        let mut writer =
            ArrowWriter::try_new(File::create(&source)?, schema.clone(), None)?;
        for first in (0..ROWS).step_by(4) {
            writer.write(&payload_batch(&schema, first..first + 4)?)?;
        }
        writer.close()?;

        let llm = Arc::new(CountedLlm::default());
        let registry = LlmProviderRegistry::default();
        registry.register("counted", llm.clone())?;
        let ctx = session_context_with_ai_config(
            SessionConfig::new()
                .with_batch_size(1)
                .with_target_partitions(1)
                .with_extension(Arc::new(registry)),
        );
        ctx.register_parquet(
            "source",
            source.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
        let plan = ctx.sql(r#"SELECT id, payload, llm(CAST(id AS VARCHAR), 'fixture',
            '{"provider":"counted","on_error":"envelope","inflight_limit":1,"batch_size":1,"max_retries":0}') AS answer
            FROM source"#).await?.create_physical_plan().await?;
        let mut codecs = DistCodecs::default();
        codecs.physical.register(Arc::new(LlmExecCodec::new()))?;
        Ok(Self {
            _dir: dir,
            ctx,
            llm,
            plan,
            codecs,
            options: SinkOptions {
                row_key: Some("id".into()),
            },
        })
    }
}

#[tokio::test]
async fn prepared_split_pauses_inference_and_commits_every_row_after_upload_resumes()
-> Result<()> {
    let gate = UploadGate::new(Stall::SecondPart);
    let fixture = fixture(&gate)?;
    let Query {
        ctx,
        llm,
        plan,
        codecs,
        options,
        _dir,
    } = Query::new().await?;
    let (stage, splits) = split_plan_for_distribution_with_codecs(plan, 0, &codecs)?;
    let [split] = splits.as_slice() else {
        panic!("one input file");
    };
    let sink = ParquetSplitSink::try_new(
        fixture.sink.store.clone(),
        &Path::from("map"),
        &stage,
        &options,
    )?;
    let stage = LocalWorker::with_context(ctx)
        .with_codecs(codecs)
        .prepare_stage(&stage)?;
    let mut failure = None;
    let mut write = Box::pin(stage.execute_split_to_parquet(split, &sink, &mut failure));
    llm.check_stalled(&gate, write.as_mut()).await;
    let (artifact, metrics) = timeout(DEADLINE, write)
        .await
        .expect("map attempt resumes")?;
    assert!(failure.is_none());
    llm.assert_exactly_once();
    assert_eq!(metrics.llm_requests, ROWS);
    assert_eq!(metrics.output_rows, ROWS);
    sink.commit_split_with_metrics(split, artifact, metrics)
        .await?;
    let manifest = sink.finalize_stage(&splits).await?;
    assert_eq!(manifest.dlq_rows, (ROWS / 16) as u64);
    assert_eq!(manifest.output_rows + manifest.dlq_rows, ROWS as u64);
    Ok(())
}

#[tokio::test]
async fn dag_materialization_backpressures_inference_and_shuffles_original_envelopes()
-> Result<()> {
    let gate = UploadGate::new(Stall::SecondPart);
    let fixture = fixture(&gate)?;
    let Query {
        ctx,
        llm,
        plan,
        codecs,
        options,
        _dir,
    } = Query::new().await?;
    let dag = plan_dag(&plan, &codecs, DagOptions::default())?;
    let fenced = dag
        .stages()
        .iter()
        .find(|stage| !stage.retryable())
        .unwrap();
    assert_eq!(fenced.task_count(), 1);
    let executor = DagExecutor::try_new(
        DagPlan::try_new(&dag, options)?,
        &ctx.task_ctx(),
        fixture.sink.store.clone(),
        Path::from("dag"),
        &codecs,
    )?;
    executor.start().await?;
    let task = DagTask {
        stage_id: fenced.id().0,
        task_id: 0,
        attempt_id: 0,
    };
    let mut failure = None;
    let mut write = Box::pin(executor.run_task(task, &mut failure));
    llm.check_stalled(&gate, write.as_mut()).await;
    let receipt = timeout(DEADLINE, write).await.expect("DAG task resumes")?;
    let error = executor.run_task(task, &mut None).await.unwrap_err();
    assert!(error.to_string().contains("already started"));
    executor.commit(receipt).await?;
    let result = executor.finalize(task.stage_id).await?;
    let manifest = result.manifest.unwrap();
    assert_eq!(manifest.llm_requests, ROWS);
    assert_eq!(manifest.dlq_rows, (ROWS / 16) as u64);
    assert_eq!(manifest.output_rows + manifest.dlq_rows, ROWS as u64);
    let reader =
        ShuffleStageReader::load(fixture.store.clone(), result.shuffle.unwrap(), 1)
            .await?;
    let shuffled = ShufflePartitionExec::try_new(reader, 0, &ctx.task_ctx())?;
    let mut next_id = 0_usize;
    for batch in collect(Arc::new(shuffled), ctx.task_ctx()).await? {
        let ids = batch
            .column(0)
            .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
        assert_eq!(
            batch.schema_ref().field(2).extension_type_name(),
            Some("df.ai_error")
        );
        let envelope = batch.column(2).as_struct();
        let code = envelope.column(1).as_string::<i32>();
        for (row, id) in ids.values().iter().enumerate() {
            assert_eq!(*id, next_id as i64);
            assert_eq!(code.is_valid(row), next_id.is_multiple_of(16));
            next_id += 1;
        }
    }
    assert_eq!(next_id, ROWS);
    llm.assert_exactly_once();
    Ok(())
}

#[tokio::test]
async fn large_dlq_reserves_its_own_key_and_preserves_wide_view_keys() -> Result<()> {
    use datafusion::arrow::array::{
        BooleanArray, StringArray, StringViewArray, StructArray,
    };
    use datafusion_ai::AiErrorType;

    let field = AiErrorType::new(DataType::Utf8).field("answer", true)?;
    let DataType::Struct(fields) = field.data_type() else {
        unreachable!()
    };
    let wide = "z".repeat(9 * 1024 * 1024);
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8View, false),
            field.clone(),
        ])),
        vec![
            Arc::new(StringViewArray::from(vec![wide.as_str(), "a", "a"])),
            Arc::new(StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(StringArray::new_null(3)),
                    Arc::new(StringArray::from(vec!["FIXTURE"; 3])),
                    Arc::new(StringArray::from(vec!["wide key", "first", "second"])),
                    Arc::new(BooleanArray::from(vec![false; 3])),
                ],
                None,
            )),
        ],
    )?;
    let gate = UploadGate::new(Stall::Complete);
    let mut fixture = Fixture::new(
        batch.schema(),
        &SinkOptions {
            row_key: Some("id".into()),
        },
    )?;
    fixture.sink.store = Arc::new(GatedStore {
        inner: fixture.store.clone(),
        gate: gate.clone(),
    });
    let split = fixture.split(0, 0);
    let mut write = Box::pin(
        fixture
            .sink
            .write_attempt(&split, std::slice::from_ref(&batch)),
    );
    gate.wait(write.as_mut()).await;
    let path = fixture.object(&attempt_path(0, 0, DLQ_FILE));
    assert_eq!(
        fixture.store.get(&path).await?.bytes().await?,
        INCOMPLETE_PARQUET
    );
    assert!(!put_create(fixture.store.as_ref(), &path, "old writer's DLQ").await?);
    assert!(
        fixture
            .sink
            .finalize_stage(std::slice::from_ref(&split))
            .await
            .is_err()
    );
    let data = fixture.batches(&attempt_path(0, 0, DATA_FILE)).await?;
    assert!(data.is_empty());

    gate.release.notify_one();
    let artifact = timeout(DEADLINE, write).await.expect("DLQ completes")?;
    let dlq = fixture.batches(&attempt_path(0, 0, DLQ_FILE)).await?;
    assert_eq!(
        dlq[0].schema_ref().field(0).data_type(),
        &DataType::Utf8View
    );
    let keys: Vec<_> = dlq
        .iter()
        .flat_map(|batch| batch.column(0).as_string_view().iter().flatten())
        .collect();
    let messages: Vec<_> = dlq
        .iter()
        .flat_map(|batch| batch.column(3).as_string::<i32>().iter().flatten())
        .collect();
    assert_eq!(keys, ["a", "a", &wide]);
    assert_eq!(messages, ["first", "second", "wide key"]);
    fixture.sink.commit_split(&split, artifact).await?;
    assert_eq!(fixture.sink.finalize_stage(&[split]).await?.dlq_rows, 3);
    Ok(())
}
