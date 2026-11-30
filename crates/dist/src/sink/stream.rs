// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, plan_err};
use futures::{Stream, TryStreamExt};

use super::{
    ArtifactFiles, AttemptArtifact, DATA_FILE, DLQ_FILE, ParquetSplitSink, add_rows,
    attempt_path,
};
use crate::Split;

mod dlq;
mod parquet;

use dlq::DlqSpool;
#[cfg(test)]
pub(super) use parquet::INCOMPLETE_PARQUET;
use parquet::ParquetUpload;

#[derive(Default)]
struct RowCounts {
    data: u64,
    dlq: u64,
    dlq_by_code: BTreeMap<String, u64>,
}

impl ParquetSplitSink {
    pub(crate) async fn write_attempt_stream(
        &self,
        split: &Split,
        input: impl Stream<Item = Result<RecordBatch>> + Send + Unpin,
        observe: impl FnMut(&RecordBatch) -> Result<()> + Send,
    ) -> Result<AttemptArtifact> {
        self.validate_split(split)?;
        let store = self.store.as_ref();
        let data_rel_path = attempt_path(split.split_id, split.attempt_id, DATA_FILE);
        let dlq_rel_path = attempt_path(split.split_id, split.attempt_id, DLQ_FILE);
        let mut data = ParquetUpload::try_new(
            store,
            self.stage_path(&data_rel_path),
            self.routing.data_schema(),
        )?;
        let mut dlq = None;
        let mut rows = RowCounts::default();

        let result = async {
            let failures = self.ingest(input, observe, &mut data, &mut rows).await?;
            if let Some(failures) = failures {
                let (mut sorted, mut payload) = failures.finish()?;
                let file = dlq.insert(ParquetUpload::try_new(
                    store,
                    self.stage_path(&dlq_rel_path),
                    &payload.schema,
                )?);
                while let Some(index) = sorted.try_next().await? {
                    let mut cursor = 0;
                    while cursor < index.num_rows() {
                        let batch = payload.read_chunk(&index, &mut cursor)?;
                        file.write(&batch).await?;
                    }
                }
                file.seal(None).await?;
            }
            let dlq_sha256 = dlq.as_ref().map(ParquetUpload::checksum);
            data.seal(dlq_sha256.as_deref()).await?;
            let artifact = AttemptArtifact {
                split_id: split.split_id,
                attempt_id: split.attempt_id,
                plan_fingerprint: self.plan_fingerprint.clone(),
                split_fingerprint: split.fingerprint.clone(),
                files: ArtifactFiles {
                    data_rel_path,
                    data_sha256: data.checksum(),
                    data_bytes: data.len(),
                    output_rows: rows.data,
                    dlq_rel_path: dlq.as_ref().map(|_| dlq_rel_path),
                    dlq_sha256,
                    dlq_rows: rows.dlq,
                    dlq_by_code: rows.dlq_by_code,
                },
            };

            // The data footer fixes the expected DLQ checksum before publication.
            data.publish(&artifact.files.data_sha256).await?;
            if let Some((file, hash)) =
                dlq.as_mut().zip(artifact.files.dlq_sha256.as_deref())
            {
                file.publish(hash).await?;
            }
            Ok(artifact)
        }
        .await;

        // Await aborts on errors and on exact replay. Drop also covers cancellation
        // of the attempt future while an object store operation is pending.
        data.abort().await;
        if let Some(file) = &mut dlq {
            file.abort().await;
        }
        result
    }

    async fn ingest(
        &self,
        mut input: impl Stream<Item = Result<RecordBatch>> + Unpin,
        mut observe: impl FnMut(&RecordBatch) -> Result<()>,
        data: &mut ParquetUpload<'_>,
        rows: &mut RowCounts,
    ) -> Result<Option<DlqSpool>> {
        let mut failures = None;
        while let Some(batch) = input.try_next().await? {
            if batch.schema_ref() != &self.input_schema {
                return plan_err!("Attempt output schema differs from its stage");
            }
            // Shuffle sees the original batch, including envelopes and failed rows.
            observe(&batch)?;
            let routed = self.routing.route(batch, |failure| {
                add_rows(&mut rows.dlq, 1)?;
                if let Some(count) = rows.dlq_by_code.get_mut(failure.code) {
                    add_rows(count, 1)?;
                } else {
                    rows.dlq_by_code.insert(failure.code.to_owned(), 1);
                }
                let spool = match &mut failures {
                    Some(spool) => spool,
                    None => failures.insert(DlqSpool::try_new(
                        self.routing.dlq_schema().expect("DLQ routing has a schema"),
                    )?),
                };
                spool.push(failure)
            })?;
            add_rows(&mut rows.data, routed.num_rows() as u64)?;
            data.write(&routed).await?;
        }
        Ok(failures)
    }
}
