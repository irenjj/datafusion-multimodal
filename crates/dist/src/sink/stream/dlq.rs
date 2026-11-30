// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{
    AsArray, BooleanBuilder, RecordBatch, StringArray, StringBuilder, UInt64Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::concat;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use datafusion::arrow::ipc::{reader::StreamReader, writer::StreamWriter};
use datafusion::common::{Result, ScalarValue};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, expressions::Column};
use datafusion::physical_plan::{
    ExecutionPlan,
    sorts::sort::SortExec,
    stream::RecordBatchStreamAdapter,
    streaming::{PartitionStream, StreamingTableExec},
};
use datafusion::prelude::SessionConfig;
use futures::stream;

use crate::sink::routing::Failure;

const SORT_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const CHUNK_BYTES: usize = 1024 * 1024;
const MERGE_RESERVATION_BYTES: usize = 10 * 1024 * 1024;

/// Spool variable-width error payloads separately from the columns the sort
/// actually needs. The payload offset also orders ties by arrival.
pub(super) struct DlqSpool {
    schema: SchemaRef,
    index_schema: SchemaRef,
    index: StreamWriter<BufWriter<File>>,
    payload: BufWriter<File>,
    payload_len: u64,
    keys: Vec<ScalarValue>,
    columns: StringBuilder,
    offsets: Vec<u64>,
    index_bytes: usize,
    largest_key: usize,
    largest_index_batch: usize,
}

impl DlqSpool {
    pub(super) fn try_new(schema: &SchemaRef) -> Result<Self> {
        let index_schema = Arc::new(Schema::new(vec![
            schema.field(0).clone(),
            schema.field(1).clone(),
            Field::new("offset", DataType::UInt64, false),
        ]));
        Ok(Self {
            schema: Arc::clone(schema),
            index: StreamWriter::try_new(
                BufWriter::new(tempfile::tempfile()?),
                &index_schema,
            )?,
            index_schema,
            payload: BufWriter::new(tempfile::tempfile()?),
            payload_len: 0,
            keys: vec![],
            columns: StringBuilder::new(),
            offsets: vec![],
            index_bytes: 0,
            largest_key: 0,
            largest_index_batch: 0,
        })
    }

    pub(super) fn push(&mut self, failure: Failure<'_>) -> Result<()> {
        // Extract only one logical key. In particular a view or a nested key
        // must not leave the sort index pointing into an input batch's buffers.
        let key = ScalarValue::try_from_array(failure.key, failure.row)?.compacted();
        let bytes = key
            .size()
            .saturating_add(failure.column.len())
            .saturating_add(16);
        self.largest_key = self.largest_key.max(bytes);
        if !self.keys.is_empty() && self.index_bytes + bytes > CHUNK_BYTES {
            self.flush_index()?;
        }
        self.keys.push(key);
        self.columns.append_value(failure.column);
        self.offsets.push(self.payload_len);
        self.index_bytes += bytes;

        // The two fields come from Arrow Utf8 arrays, so each length fits in a u32.
        let code = failure.code.as_bytes();
        let message = failure.message.as_bytes();
        self.payload.write_all(&(code.len() as u32).to_le_bytes())?;
        self.payload
            .write_all(&(message.len() as u32).to_le_bytes())?;
        self.payload.write_all(&[u8::from(failure.retryable)])?;
        self.payload.write_all(code)?;
        self.payload.write_all(message)?;
        self.payload_len += (9 + code.len() + message.len()) as u64;
        Ok(())
    }

    fn flush_index(&mut self) -> Result<()> {
        if self.keys.is_empty() {
            return Ok(());
        }
        let keys = if matches!(self.schema.field(0).data_type(), DataType::Dictionary(..))
        {
            // Arrow concatenation merges repeated values within narrow dictionaries.
            let arrays = self
                .keys
                .drain(..)
                .map(|key| key.to_array())
                .collect::<Result<Vec<_>>>()?;
            let arrays = arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>();
            concat(&arrays)?
        } else {
            ScalarValue::iter_to_array(self.keys.drain(..))?
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&self.index_schema),
            vec![
                keys,
                Arc::new(self.columns.finish()),
                Arc::new(UInt64Array::from(std::mem::take(&mut self.offsets))),
            ],
        )?;
        self.largest_index_batch =
            self.largest_index_batch.max(batch.get_array_memory_size());
        self.index.write(&batch)?;
        self.index_bytes = 0;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<(SendableRecordBatchStream, DlqPayload)> {
        self.flush_index()?;
        let mut file = self
            .index
            .into_inner()?
            .into_inner()
            .map_err(|err| err.into_error())?;
        file.rewind()?;
        // An indivisible wide key raises the budget enough for a two-way merge
        // and associated sort/IPC workspace. Bound output rows by the same key.
        let memory = SORT_MEMORY_BYTES.max(
            MERGE_RESERVATION_BYTES
                .saturating_add(self.largest_index_batch.saturating_mul(8)),
        );
        let batch_size = (CHUNK_BYTES / self.largest_key.max(1)).clamp(1, 1024);
        let sorted = sort(
            self.index_schema,
            StreamReader::try_new_buffered(file, None)?,
            memory,
            batch_size,
        )?;
        self.payload.flush()?;
        let payload =
            BufReader::new(self.payload.into_inner().map_err(|err| err.into_error())?);
        Ok((
            sorted,
            DlqPayload {
                schema: self.schema,
                payload,
            },
        ))
    }
}

pub(super) struct DlqPayload {
    pub(super) schema: SchemaRef,
    payload: BufReader<File>,
}

impl DlqPayload {
    pub(super) fn read_chunk(
        &mut self,
        index: &RecordBatch,
        cursor: &mut usize,
    ) -> Result<RecordBatch> {
        let start = *cursor;
        let offsets = index.column(2).as_primitive::<UInt64Type>();
        let mut codes = Utf8Values::default();
        let mut messages = Utf8Values::default();
        let mut retryable = BooleanBuilder::new();
        while *cursor < index.num_rows() {
            self.payload.seek(SeekFrom::Start(offsets.value(*cursor)))?;
            let mut header = [0; 9];
            self.payload.read_exact(&mut header)?;
            let code = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
            let message = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            let bytes = codes.bytes.len() + messages.bytes.len() + code + message;
            if *cursor != start && bytes > CHUNK_BYTES {
                break;
            }
            // An oversized single payload travels alone, outside the sort's pool.
            codes.read(&mut self.payload, code)?;
            messages.read(&mut self.payload, message)?;
            retryable.append_value(header[8] != 0);
            *cursor += 1;
        }
        let len = *cursor - start;
        Ok(RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![
                index.column(0).slice(start, len),
                index.column(1).slice(start, len),
                Arc::new(codes.finish()?),
                Arc::new(messages.finish()?),
                Arc::new(retryable.finish()),
            ],
        )?)
    }
}

struct Utf8Values {
    offsets: Vec<i32>,
    bytes: Vec<u8>,
}

impl Default for Utf8Values {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            bytes: vec![],
        }
    }
}

impl Utf8Values {
    fn read(&mut self, source: &mut impl Read, len: usize) -> Result<()> {
        let start = self.bytes.len();
        self.bytes.resize(start + len, 0);
        source.read_exact(&mut self.bytes[start..])?;
        self.offsets.push(self.bytes.len() as i32);
        Ok(())
    }

    fn finish(self) -> Result<StringArray> {
        Ok(StringArray::try_new(
            OffsetBuffer::new(self.offsets.into()),
            self.bytes.into(),
            None,
        )?)
    }
}

#[derive(Debug)]
struct SortInput {
    schema: SchemaRef,
    reader: Mutex<Option<StreamReader<BufReader<File>>>>,
}

impl PartitionStream for SortInput {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let reader = self.reader.lock().unwrap().take().expect("one DLQ input");
        let batches = stream::iter(reader.map(|batch| batch.map_err(Into::into)));
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            batches,
        ))
    }
}

fn sort(
    schema: SchemaRef,
    reader: StreamReader<BufReader<File>>,
    memory: usize,
    batch_size: usize,
) -> Result<SendableRecordBatchStream> {
    let order = LexOrdering::new([0, 1, 2].map(|index| {
        PhysicalSortExpr::new(
            Arc::new(Column::new(schema.field(index).name(), index)),
            Default::default(),
        )
    }))
    .expect("DLQ has three sort columns");
    let input = Arc::new(SortInput {
        schema: Arc::clone(&schema),
        reader: Mutex::new(Some(reader)),
    });
    let input = StreamingTableExec::try_new(schema, vec![input], None, [], false, None)?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(memory, 1.0)
        .build()?;
    let ctx = TaskContext::default()
        .with_runtime(Arc::new(runtime))
        .with_session_config(
            SessionConfig::new()
                .with_batch_size(batch_size)
                .with_sort_spill_reservation_bytes(MERGE_RESERVATION_BYTES),
        );
    SortExec::new(order, Arc::new(input)).execute(0, Arc::new(ctx))
}
