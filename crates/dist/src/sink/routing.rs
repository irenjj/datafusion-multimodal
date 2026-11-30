// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::Array;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, plan_err};

use super::SinkOptions;

#[derive(Debug)]
pub(super) enum Routing {
    Plain(SchemaRef),
    #[cfg(feature = "ai")]
    Envelopes(EnvelopeRouting),
}

#[derive(Clone, Copy)]
pub(in crate::sink) struct Failure<'a> {
    pub(super) key: &'a dyn Array,
    pub(super) row: usize,
    pub(super) column: &'a str,
    pub(super) code: &'a str,
    pub(super) message: &'a str,
    pub(super) retryable: bool,
}

impl Routing {
    pub(super) fn try_new(schema: SchemaRef, options: &SinkOptions) -> Result<Self> {
        #[cfg(feature = "ai")]
        if let Some(routing) = EnvelopeRouting::try_new(&schema, options)? {
            return Ok(Self::Envelopes(routing));
        }
        #[cfg(not(feature = "ai"))]
        {
            let _ = options;
            if schema
                .fields()
                .iter()
                .any(|field| field.extension_type_name() == Some("df.ai_error"))
            {
                return plan_err!("Routing df.ai_error requires the ai feature");
            }
        }
        Ok(Self::Plain(schema))
    }

    pub(super) fn data_schema(&self) -> &SchemaRef {
        match self {
            Self::Plain(schema) => schema,
            #[cfg(feature = "ai")]
            Self::Envelopes(routing) => &routing.data_schema,
        }
    }

    pub(super) fn dlq_schema(&self) -> Option<&SchemaRef> {
        match self {
            Self::Plain(_) => None,
            #[cfg(feature = "ai")]
            Self::Envelopes(routing) => Some(&routing.dlq_schema),
        }
    }

    pub(super) fn route(
        &self,
        batch: RecordBatch,
        failure: impl FnMut(Failure<'_>) -> Result<()>,
    ) -> Result<RecordBatch> {
        #[cfg(not(feature = "ai"))]
        let _ = failure;
        match self {
            Self::Plain(_) => Ok(batch),
            #[cfg(feature = "ai")]
            Self::Envelopes(routing) => routing.route(&batch, failure),
        }
    }
}

#[cfg(feature = "ai")]
use envelopes::EnvelopeRouting;

#[cfg(feature = "ai")]
mod envelopes {
    use std::sync::Arc;

    use arrow_schema::extension::ExtensionType;
    use datafusion::arrow::array::{AsArray, BooleanArray};
    use datafusion::arrow::compute::filter_record_batch;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::plan_datafusion_err;
    use datafusion_ai::AiErrorType;

    use super::*;

    #[derive(Debug)]
    pub(in crate::sink) struct EnvelopeRouting {
        pub(super) data_schema: SchemaRef,
        pub(super) dlq_schema: SchemaRef,
        key_index: usize,
        columns: Vec<usize>,
    }

    impl EnvelopeRouting {
        pub(super) fn try_new(
            schema: &SchemaRef,
            options: &SinkOptions,
        ) -> Result<Option<Self>> {
            let mut columns = Vec::new();
            let mut fields = schema.fields().to_vec();
            for (index, field) in schema.fields().iter().enumerate() {
                if field.extension_type_name() != Some(AiErrorType::NAME) {
                    continue;
                }
                field.try_extension_type::<AiErrorType>().map_err(|error| {
                    plan_datafusion_err!(
                        "Invalid df.ai_error column '{}': {error}",
                        field.name()
                    )
                })?;
                let DataType::Struct(storage) = field.data_type() else {
                    unreachable!()
                };
                fields[index] =
                    Arc::new(storage[0].as_ref().clone().with_name(field.name()));
                columns.push(index);
            }
            if columns.is_empty() {
                return Ok(None);
            }
            let key_name = options.row_key.as_deref().ok_or_else(|| {
                plan_datafusion_err!(
                    "df.split_row_key is required for df.ai_error output"
                )
            })?;
            let matches = schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, field)| field.name() == key_name)
                .collect::<Vec<_>>();
            let [(key_index, key)] = matches.as_slice() else {
                return plan_err!(
                    "df.split_row_key '{key_name}' must name exactly one output column"
                );
            };
            let key = key
                .as_ref()
                .clone()
                .with_name("row_key")
                .with_nullable(false);
            let dlq_schema = Schema::new(vec![
                key,
                Field::new("failed_column", DataType::Utf8, false),
                Field::new("error_code", DataType::Utf8, false),
                Field::new("error_message", DataType::Utf8, false),
                Field::new("retryable", DataType::Boolean, false),
            ]);
            Ok(Some(Self {
                data_schema: Arc::new(Schema::new_with_metadata(
                    fields,
                    schema.metadata().clone(),
                )),
                dlq_schema: Arc::new(dlq_schema),
                key_index: *key_index,
                columns,
            }))
        }

        pub(super) fn route(
            &self,
            batch: &RecordBatch,
            mut failure: impl FnMut(Failure<'_>) -> Result<()>,
        ) -> Result<RecordBatch> {
            let key = batch.column(self.key_index);
            if key.logical_null_count() != 0 {
                return plan_err!(
                    "df.split_row_key must be non-null for every output row"
                );
            }
            let mut success = vec![true; batch.num_rows()];
            let mut columns = batch.columns().to_vec();
            let mut has_failure = false;
            for &index in &self.columns {
                let envelope = batch.column(index).as_struct();
                let (_, children) = envelope.flatten();
                let [value, code, message, retryable] = children.as_slice() else {
                    unreachable!()
                };
                let code = code.as_string::<i32>();
                let message = message.as_string::<i32>();
                let retryable = retryable.as_boolean();
                let name = self.data_schema.field(index).name();
                for (row, keep) in success.iter_mut().enumerate() {
                    if code.is_null(row) {
                        continue;
                    }
                    if message.is_null(row) || retryable.is_null(row) {
                        return plan_err!(
                            "Invalid error fields in df.ai_error column '{name}' at row {row}"
                        );
                    }
                    *keep = false;
                    has_failure = true;
                    failure(Failure {
                        key: key.as_ref(),
                        row,
                        column: name,
                        code: code.value(row),
                        message: message.value(row),
                        retryable: retryable.value(row),
                    })?;
                }
                columns[index] = Arc::clone(value);
            }
            let data = RecordBatch::try_new(Arc::clone(&self.data_schema), columns)?;
            if has_failure {
                Ok(filter_record_batch(&data, &BooleanArray::from(success))?)
            } else {
                Ok(data)
            }
        }
    }
}
