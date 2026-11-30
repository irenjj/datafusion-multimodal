// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::io::{self, Cursor};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, BinaryViewArray, StringViewArray, UInt32Array,
};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::logical_expr::ColumnarValue;
use datafusion_ai::ipc_transport::{self, Frame, FrameError, FrameLimits, Protocol};
use serde::{Deserialize, Serialize};
use tokio::net::UnixStream;

use super::{Endpoint, Function, ValueType, permanent, transient};

const PROTOCOL: Protocol = Protocol {
    magic: *b"DF-UDFIP",
    version: 1,
};
const MAX_METADATA_BYTES: usize = 1024;

#[derive(Serialize)]
struct Request<'a> {
    name: &'a str,
    sha256: &'a str,
    contract_sha256: &'a str,
    rows: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response<'a> {
    sha256: &'a str,
    contract_sha256: &'a str,
    status: Status,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Ok,
    InvalidRequest,
    Implementation,
    OutputLimit,
    Unavailable,
}

/// Test the logical slice size before Arrow IPC allocates its staging buffers.
/// For scalars, check the single value before expanding it over the batch.
pub(super) fn encode_request(
    args: Vec<ColumnarValue>,
    types: &[ValueType],
    rows: usize,
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    let mut estimated = 0_usize;
    for (arg, &data_type) in args.iter().zip(types) {
        let len = match arg {
            ColumnarValue::Array(array) => {
                encoded_values_size(array.as_ref(), data_type)?
            }
            ColumnarValue::Scalar(scalar) => {
                // `size()` covers the payload held by strings and binary scalars.
                // Convert only one value for an Arrow-layout byte estimate.
                if scalar.size() > limit {
                    return Ok(None);
                }
                let array = scalar.to_array()?;
                encoded_values_size(array.as_ref(), data_type)?.saturating_mul(rows)
            }
        };
        estimated = estimated.saturating_add(len);
        if estimated > limit {
            return Ok(None);
        }
    }
    let arrays = args
        .into_iter()
        .zip(types)
        .map(|(arg, &data_type)| {
            Ok(cast(
                arg.into_array_of_size(rows)?.as_ref(),
                &data_type.into(),
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    let schema = Arc::new(Schema::new(
        arrays
            .iter()
            .enumerate()
            .map(|(idx, array)| {
                Field::new(format!("arg{idx}"), array.data_type().clone(), true)
            })
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(schema, arrays)?;
    ipc_transport::encode_batch(&batch, limit)
        .map_err(|_| permanent("could not encode Arrow IPC arguments"))
}

fn encoded_values_size(array: &dyn Array, data_type: ValueType) -> Result<usize> {
    let data_bytes =
        if let Some(values) = array.as_any().downcast_ref::<BinaryViewArray>() {
            values.iter().flatten().map(<[u8]>::len).sum::<usize>()
        } else if let Some(values) = array.as_any().downcast_ref::<StringViewArray>() {
            values.iter().flatten().map(str::len).sum()
        } else {
            return Ok(array.to_data().get_slice_memory_size()?);
        };
    let offset_width = match data_type {
        ValueType::LargeBinary | ValueType::LargeUtf8 => 8,
        _ => 4,
    };
    Ok(data_bytes
        .saturating_add((array.len() + 1) * offset_width + array.len().div_ceil(8)))
}

impl Endpoint {
    pub(super) async fn evaluate(
        &self,
        function: &Function,
        rows: usize,
        frame: &[u8],
    ) -> Result<ArrayRef> {
        let metadata = serde_json::to_vec(&Request {
            name: &function.definition.name,
            sha256: &function.definition.sha256,
            contract_sha256: &function.contract_sha256,
            rows,
        })
        .map_err(|_| permanent("could not encode request metadata"))?;
        tokio::time::timeout(self.timeout, async {
            let frame = PROTOCOL
                .exchange(
                    UnixStream::connect(&self.socket_path),
                    &metadata,
                    frame,
                    FrameLimits {
                        metadata: MAX_METADATA_BYTES,
                        payload: self.max_frame_bytes,
                        allow_empty_payload: true,
                    },
                )
                .await
                .map_err(transport_error)?;
            decode_response(frame, function, rows)
        })
        .await
        .map_err(|_| transient("sidecar request timed out"))?
    }
}

fn transport_error(error: FrameError) -> DataFusionError {
    match error {
        FrameError::Protocol(message) => permanent(message),
        FrameError::Io(
            io::ErrorKind::PermissionDenied | io::ErrorKind::InvalidInput,
            _,
        ) => permanent("invalid sidecar socket permissions or address"),
        FrameError::Io(_, _) => transient("sidecar connection interrupted"),
    }
}

fn decode_response(frame: Frame, function: &Function, rows: usize) -> Result<ArrayRef> {
    let response: Response<'_> = serde_json::from_slice(&frame.metadata)
        .map_err(|_| permanent("invalid sidecar response metadata"))?;
    if response.sha256 != function.definition.sha256
        || response.contract_sha256 != function.contract_sha256
    {
        return Err(permanent(
            "sidecar response does not match the pinned UDF contract",
        ));
    }
    match response.status {
        Status::Ok => {}
        _ if !frame.payload.is_empty() => {
            return Err(permanent("error response carried Arrow data"));
        }
        Status::InvalidRequest => {
            return Err(permanent("sidecar rejected the request or UDF pin"));
        }
        Status::Implementation => {
            return Err(permanent("trusted sidecar implementation failed"));
        }
        Status::OutputLimit => {
            return Err(permanent("sidecar response exceeded its byte budget"));
        }
        Status::Unavailable => {
            return Err(transient("sidecar is at capacity or restarting"));
        }
    }

    let malformed = || permanent("invalid Arrow IPC response batch");
    if ipc_transport::validate_ipc_frame(&frame.payload, rows).map_err(permanent)? != 1 {
        return Err(malformed());
    }
    let mut reader = StreamReader::try_new(Cursor::new(frame.payload), None)
        .map_err(|_| malformed())?;
    let expected = Schema::new(vec![
        Field::new("row_id", DataType::UInt32, false),
        Field::new("value", function.definition.return_type.into(), true),
    ]);
    if reader.schema().as_ref() != &expected {
        return Err(malformed());
    }
    let batch = reader
        .next()
        .transpose()
        .map_err(|_| malformed())?
        .ok_or_else(malformed)?;
    if batch.num_rows() != rows {
        return Err(malformed());
    }
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(malformed)?;
    if ids.null_count() != 0 || ids.values().iter().copied().ne(0..rows as u32) {
        return Err(permanent(
            "sidecar response row IDs do not match the input order",
        ));
    }
    Ok(Arc::clone(batch.column(1)))
}
