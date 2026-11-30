// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Shared length-prefixed Arrow IPC transport for local Unix sockets.

use std::io::{self, Write};

use arrow::error::ArrowError;
use arrow::ipc::{MessageHeader, root_as_message, writer::StreamWriter};
use arrow::record_batch::RecordBatch;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

pub const HEADER_BYTES: usize = 18;
pub const MAX_FRAME_BYTES: usize = 256 << 20;
const IO_CHUNK_BYTES: usize = 16 << 10;

/// The outer protocol discriminator and shared network-order framing.
#[derive(Clone, Copy)]
pub struct Protocol {
    pub magic: [u8; 8],
    pub version: u16,
}

/// Response limits, applied before buffering either response field.
pub struct FrameLimits {
    pub metadata: usize,
    pub payload: usize,
    pub allow_empty_payload: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum FrameError {
    Protocol(&'static str),
    Io(io::ErrorKind, &'static str),
}

pub struct Frame {
    pub metadata: Vec<u8>,
    pub payload: Vec<u8>,
}

impl Protocol {
    pub fn header(self, metadata: usize, payload: usize) -> [u8; HEADER_BYTES] {
        let mut bytes = [0; HEADER_BYTES];
        bytes[..8].copy_from_slice(&self.magic);
        bytes[8..10].copy_from_slice(&self.version.to_be_bytes());
        bytes[10..14].copy_from_slice(&(metadata as u32).to_be_bytes());
        bytes[14..18].copy_from_slice(&(payload as u32).to_be_bytes());
        bytes
    }

    /// Exchange one frame. Dropping this future closes the connection.
    pub async fn exchange(
        self,
        connect: impl Future<Output = io::Result<UnixStream>>,
        metadata: &[u8],
        payload: &[u8],
        limits: FrameLimits,
    ) -> Result<Frame, FrameError> {
        let mut socket = connect
            .await
            .map_err(|e| FrameError::Io(e.kind(), "connect"))?;
        for bytes in [
            self.header(metadata.len(), payload.len()).as_slice(),
            metadata,
            payload,
        ] {
            socket
                .write_all(bytes)
                .await
                .map_err(|e| FrameError::Io(e.kind(), "write request"))?;
        }

        let mut header = [0; HEADER_BYTES];
        socket
            .read_exact(&mut header)
            .await
            .map_err(|e| FrameError::Io(e.kind(), "read response header"))?;
        if header[..8] != self.magic {
            return Err(FrameError::Protocol("invalid Arrow IPC response magic"));
        }
        if header[8..10] != self.version.to_be_bytes() {
            return Err(FrameError::Protocol(
                "unsupported Arrow IPC response version",
            ));
        }
        let metadata = u32::from_be_bytes(header[10..14].try_into().unwrap()) as usize;
        let payload = u32::from_be_bytes(header[14..18].try_into().unwrap()) as usize;
        if metadata > limits.metadata {
            let message = if limits.metadata == 0 {
                "Arrow IPC response must omit metadata"
            } else {
                "invalid Arrow IPC response metadata length"
            };
            return Err(FrameError::Protocol(message));
        }
        if payload > limits.payload || (payload == 0 && !limits.allow_empty_payload) {
            return Err(FrameError::Protocol(
                "invalid Arrow IPC response frame length",
            ));
        }
        Ok(Frame {
            metadata: read_frame(&mut socket, metadata).await?,
            payload: read_frame(&mut socket, payload).await?,
        })
    }
}

async fn read_frame(
    socket: &mut UnixStream,
    length: usize,
) -> Result<Vec<u8>, FrameError> {
    if length == 0 {
        return Ok(vec![]);
    }
    let mut frame = BoundedBuffer::new(length);
    let mut chunk = Box::new([0; IO_CHUNK_BYTES]);
    while frame.bytes.len() < length {
        let size = (length - frame.bytes.len()).min(chunk.len());
        let count = socket
            .read(&mut chunk[..size])
            .await
            .map_err(|e| FrameError::Io(e.kind(), "read response frame"))?;
        if count == 0 {
            return Err(FrameError::Io(
                io::ErrorKind::UnexpectedEof,
                "read response frame",
            ));
        }
        frame.write_all(&chunk[..count]).map_err(|_| {
            FrameError::Protocol("could not buffer the Arrow IPC response frame")
        })?;
    }
    Ok(frame.bytes)
}

/// Encode a single uncompressed batch with a checked frame byte limit.
/// Returns `None` only when the encoded representation exceeds the limit.
pub fn encode_batch(
    batch: &RecordBatch,
    limit: usize,
) -> Result<Option<Vec<u8>>, ArrowError> {
    let mut frame = BoundedBuffer::new(limit);
    let result = (|| {
        let mut writer = StreamWriter::try_new(&mut frame, &batch.schema())?;
        writer.write(batch)?;
        writer.finish()
    })();
    if frame.exceeded {
        return Ok(None);
    }
    result?;
    Ok(Some(frame.bytes))
}

pub(crate) struct BoundedBuffer {
    pub(crate) bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedBuffer {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let start = self.bytes.len();
        if bytes.len() > self.limit - start {
            self.exceeded = true;
            return Err(io::Error::other("Arrow IPC frame byte limit exceeded"));
        }
        let capacity = self.bytes.capacity();
        let end = start + bytes.len();
        if end > capacity {
            let target = end.max(capacity * 2).min(self.limit);
            self.bytes.try_reserve_exact(target - start).map_err(|_| {
                io::Error::other("could not allocate Arrow IPC frame buffer")
            })?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Inspect IPC lengths and row counts before an Arrow reader allocates from
/// the inner framing. These streams use the continuation marker and EOS.
pub fn validate_ipc_frame(
    mut frame: &[u8],
    row_count: usize,
) -> Result<usize, &'static str> {
    const INVALID: &str = "invalid Arrow IPC response stream framing";
    let mut seen_schema = false;
    let mut rows_left = row_count;
    let mut batches = 0;
    loop {
        let (prefix, rest) = frame.split_first_chunk::<8>().ok_or(INVALID)?;
        if prefix[..4] != [0xff; 4] {
            return Err(INVALID);
        }
        let length = u32::from_le_bytes(prefix[4..].try_into().unwrap()) as usize;
        if length == 0 {
            return if seen_schema && rest.is_empty() {
                Ok(batches)
            } else {
                Err(INVALID)
            };
        }
        let (metadata, rest) = rest.split_at_checked(length).ok_or(INVALID)?;
        let message = root_as_message(metadata).map_err(|_| INVALID)?;
        let body_length = usize::try_from(message.bodyLength()).map_err(|_| INVALID)?;
        let (body, rest) = rest.split_at_checked(body_length).ok_or(INVALID)?;
        match message.header_type() {
            MessageHeader::Schema if !seen_schema && body.is_empty() => {
                seen_schema = true
            }
            MessageHeader::RecordBatch if seen_schema => {
                let batch = message.header_as_record_batch().ok_or(INVALID)?;
                if batch.compression().is_some() {
                    return Err("compressed Arrow IPC response batches are unsupported");
                }
                let rows = usize::try_from(batch.length()).map_err(|_| INVALID)?;
                rows_left = rows_left
                    .checked_sub(rows)
                    .ok_or("too many Arrow IPC response rows")?;
                batches += 1;
            }
            _ => return Err(INVALID),
        }
        frame = rest;
    }
}
