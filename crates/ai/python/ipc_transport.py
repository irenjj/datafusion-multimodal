# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Length-prefixed Arrow IPC transport shared by the local sidecars."""

import asyncio
from contextlib import asynccontextmanager, suppress
import io
import os
from pathlib import Path
import socket
import struct

import pyarrow as pa
import pyarrow.ipc as ipc


HEADER = struct.Struct("!8sHII")
MAX_FRAME_BYTES = 256 << 20
CHUNK_BYTES = 16 << 10
IPC_PREFIX = struct.Struct("<4sI")
IPC_MARKER = b"\xff" * 4


class ProtocolError(ValueError):
    """The request or response does not satisfy the wire contract."""


class FrameLimit(ProtocolError):
    """The encoded Arrow stream exceeds its budget."""


async def read_frame(reader, length):
    # The caller validates length before reading any frame bytes.
    frame = bytearray()
    while len(frame) < length:
        chunk = await reader.read(min(CHUNK_BYTES, length - len(frame)))
        if not chunk:
            raise ProtocolError("truncated frame")
        frame.extend(chunk)
    return frame


async def write_frame(writer, magic, version, metadata, payload):
    writer.write(HEADER.pack(magic, version, len(metadata), len(payload)))
    writer.write(metadata)
    data = memoryview(payload)
    for offset in range(0, len(data), CHUNK_BYTES):
        writer.write(data[offset : offset + CHUNK_BYTES])
        await writer.drain()
    await writer.drain()


def _field_at(meta, table, field, width):
    # Locate a FlatBuffers field without importing a second IPC parser.
    vtable = table - struct.unpack_from("<i", meta, table)[0]
    if vtable < 0:
        raise ProtocolError("invalid IPC metadata vtable")
    size, object_size = struct.unpack_from("<HH", meta, vtable)
    if size < 4 or vtable + size > len(meta) or table + object_size > len(meta):
        raise ProtocolError("invalid IPC metadata table")
    entry = 4 + 2 * field
    if entry + 2 > size:
        return None
    offset = struct.unpack_from("<H", meta, vtable + entry)[0]
    if not offset:
        return None
    if offset < 4 or offset + width > object_size:
        raise ProtocolError("invalid IPC metadata field")
    return table + offset


def validate_ipc_frame(frame, *, expected_rows=None):
    # Reject nested lengths and compression before pyarrow uses them to allocate.
    # Arrow Message field indexes come from Message.fbs. The full Arrow parser
    # checks the schema and array buffers after this framing pass.
    cursor = 0
    seen_schema = False
    batches = 0
    while cursor + IPC_PREFIX.size <= len(frame):
        marker, size = IPC_PREFIX.unpack_from(frame, cursor)
        cursor += IPC_PREFIX.size
        if marker != IPC_MARKER or size > len(frame) - cursor:
            break
        if not size:
            if seen_schema and cursor == len(frame) and (expected_rows is None or batches == 1):
                return
            break
        meta = memoryview(frame)[cursor : cursor + size]
        cursor += size
        try:
            table = struct.unpack_from("<I", meta)[0]
            header_type = _field_at(meta, table, 1, 1)
            length = _field_at(meta, table, 3, 8)
            body_bytes = (
                0 if length is None else struct.unpack_from("<q", meta, length)[0]
            )
            if not 0 <= body_bytes <= len(frame) - cursor:
                break
            kind = None if header_type is None else meta[header_type]
            if kind == 1 and not seen_schema and body_bytes == 0:  # Schema
                seen_schema = True
            elif kind == 3 and seen_schema:  # RecordBatch
                header = _field_at(meta, table, 2, 4)
                if header is None:
                    break
                batch = header + struct.unpack_from("<I", meta, header)[0]
                batches += 1
                if expected_rows is not None:
                    offset = _field_at(meta, batch, 0, 8)
                    rows = 0 if offset is None else struct.unpack_from("<q", meta, offset)[0]
                    if rows != expected_rows or batches != 1:
                        raise ProtocolError("unexpected IPC batch row count")
                if _field_at(meta, batch, 3, 4) is not None:  # compression
                    raise ProtocolError("compressed IPC batches are unsupported")
            else:
                break
            cursor += body_bytes
        except struct.error as error:
            raise ProtocolError("invalid IPC message metadata") from error
    raise ProtocolError("invalid IPC stream framing")


class _FrameSink(io.RawIOBase):
    def __init__(self, limit):
        self.buffer = pa.BufferOutputStream()
        self.limit = limit

    def writable(self):
        return True

    def tell(self):
        return self.buffer.tell()

    def write(self, data):
        if len(data) > self.limit - self.tell():
            raise FrameLimit("response frame exceeds its byte limit")
        return self.buffer.write(data)


def encode_ipc(table, limit):
    sink = _FrameSink(limit)
    with ipc.new_stream(
        sink, table.schema, options=ipc.IpcWriteOptions(compression=None)
    ) as writer:
        writer.write(table)
    return sink.buffer.getvalue()


@asynccontextmanager
async def listen(handler, socket_path, *, private=False):
    """Bind a new socket. The owning process should use a private directory."""
    path = Path(socket_path)
    if private:
        parent = path.parent.stat()
        if parent.st_uid != os.geteuid() or parent.st_mode & 0o022:
            raise ValueError("socket directory must be operator-owned and non-writable by others")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        # bind() rejects a pre-existing path, including another live listener.
        listener.bind(str(path))
        bound = path.stat()
        try:
            if private:
                path.chmod(0o600)
            server = await asyncio.start_unix_server(handler, sock=listener)
            async with server:
                yield server
        finally:
            with suppress(FileNotFoundError):
                current = path.lstat()
                if (current.st_dev, current.st_ino) == (bound.st_dev, bound.st_ino):
                    path.unlink()


