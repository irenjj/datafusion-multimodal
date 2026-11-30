# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Reference server for df-ai-ipc-v1."""

import argparse
import asyncio
from contextlib import suppress
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc

from ipc_transport import (
    HEADER, MAX_FRAME_BYTES, ProtocolError, encode_ipc, listen, read_frame,
    validate_ipc_frame, write_frame,
)


MAGIC = b"DF-AIIPC"
VERSION = 1
DEFAULT_FRAME_BYTES = 64 << 20
MAX_METADATA_BYTES = 1 << 20
MAX_DIMENSION = 1 << 20

REQUEST_SCHEMA = pa.schema(
    [
        pa.field("row_id", pa.uint32(), nullable=False),
        pa.field("prompt", pa.string(), nullable=False),
        pa.field("candidate", pa.string()),
        pa.field(
            "media",
            pa.list_(
                pa.field(
                    "item",
                    pa.struct(
                        [
                            pa.field("bytes", pa.binary(), nullable=False),
                            pa.field("mime_type", pa.string(), nullable=False),
                            pa.field("uri", pa.string()),
                        ]
                    ),
                    nullable=False,
                )
            ),
            nullable=False,
        ),
    ]
)


def response_schema(dimension):
    return pa.schema(
        [
            pa.field("row_id", pa.uint32(), nullable=False),
            pa.field("text", pa.string()),
            pa.field(
                "embedding",
                pa.list_(pa.field("item", pa.float32(), nullable=False), dimension),
            ),
            pa.field("score", pa.float32()),
            pa.field("error_code", pa.string()),
            pa.field("error_message", pa.string()),
            pa.field("input_tokens", pa.uint64()),
            pa.field("output_tokens", pa.uint64()),
        ]
    )


def _reject_constant(_):
    raise ProtocolError("non-finite JSON metadata number")


def _read_metadata(data):
    meta = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
    if (
        not isinstance(meta, dict)
        or meta.get("task_kind") not in ("chat", "vision", "embed", "rerank")
        or not isinstance(meta.get("model"), str)
        or not isinstance(meta.get("options_json"), dict)
        or "response_schema" not in meta
        or (
            meta["response_schema"] is not None
            and not isinstance(meta["response_schema"], dict)
        )
        or not isinstance(meta.get("request_id"), str)
        or not meta["request_id"]
    ):
        raise ProtocolError("invalid request metadata")
    return meta


def _dimension(meta):
    if meta["task_kind"] != "embed":
        return 0
    dimension = meta["options_json"].get("dimension")
    if type(dimension) is not int or not 1 <= dimension <= MAX_DIMENSION:
        raise ProtocolError("invalid embedding dimension")
    return dimension


def _validate_ids(table, count):
    if table.num_rows != count:
        raise ProtocolError("unexpected row count")
    seen = bytearray(count)
    for chunk in table["row_id"].chunks:
        for value in chunk:
            row_id = value.as_py()
            if row_id is None or row_id >= count or seen[row_id]:
                raise ProtocolError("invalid or duplicate row_id")
            seen[row_id] = 1


class ArrowIpcGpuServer:
    """Serve one Arrow request per connection and dispatch batches to a model."""

    def __init__(self, *, max_frame_bytes=DEFAULT_FRAME_BYTES, request_timeout=30.0):
        if not 1 <= max_frame_bytes <= MAX_FRAME_BYTES:
            raise ValueError("max_frame_bytes must be between 1 and 256 MiB")
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("request_timeout must be finite and positive")
        self.max_frame_bytes = max_frame_bytes
        self.request_timeout = request_timeout

    async def infer_batch(self, meta, table):
        """Return a pyarrow.Table with the response schema and the same row IDs."""
        raise NotImplementedError

    def listen(self, socket_path):
        """Bind a new socket. The owning process should use a private directory."""
        return listen(self._handle, socket_path)

    async def _handle(self, reader, writer):
        try:
            await asyncio.wait_for(self._exchange(reader, writer), self.request_timeout)
        except (
            ValueError,
            RecursionError,
            OSError,
            asyncio.TimeoutError,
            asyncio.IncompleteReadError,
            pa.ArrowException,
        ):
            # Errors from untrusted bytes carry no diagnostic text over the socket.
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def _exchange(self, reader, writer):
        magic, version, metadata_size, frame_size = HEADER.unpack(
            await reader.readexactly(HEADER.size)
        )
        if magic != MAGIC or version != VERSION:
            raise ProtocolError("unsupported request magic or version")
        if not 1 <= metadata_size <= MAX_METADATA_BYTES:
            raise ProtocolError("invalid metadata length")
        if not 1 <= frame_size <= self.max_frame_bytes:
            raise ProtocolError("invalid request frame length")
        meta = _read_metadata(await read_frame(reader, metadata_size))
        dimension = _dimension(meta)
        frame = await read_frame(reader, frame_size)
        validate_ipc_frame(frame)
        with ipc.open_stream(frame) as stream:
            if stream.schema != REQUEST_SCHEMA:
                raise ProtocolError("unexpected request schema")
            table = stream.read_all()
        table.validate(full=True)
        _validate_ids(table, table.num_rows)
        for column in ("prompt", "media"):
            if table[column].null_count:
                raise ProtocolError("null in required request column")
        for media in table["media"].chunks:
            entries = media.values
            if (
                entries.null_count
                or entries.field(0).null_count
                or entries.field(1).null_count
            ):
                raise ProtocolError("null in required media field")
        if table.num_rows * dimension * 4 > self.max_frame_bytes:
            raise ProtocolError("embeddings would exceed the response frame limit")

        # The Rust client keeps its write half open. EOF or another byte
        # before the response abandons this request.
        disconnect = asyncio.create_task(reader.read(1))
        inference = asyncio.create_task(self.infer_batch(meta, table))
        try:
            done, _ = await asyncio.wait(
                (disconnect, inference), return_when=asyncio.FIRST_COMPLETED
            )
            if disconnect in done:
                return
            response = inference.result()
        finally:
            for task in (disconnect, inference):
                task.cancel()
            await asyncio.gather(disconnect, inference, return_exceptions=True)

        if response.schema != response_schema(dimension):
            raise ProtocolError("unexpected response schema")
        response.validate(full=True)
        _validate_ids(response, table.num_rows)
        await write_frame(
            writer, MAGIC, VERSION, b"", encode_ipc(response, self.max_frame_bytes)
        )


class EchoBackend(ArrowIpcGpuServer):
    """Deterministic CPU model for exercising the wire protocol."""

    async def infer_batch(self, meta, table):
        kind = meta["task_kind"]
        dimension = _dimension(meta)
        schema = response_schema(dimension)
        size = table.num_rows
        columns = {
            "row_id": table["row_id"],
            "input_tokens": pa.repeat(pa.scalar(1, pa.uint64()), size),
            "output_tokens": pa.repeat(pa.scalar(0, pa.uint64()), size),
        }
        if kind in ("chat", "vision"):
            columns["text"] = table["prompt"]
        elif kind == "embed":
            values = pa.repeat(pa.scalar(1.0, pa.float32()), size * dimension)
            columns["embedding"] = pa.FixedSizeListArray.from_arrays(
                values, type=schema.field("embedding").type
            )
        elif kind == "rerank":
            columns["score"] = pa.array(
                [
                    float(query.as_py() in document.as_py())
                    if document.is_valid
                    else 0.0
                    for query, document in zip(table["prompt"], table["candidate"])
                ],
                type=pa.float32(),
            )
        return pa.Table.from_arrays(
            [
                columns[field.name]
                if field.name in columns
                else pa.nulls(size, type=field.type)
                for field in schema
            ],
            schema=schema,
        )


async def _serve(args):
    server = EchoBackend(
        max_frame_bytes=args.max_frame_bytes, request_timeout=args.request_timeout
    )
    async with server.listen(args.socket) as listener:
        await listener.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--max-frame-bytes", type=int, default=DEFAULT_FRAME_BYTES)
    parser.add_argument("--request-timeout", type=float, default=30.0)
    with suppress(KeyboardInterrupt):
        asyncio.run(_serve(parser.parse_args()))
