# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.ipc as ipc

from gpu_sidecar import (
    ArrowIpcGpuServer,
    EchoBackend,
    HEADER,
    MAGIC,
    MAX_METADATA_BYTES,
    REQUEST_SCHEMA,
    VERSION,
    response_schema,
)


FRAME_LIMIT = 16 << 10
META = {
    "task_kind": "chat",
    "model": "echo",
    "options_json": {},
    "response_schema": None,
    "request_id": "test-1",
}


def request_frame(ids, compression=None):
    table = pa.Table.from_pylist(
        [{"row_id": row_id, "prompt": str(row_id), "media": []} for row_id in ids],
        schema=REQUEST_SCHEMA,
    )
    sink = pa.BufferOutputStream()
    with ipc.new_stream(
        sink, table.schema, options=ipc.IpcWriteOptions(compression=compression)
    ) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


class SidecarTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stack = AsyncExitStack()
        self.addAsyncCleanup(stack.aclose)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "echo.sock"
        self.backend = EchoBackend(max_frame_bytes=FRAME_LIMIT)
        await stack.enter_async_context(self.backend.listen(self.path))

    @asynccontextmanager
    async def connect(self):
        reader, writer = await asyncio.open_unix_connection(self.path)
        try:
            yield reader, writer
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_echo_chat_embed_vision_and_rerank(self):
        for kind, column, expected in (
            ("chat", "text", ["1", "0"]),
            ("vision", "text", ["1", "0"]),
            ("embed", "embedding", [[1.0, 1.0], [1.0, 1.0]]),
            ("rerank", "score", [0.0, 0.0]),
        ):
            with self.subTest(kind=kind):
                dimension = 2 if kind == "embed" else 0
                metadata = json.dumps(
                    dict(META, task_kind=kind, options_json={"dimension": dimension})
                ).encode()
                frame = request_frame([1, 0])
                async with self.connect() as (reader, writer):
                    writer.write(HEADER.pack(MAGIC, VERSION, len(metadata), len(frame)))
                    writer.write(metadata)
                    writer.write(frame)
                    await writer.drain()
                    header = await asyncio.wait_for(reader.readexactly(HEADER.size), 2)
                    magic, version, metadata_size, frame_size = HEADER.unpack(header)
                    self.assertEqual(
                        (magic, version, metadata_size), (MAGIC, VERSION, 0)
                    )
                    self.assertLessEqual(frame_size, FRAME_LIMIT)
                    encoded = await asyncio.wait_for(reader.readexactly(frame_size), 2)
                    result = ipc.open_stream(encoded).read_all()
                    self.assertEqual(result.schema, response_schema(dimension))
                    self.assertEqual(result["row_id"].to_pylist(), [1, 0])
                    self.assertEqual(result[column].to_pylist(), expected)
                    self.assertEqual(result["input_tokens"].to_pylist(), [1, 1])
                    self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")

    async def test_rejects_invalid_header_before_waiting_for_payload(self):
        for header in (
            HEADER.pack(b"badmagic", VERSION, 10, 10),
            HEADER.pack(MAGIC, VERSION + 1, 10, 10),
            HEADER.pack(MAGIC, VERSION, 10, FRAME_LIMIT + 1),
            HEADER.pack(MAGIC, VERSION, MAX_METADATA_BYTES + 1, 10),
            HEADER.pack(MAGIC, VERSION, 0, 10),
            HEADER.pack(MAGIC, VERSION, 10, 0),
        ):
            with self.subTest(header=header):
                async with self.connect() as (reader, writer):
                    writer.write(header)
                    await writer.drain()
                    self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")

    async def test_rejects_invalid_json_before_waiting_for_arrow(self):
        for metadata in (
            b"{]",
            b'{"options_json":NaN}',
            b'"chat"',
            b"\xff",
            json.dumps(dict(META, task_kind="embed")).encode(),
        ):
            with self.subTest(metadata=metadata):
                async with self.connect() as (reader, writer):
                    writer.write(HEADER.pack(MAGIC, VERSION, len(metadata), 8192))
                    writer.write(metadata)
                    await writer.drain()
                    self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")

    async def test_rejects_forged_ipc_lengths_trailing_data_and_row_ids(self):
        metadata = json.dumps(META).encode()
        valid = request_frame([0, 1])
        invalid_frames = [
            valid[:4] + b"\xff" * 4 + valid[8:],
            valid[:-1],
            valid + b"garbage",
            request_frame([0, 0]),
            request_frame([1, 2]),
        ]
        if pa.Codec.is_available("lz4"):
            invalid_frames.append(request_frame([0, 1], compression="lz4"))
        for index, frame in enumerate(invalid_frames):
            with self.subTest(frame=index):
                async with self.connect() as (reader, writer):
                    writer.write(HEADER.pack(MAGIC, VERSION, len(metadata), len(frame)))
                    writer.write(metadata + frame)
                    await writer.drain()
                    self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")

    async def test_rejects_truncated_request(self):
        metadata = json.dumps(META).encode()
        async with self.connect() as (reader, writer):
            writer.write(HEADER.pack(MAGIC, VERSION, len(metadata), 1024))
            writer.write(metadata)
            writer.write_eof()
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")

    async def test_bad_response_row_ids_are_not_sent(self):
        class InvalidBackend(ArrowIpcGpuServer):
            async def infer_batch(self, meta, table):
                return pa.Table.from_pylist(
                    [{"row_id": 7, "text": "invalid"}], schema=response_schema(0)
                )

        metadata = json.dumps(META).encode()
        frame = request_frame([0])
        socket_path = self.path.with_name("invalid.sock")
        async with InvalidBackend().listen(socket_path):
            reader, writer = await asyncio.open_unix_connection(socket_path)
            try:
                writer.write(HEADER.pack(MAGIC, VERSION, len(metadata), len(frame)))
                writer.write(metadata + frame)
                await writer.drain()
                self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
            finally:
                writer.close()
                await writer.wait_closed()

    async def test_second_listener_keeps_active_socket(self):
        with self.assertRaises(OSError):
            async with self.backend.listen(self.path):
                self.fail("bound the same socket twice")
        async with self.connect():
            self.assertTrue(self.path.is_socket())


if __name__ == "__main__":
    unittest.main()
