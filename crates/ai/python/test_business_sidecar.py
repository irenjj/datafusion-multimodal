# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import asyncio
from contextlib import AsyncExitStack, suppress
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import pyarrow as pa
import pyarrow.ipc as ipc

from business_sidecar import BusinessSidecar, MAGIC, VERSION
from ipc_transport import HEADER, encode_ipc, read_frame, write_frame


def write_manifest(root, definitions, **options):
    functions = []
    for name, source, inputs, output in definitions:
        data = source.encode()
        digest = hashlib.sha256(data).hexdigest()
        (root / f"{digest}.py").write_bytes(data)
        functions.append(dict(name=name, sha256=digest, input_types=inputs, return_type=output))
    config = dict(socket_path=str(root / "udf.sock"), max_rows=4, max_frame_bytes=4096,
                  timeout_ms=5000, max_concurrent_requests=1, functions=functions)
    config.update(options)
    path = root / "manifest.json"
    path.write_text(json.dumps(config))
    return path


class BusinessSidecarTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="df-udf-")))

    async def start(self, definitions, **options):
        path = write_manifest(self.root, definitions, **options)
        self.sidecar = BusinessSidecar(path, self.root)
        await self.stack.enter_async_context(self.sidecar.listening())
        self.socket = self.sidecar.config.socket_path
        return path

    def request(self, name, values, *, rows=None, schema=None, **override):
        fn = self.sidecar.config.functions[name]
        batch = pa.RecordBatch.from_arrays(values, schema=schema or fn.input_schema)
        meta = dict(name=name, sha256=fn.sha256, contract_sha256=fn.contract_sha256,
                    rows=batch.num_rows if rows is None else rows)
        meta.update(override)
        return json.dumps(meta).encode(), encode_ipc(batch, 4096)

    async def exchange(self, request):
        reader, writer = await asyncio.open_unix_connection(self.socket)
        try:
            await write_frame(writer, MAGIC, VERSION, *request)
            header = await asyncio.wait_for(reader.readexactly(HEADER.size), 5)
            return await self.decode(reader, header)
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def decode(self, reader, header):
        magic, version, meta, frame = HEADER.unpack(header)
        self.assertEqual((magic, version), (MAGIC, VERSION))
        metadata = json.loads(await read_frame(reader, meta))
        payload = await read_frame(reader, frame)
        if payload:
            with ipc.open_stream(payload) as responses:
                payload = responses.read_next_batch().to_pydict()
        return metadata, payload

    async def test_typed_batches_preserve_nulls_and_reuse_warm_process(self):
        await self.start([("add_pair", """
import pyarrow.compute as pc
def evaluate(batch):
    return pc.add(batch.column(0), batch.column(1))
""", ["int64", "int64"], "int64")])
        self.assertEqual(stat.S_IMODE(self.socket.stat().st_mode), 0o600)
        request = self.request("add_pair", [pa.array([2, None, 5]), pa.array([10, 2, None])])
        for _ in range(2):
            metadata, result = await self.exchange(request)
            self.assertEqual(metadata["status"], "ok")
            self.assertEqual(result, {"row_id": [0, 1, 2], "value": [12, None, None]})
        worker = self.sidecar.workers.get_nowait()
        self.assertIsNone(worker.returncode)
        self.sidecar.workers.put_nowait(worker)
        self.assertEqual((await self.exchange(request))[0]["status"], "ok")
        self.assertIs(self.sidecar.workers.get_nowait(), worker)
        self.sidecar.workers.put_nowait(worker)
        await self.stack.aclose()
        self.assertFalse(self.socket.exists())
        self.assertIsNotNone(worker.returncode)

    async def test_bad_pin_rows_schema_compression_and_oversized_header(self):
        await self.start([("identity", "def evaluate(batch): return batch.column(0)\n", ["binary"], "binary")])
        for request in (
            self.request("identity", [pa.array([b"x"])], sha256="0" * 64),
            self.request("identity", [pa.array([b"x"])], contract_sha256="0" * 64),
            self.request("identity", [pa.array([b"x"])], rows=2),
            self.request("identity", [pa.array([1])], schema=pa.schema([pa.field("arg0", pa.int64())])),
        ):
            with self.subTest(request=request[0]):
                metadata, payload = await self.exchange(request)
                self.assertEqual(metadata["status"], "invalid_request")
                self.assertEqual(payload, bytearray())
        if pa.Codec.is_available("zstd"):
            meta, _ = self.request("identity", [pa.array([b"x"])])
            batch = pa.record_batch([pa.array([b"x"])], names=["arg0"])
            sink = pa.BufferOutputStream()
            with ipc.new_stream(sink, batch.schema, options=ipc.IpcWriteOptions(compression="zstd")) as writer:
                writer.write_batch(batch)
            self.assertEqual((await self.exchange((meta, sink.getvalue())))[0]["status"], "invalid_request")
        reader, writer = await asyncio.open_unix_connection(self.socket)
        try:
            writer.write(HEADER.pack(MAGIC, VERSION, 2, 4097))
            await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_implementation_errors_are_redacted_and_response_is_bounded(self):
        await self.start([
            ("bad", "def evaluate(batch): raise RuntimeError(batch.column(0)[0].as_py())\n", ["binary"], "binary"),
            ("large", "import pyarrow as pa\ndef evaluate(batch): return pa.array([b'x' * 4096])\n", ["binary"], "binary"),
        ])
        for name, expected in [("bad", "implementation"), ("large", "output_limit")]:
            meta, frame = await self.exchange(self.request(name, [pa.array([b"private-test-value"])]))
            self.assertEqual(meta["status"], expected)
            self.assertEqual(frame, bytearray())
            self.assertNotIn("private-test-value", json.dumps(meta))

    async def test_disconnect_terminates_active_child_and_the_next_request_recovers(self):
        marker = self.root / "started"
        source = f"""
import os
from pathlib import Path
import time
def evaluate(batch):
    value = batch.column(0)
    if value[0].as_py() == b"block":
        Path({str(marker)!r}).write_text(str(os.getpid()))
        time.sleep(30)
    return value
"""
        await self.start([("cancel_fixture", source, ["binary"], "binary")])
        reader, writer = await asyncio.open_unix_connection(self.socket)
        try:
            await write_frame(writer, MAGIC, VERSION, *self.request("cancel_fixture", [pa.array([b"block"])]))
            for _ in range(180):
                if marker.exists() and marker.stat().st_size:
                    break
                await asyncio.sleep(0.02)
            pid = int(marker.read_text())
            meta, _ = await self.exchange(self.request("cancel_fixture", [pa.array([b"over-capacity"])]))
            self.assertEqual(meta["status"], "unavailable")
        finally:
            writer.close()
            await writer.wait_closed()
        self.assertEqual(await reader.read(), b"")
        for _ in range(100):
            if not self.sidecar.workers.empty():
                break
            await asyncio.sleep(0.02)
        self.assertFalse(self.sidecar.workers.empty(), "cancelled child was not reaped")
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        meta, output = await self.exchange(self.request("cancel_fixture", [pa.array([b"retry"])]))
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(output["value"], [b"retry"])

    async def test_tampered_artifact_and_duplicate_socket_fail_before_work(self):
        manifest = await self.start([("identity", "def evaluate(batch): return batch.column(0)\n", ["binary"], "binary")])
        same_socket = BusinessSidecar(manifest, self.root)
        with self.assertRaises(OSError):
            async with same_socket.listening():
                self.fail("duplicate socket unexpectedly opened")
        self.assertTrue(self.socket.is_socket())
        digest = self.sidecar.config.functions["identity"].sha256
        (self.root / f"{digest}.py").write_text("def evaluate(batch): return None\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            BusinessSidecar(manifest, self.root)
