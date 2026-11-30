# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Run operator-allowlisted scalar UDFs over a private, framed Arrow IPC socket."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import ctypes
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import sys
from types import ModuleType

import pyarrow as pa
import pyarrow.ipc as ipc

from ipc_transport import (
    HEADER, MAX_FRAME_BYTES, FrameLimit, ProtocolError, encode_ipc, listen,
    read_frame, validate_ipc_frame, write_frame,
)


MAGIC = b"DF-UDFIP"
VERSION = 1
MAX_METADATA_BYTES = 1024
MAX_MANIFEST_BYTES = 1 << 20
MAX_ARTIFACT_BYTES = 1 << 20
_NAME = re.compile(r"[a-z][a-z0-9_]{0,62}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_TYPES = {
    "boolean": pa.bool_(), "int32": pa.int32(), "int64": pa.int64(),
    "uint32": pa.uint32(), "uint64": pa.uint64(), "float32": pa.float32(),
    "float64": pa.float64(), "utf8": pa.string(), "large_utf8": pa.large_string(),
    "binary": pa.binary(), "large_binary": pa.large_binary(),
}


@dataclass(frozen=True)
class Function:
    sha256: str
    contract_sha256: str
    input_schema: pa.Schema
    output_schema: pa.Schema


@dataclass(frozen=True)
class Config:
    socket_path: Path
    max_rows: int
    max_frame_bytes: int
    timeout: float
    concurrency: int
    functions: dict[str, Function]


def _json(data):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ProtocolError("duplicate JSON key")
        return result

    return json.loads(data, object_pairs_hook=unique)


def _encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


def _read_bounded(path, limit):
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("local UDF configuration or artifact exceeds its byte limit")
    return data


def load_config(path):
    manifest = _json(_read_bounded(path, MAX_MANIFEST_BYTES))
    required = {"socket_path", "max_rows", "max_frame_bytes", "timeout_ms",
                "max_concurrent_requests", "functions"}
    if (not isinstance(manifest, dict) or set(manifest) - required - {"late_materialize"}
            or required - set(manifest) or type(manifest.get("late_materialize", True)) is not bool):
        raise ValueError("invalid business UDF manifest")
    socket_path = Path(manifest["socket_path"])
    if not socket_path.is_absolute():
        raise ValueError("socket_path must be absolute")
    for name, low, high in (
        ("max_rows", 1, 8192), ("max_frame_bytes", 1024, MAX_FRAME_BYTES),
        ("timeout_ms", 1, 2**32 - 1), ("max_concurrent_requests", 1, 64),
    ):
        value = manifest[name]
        if type(value) is not int or not low <= value <= high:
            raise ValueError("invalid business UDF row, byte, concurrency or time limit")
    definitions = manifest["functions"]
    if not isinstance(definitions, list) or not 1 <= len(definitions) <= 128:
        raise ValueError("the manifest requires 1 to 128 business UDFs")
    functions = {}
    for definition in definitions:
        keys = ("name", "sha256", "input_types", "return_type")
        if not isinstance(definition, dict) or set(definition) != set(keys):
            raise ValueError("invalid business UDF definition")
        name, digest, inputs, output = (definition[key] for key in keys)
        if (not _NAME.fullmatch(name) or name in functions or not _DIGEST.fullmatch(digest)
                or not isinstance(inputs, list) or not 1 <= len(inputs) <= 16
                or any(kind not in _TYPES for kind in inputs) or output not in _TYPES):
            raise ValueError("invalid business UDF name, SHA-256, or signature")
        canonical = _encode({key: definition[key] for key in keys})
        functions[name] = Function(
            digest, hashlib.sha256(canonical).hexdigest(),
            pa.schema([pa.field(f"arg{i}", _TYPES[kind]) for i, kind in enumerate(inputs)]),
            pa.schema([pa.field("row_id", pa.uint32(), nullable=False),
                       pa.field("value", _TYPES[output])]),
        )
    return Config(
        socket_path, manifest["max_rows"], manifest["max_frame_bytes"],
        manifest["timeout_ms"] / 1000, manifest["max_concurrent_requests"], functions,
    )


def _compile_artifact(root, function):
    data = _read_bounded(root / f"{function.sha256}.py", MAX_ARTIFACT_BYTES)
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), function.sha256):
        raise ValueError("business UDF artifact SHA-256 mismatch")
    return compile(data, "<trusted business UDF>", "exec")


def _request(meta, config):
    request = _json(meta)
    if (not isinstance(request, dict) or set(request) != {"name", "sha256", "contract_sha256", "rows"}
            or not _NAME.fullmatch(request["name"])
            or not _DIGEST.fullmatch(request["sha256"])
            or not _DIGEST.fullmatch(request["contract_sha256"])
            or type(request["rows"]) is not int or not 1 <= request["rows"] <= config.max_rows):
        raise ProtocolError("invalid business UDF request metadata")
    return request


def _matches(request, function):
    return (function is not None and request["sha256"] == function.sha256
            and request["contract_sha256"] == function.contract_sha256)


def _response(request, status):
    return _encode({
        "sha256": request["sha256"], "contract_sha256": request["contract_sha256"],
        "status": status,
    })


def _lengths(header, config, *, response=False):
    magic, version, meta, frame = HEADER.unpack(header)
    if (magic != MAGIC or version != VERSION or not 1 <= meta <= MAX_METADATA_BYTES
            or not (0 if response else 1) <= frame <= config.max_frame_bytes):
        raise ProtocolError("invalid business UDF frame header")
    return meta, frame


def _evaluate(request, frame, config, root, loaded):
    name, rows = request["name"], request["rows"]
    function = config.functions.get(name)
    if not _matches(request, function):
        return "invalid_request", b""
    try:
        validate_ipc_frame(frame, expected_rows=rows)
        with ipc.open_stream(frame) as reader:
            if not function.input_schema.equals(reader.schema, check_metadata=True):
                return "invalid_request", b""
            batch = reader.read_next_batch()
        batch.validate(full=True)
    except (ValueError, pa.ArrowException):
        return "invalid_request", b""
    try:
        if name not in loaded:
            module = ModuleType(f"_trusted_udf_{name}")
            module.__file__ = str(root / f"{function.sha256}.py")
            sys.modules[module.__name__] = module
            try:
                exec(_compile_artifact(root, function), vars(module))
                loaded[name] = module.evaluate
            except Exception:
                del sys.modules[module.__name__]
                raise
        values = loaded[name](batch)
        if (not isinstance(values, pa.Array) or len(values) != rows
                or values.type != function.output_schema.field("value").type):
            return "implementation", b""
        values.validate(full=True)
    except Exception:
        # The caller receives a stable code. Implementation exception text can
        # contain binary inputs, credentials, or local filesystem paths.
        return "implementation", b""
    try:
        if values.nbytes > config.max_frame_bytes:
            return "output_limit", b""
        output = pa.RecordBatch.from_arrays(
            [pa.array(range(rows), type=pa.uint32()), values], schema=function.output_schema,
        )
        return "ok", encode_ipc(output, config.max_frame_bytes)
    except FrameLimit:
        return "output_limit", b""


def _run_worker(config, root):
    loaded = {}
    # Keep trusted implementation stdout off the private worker result pipe.
    with os.fdopen(os.dup(1), "wb") as response, open(os.devnull, "wb") as devnull:
        os.dup2(devnull.fileno(), 1)
        source = sys.stdin.buffer
        while header := source.read(HEADER.size):
            meta_size, frame_size = _lengths(header, config)
            meta, frame = source.read(meta_size), source.read(frame_size)
            if len(meta) != meta_size or len(frame) != frame_size:
                raise ProtocolError("truncated business UDF worker frame")
            request = _request(meta, config)
            status, payload = _evaluate(request, frame, config, root, loaded)
            reply = _response(request, status)
            response.write(HEADER.pack(MAGIC, VERSION, len(reply), len(payload)))
            response.write(reply)
            response.write(payload)
            response.flush()


def _guard_parent(parent):
    if sys.platform == "linux":
        # PR_SET_PDEATHSIG closes the last worker lifetime gap on SIGKILL.
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0):
            raise RuntimeError("could not guard the business UDF worker's lifetime")
    if os.getppid() != parent:
        raise RuntimeError("business UDF worker lost its parent")


async def _kill(process):
    if process is not None:
        with suppress(ProcessLookupError):
            process.kill()
        await process.communicate()


class BusinessSidecar:
    def __init__(self, config_path, root):
        self.config_path = config_path
        self.root = root
        self.config = load_config(config_path)
        for function in self.config.functions.values():
            _compile_artifact(root, function)
        self.workers = asyncio.Queue(maxsize=self.config.concurrency)
        for _ in range(self.config.concurrency):
            self.workers.put_nowait(None)
        self.handlers = set()

    @asynccontextmanager
    async def listening(self):
        try:
            async with listen(self._accept, self.config.socket_path, private=True) as server:
                yield server
        finally:
            handlers = tuple(self.handlers)
            for handler in handlers:
                handler.cancel()
            await asyncio.gather(*handlers, return_exceptions=True)
            await asyncio.gather(*(_kill(self.workers.get_nowait())
                                   for _ in range(self.workers.qsize())))

    def _accept(self, reader, writer):
        task = asyncio.create_task(self._handle(reader, writer))
        self.handlers.add(task)
        task.add_done_callback(self.handlers.discard)

    async def _handle(self, reader, writer):
        try:
            await asyncio.wait_for(self._exchange(reader, writer), self.config.timeout)
        except (ValueError, OSError, TypeError, asyncio.TimeoutError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def _exchange(self, reader, writer):
        config = self.config
        meta_size, frame_size = _lengths(await reader.readexactly(HEADER.size), config)
        meta = await read_frame(reader, meta_size)
        request = _request(meta, config)
        if self.workers.empty():
            # An over-capacity request never reserves a frame buffer or a child.
            await write_frame(writer, MAGIC, VERSION, _response(request, "unavailable"), b"")
            return
        process = self.workers.get_nowait()
        try:
            frame = await read_frame(reader, frame_size)
            if not _matches(request, config.functions.get(request["name"])):
                await write_frame(writer, MAGIC, VERSION, _response(request, "invalid_request"), b"")
                return
            if process is None or process.returncode is not None:
                process = await self._start_worker()
            # The client holds its socket open until it has a complete response.
            # EOF cancels the exchange and discards the affected child.
            rpc = asyncio.create_task(self._invoke(process, meta, frame))
            disconnect = asyncio.create_task(reader.read(1))
            reusable = False
            try:
                done, _ = await asyncio.wait((rpc, disconnect), return_when=asyncio.FIRST_COMPLETED)
                if disconnect in done:
                    return
                reply, output = rpc.result()
                reusable = True
            finally:
                rpc.cancel()
                disconnect.cancel()
                await asyncio.gather(rpc, disconnect, return_exceptions=True)
                if not reusable:
                    old, process = process, None
                    await _kill(old)
            await write_frame(writer, MAGIC, VERSION, reply, output)
        finally:
            self.workers.put_nowait(process)

    async def _start_worker(self):
        launch = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, str(Path(__file__).resolve()), str(self.config_path), str(self.root),
            "--worker-parent", str(os.getpid()), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        ))
        try:
            return await asyncio.shield(launch)
        except asyncio.CancelledError:
            await _kill(await launch)
            raise

    async def _invoke(self, process, meta, frame):
        await write_frame(process.stdin, MAGIC, VERSION, meta, frame)
        header = await process.stdout.readexactly(HEADER.size)
        meta_size, frame_size = _lengths(header, self.config, response=True)
        reply = await read_frame(process.stdout, meta_size)
        output = await read_frame(process.stdout, frame_size)
        return reply, output


async def _serve(config, artifact_dir):
    sidecar = BusinessSidecar(config, artifact_dir)
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    async with sidecar.listening():
        await stop.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--worker-parent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker_parent is not None:
            _guard_parent(args.worker_parent)
            _run_worker(load_config(args.manifest), args.artifact_dir)
        else:
            with suppress(KeyboardInterrupt):
                asyncio.run(_serve(args.manifest.resolve(), args.artifact_dir.resolve()))
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, RuntimeError):
        sys.exit("business UDF sidecar startup or worker protocol failed")
