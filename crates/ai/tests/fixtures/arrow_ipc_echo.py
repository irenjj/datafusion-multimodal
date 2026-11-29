# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Model fixture that checks how DataFusion encodes real SQL inputs."""

import asyncio
import json
from pathlib import Path
import sys

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from gpu_sidecar import EchoBackend


class SqlEchoBackend(EchoBackend):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    async def infer_batch(self, meta, table):
        kind = meta["task_kind"]
        model = meta["model"]
        if (kind == "vision" and model == "echo") or model in (
            "media-embed",
            "media-rerank",
        ):
            items = table["media"][0].values
            payloads = [
                memoryview(value.as_buffer()).cast("B")
                for value in items.field("bytes")
            ]
            assert len(payloads) == 3
            assert payloads[0] == b"\xff\xd8\xff\x00\xff\xd9"
            assert payloads[1] == b"\xff\xd8\xff\x01\xff\xd9"
            assert payloads[2][4:8] == b"ftyp"
            assert items.field("mime_type").to_pylist() == [
                "image/jpeg",
                "image/jpeg",
                "video/mp4",
            ]
            assert items.field("uri").null_count == 3
        if kind == "vision" and model == "echo":
            assert meta["response_schema"]["properties"]["label"]["type"] == "string"
            assert meta["options_json"]["system_message"] == "Describe the inputs."
        if model == "media-embed":
            assert table["prompt"][0].as_py() == ""
        if model == "media-rerank":
            assert table["candidate"][0].as_py() is None
        if model == "coalesced-vision":
            assert kind == "vision" and table.num_rows == 1
            items = table["media"][0].values
            assert items.field("mime_type").to_pylist() == ["image/jpeg"] * 8
            assert items.field("uri").null_count == 8
            for index, value in enumerate(items.field("bytes")):
                payload = memoryview(value.as_buffer()).cast("B")
                assert payload[:3] == b"\xff\xd8\xff"
                (self.directory / f"frame-{index}.jpg").write_bytes(payload)
        if model == "byte-budget":
            assert kind == "vision"
            with (self.directory / "batches.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(table["prompt"].to_pylist()), file=f)

        started = self.directory / "started"
        if model == "cancel" and not started.exists():
            started.touch()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                (self.directory / "cancelled").touch()
                raise

        response = await super().infer_batch(meta, table)
        if model == "row-errors":
            assert table.num_rows == 2
            assert table["candidate"].to_pylist() == ["needle found", "bad document"]
            response = response.set_column(
                3, response.schema.field(3), pa.array([1, None], type=pa.float32())
            )
            response = response.set_column(
                4, response.schema.field(4), pa.array([None, "PERMANENT_HTTP"])
            )
            response = response.set_column(
                5, response.schema.field(5), pa.array([None, "document\n rejected"])
            )
            response = response.take(pa.array([1, 0]))
        if model == "media-row-errors":
            assert kind == "rerank"
            assert table["prompt"].to_pylist() == ["needle"] * 3
            assert table["candidate"].null_count == 3
            assert [
                row.values.field("mime_type").to_pylist() for row in table["media"]
            ] == [["image/jpeg"], ["image/png"], ["image/jpeg", "image/png"]]
            response = response.set_column(
                3, response.schema.field(3), pa.array([0.25, None, 0.75], type=pa.float32())
            )
            response = response.set_column(
                4, response.schema.field(4), pa.array([None, "TRANSIENT_HTTP", None])
            )
            response = response.set_column(
                5, response.schema.field(5), pa.array([None, "document unavailable", None])
            )
            response = response.take(pa.array([2, 0, 1]))
        return response


async def serve(path):
    async with SqlEchoBackend(path.parent).listen(path) as server:
        (path.parent / "ready").touch()
        await server.serve_forever()


asyncio.run(serve(Path(sys.argv[1])))
