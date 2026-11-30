# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Opt-in CLI, scheduler, sidecar and Lance replay against a built worker."""

import asyncio
from contextlib import AsyncExitStack
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

import stage_sdk


WORKER = os.environ.get("DIST_BUSINESS_UDF_TEST_BINARY")
CONFIG_ENV = "DF_DIST_BUSINESS_UDF_CONFIG"
SCAN_RESIDUAL = os.environ.get("DIST_BUSINESS_UDF_SCAN_RESIDUAL") == "1"
HISTORY_SQL = """SELECT clip_id FROM clips
WHERE month = '202606' AND is_key_frame = TRUE AND empty_navigation(proto_fusion_sdmap)"""
# Intentional fixture semantics. This artifact knows nothing about navigation protobufs.
FIXTURE = """
import pyarrow as pa
def evaluate(batch):
    return pa.array([
        None if value is None else value[:1] == b"\\x01"
        for value in batch.column(0).to_pylist()
    ], type=pa.bool_())
"""


@unittest.skipUnless(
    WORKER and importlib.util.find_spec("pyarrow") and importlib.util.find_spec("lance"),
    "requires DIST_BUSINESS_UDF_TEST_BINARY, PyArrow and pylance",
)
class BusinessUdfWorkerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import lance
        import pyarrow as pa
        import pyarrow.parquet as pq

        directory = Path(__file__).resolve().parents[2] / "ai" / "python"
        sys.path.insert(0, str(directory))
        try:
            from business_sidecar import BusinessSidecar
            from test_business_sidecar import write_manifest
        finally:
            sys.path.remove(str(directory))
        self.pa, self.lance, self.pq = pa, lance, pq
        self.write_manifest = write_manifest

        class ObservedSidecar(BusinessSidecar):
            calls = None
            drop_next = False

            async def _invoke(inner, process, meta, frame):
                inner.calls.append((json.loads(meta), len(frame)))
                if inner.drop_next:
                    inner.drop_next = False
                    process.kill()
                    raise ConnectionResetError("test drops the first sidecar attempt")
                return await super()._invoke(process, meta, frame)

        self.sidecar_type = ObservedSidecar
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="ls-udf-")))
        self.env = dict(os.environ)
        self.env.pop(CONFIG_ENV, None)
        self.env.update(TOKIO_WORKER_THREADS="2", RAYON_NUM_THREADS="2")
        self.env["DF_DIST_REPORT_ATTEMPT_FAILURE"] = "1"

    async def sidecar(self, definitions, **limits):
        config = self.write_manifest(self.root, definitions, **limits)
        self.sidecar = self.sidecar_type(config, self.root)
        self.sidecar.calls = []
        await self.stack.enter_async_context(self.sidecar.listening())
        self.env[CONFIG_ENV] = str(config)
        return config

    async def cli(self, *args, receipt=None, env=None, expected=None):
        process = await asyncio.create_subprocess_exec(
            WORKER, *map(str, args), env=self.env if env is None else env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(receipt), timeout=30)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            raise
        if expected is None:
            self.assertEqual(process.returncode, 0, stderr.decode())
        else:
            self.assertNotEqual(process.returncode, 0)
            self.assertIn(expected, stderr.decode())
        return stdout

    def write_lance(self):
        pa = self.pa
        random_bytes = random.Random(139).randbytes
        rows = []
        for i in range(40):
            offset = i % 10
            rows.append(dict(
                position=i, clip_id=f"clip-{i % 3}", month=None if offset == 6 else
                ("202606" if offset < 7 else "202605"),
                is_key_frame=None if offset == 5 else offset < 4,
                proto_fusion_sdmap=None if offset == 3 else
                (b"\x01" if offset in (0, 2) else b"\x00") + random_bytes(1399),
            ))
        path = self.root / "clips"
        dataset = self.lance.write_dataset(
            pa.Table.from_pylist(rows), path, max_rows_per_file=10,
            enable_stable_row_ids=True, data_storage_version="2.2",
        )
        # Delete a matching row, leaving a non-dense snapshot across four fragments.
        dataset.delete("position = 0")
        expected = sorted(row["clip_id"] for row in rows if row["position"] != 0
                          and row["month"] == "202606" and row["is_key_frame"] is True
                          and row["proto_fusion_sdmap"] is not None
                          and row["proto_fusion_sdmap"][0] == 1)
        return path, dataset, expected

    async def test_lance_fixture_pins_snapshot_and_reads_only_survivors(self):
        # Standalone UDF worktree keeps the baseline scan admission. Use an
        # independent integer predicate with the same set of cheap survivors.
        positions = ", ".join(str(i) for i in range(40) if i % 10 < 4)
        sql = HISTORY_SQL.replace("is_key_frame = TRUE", f"position IN ({positions})")
        await self.run_pinned_fixture(sql)

    @unittest.skipUnless(SCAN_RESIDUAL, "requires the Lake scan compatibility work package")
    async def test_exact_historical_sql_fixture(self):
        await self.run_pinned_fixture(HISTORY_SQL)

    @unittest.skipUnless(SCAN_RESIDUAL, "requires the Lake scan compatibility work package")
    async def test_lance_residual_before_binary_take(self):
        await self.run_pinned_fixture(HISTORY_SQL.replace("month = '202606'", "month LIKE '202606%'"))

    async def run_pinned_fixture(self, sql):
        path, dataset, expected = self.write_lance()
        config = await self.sidecar(
            [("empty_navigation", FIXTURE, ["binary"], "boolean")],
            max_rows=3,
            timeout_ms=10000,
        )
        sink, job = self.root / "output", self.root / "job.json"
        args = (
            "plan-dag", "--lance-table", f"clips={path}", "--workers", 1, "--sql", sql,
            "--output-root", sink, "--out", job,
        )
        absent = {key: value for key, value in self.env.items() if key != CONFIG_ENV}
        await self.cli(*args, env=absent, expected="Invalid function 'empty_navigation'")
        await self.cli(*args)
        raw = job.read_bytes()
        self.assertNotIn(str(config).encode(), raw)
        self.assertNotIn(str(self.sidecar.config.socket_path).encode(), raw)
        self.assertNotIn(FIXTURE.encode(), raw)
        stages = json.loads(raw)["dag"]["stages"]
        wire = b"".join(bytes(stage["plan_bytes"]) for stage in stages)
        self.assertIn(b"df.dist.business_udf", wire)
        self.assertIn(b"_rowid", wire)
        self.assertIn(self.sidecar.config.functions["empty_navigation"].sha256.encode(), wire)
        self.assertTrue(all(stage["retryable"] for stage in stages))
        wrong = json.loads(config.read_bytes())
        wrong["functions"][0]["sha256"] = "0" * 64
        other_config = self.root / "wrong.json"
        other_config.write_text(json.dumps(wrong))
        # The plan must continue reading the pinned version after the latest
        # table advances, even though duplicate business keys exist.
        dataset.delete("position >= 0")
        await self.cli("start-dag", "--job", job)
        first = ("run-dag-task", "--job", job, "--stage-id", 0, "--task-id", 0, "--attempt-id", 0)
        await self.cli(*first, env=absent, expected="disabled on this worker")
        await self.cli(*first, env={**self.env, CONFIG_ENV: str(other_config)},
                       expected="disagrees with the pinned business UDF contract")
        self.assertEqual(self.sidecar.calls, [])
        self.sidecar.drop_next = True
        for stage in stages:
            stage_id = stage["stage_id"]
            for task in range(stage["task_count"]):
                args = ("run-dag-task", "--job", job, "--stage-id", stage_id, "--task-id", task)
                attempt = 0
                if stage_id == 0 and task == 0:
                    raw = await self.cli(*args, "--attempt-id", 0, expected="transport failure")
                    self.assertEqual(json.loads(raw)["error"]["code"], "BUSINESS_UDF_TRANSIENT")
                    attempt = 1
                receipt = await self.cli(*args, "--attempt-id", attempt)
                self.assertEqual(json.loads(receipt)["artifact"]["attempt_id"], attempt)
                await self.cli("commit-dag-task", "--job", job, receipt=receipt)
            await self.cli("finalize-dag", "--job", job, "--stage-id", stage_id)
        result = await self.cli("query-stage", "--output-root", sink, "--sql", "SELECT clip_id FROM data")
        self.assertEqual(sorted(json.loads(row)["clip_id"] for row in result.splitlines()), expected)
        successful_calls = self.sidecar.calls[1:]
        self.assertEqual(sum(meta["rows"] for meta, _ in successful_calls), 15)
        self.assertTrue(all(meta["rows"] <= 3 and length <= 4096 for meta, length in successful_calls))
        self.assertTrue(any(meta["rows"] == 2 for meta, _ in successful_calls))
        self.assertGreater(len(successful_calls), (15 + 2) // 3)

    async def sdk(self, sql, table, output, **options):
        return await asyncio.to_thread(
            stage_sdk.run_dag, sql=sql, output_root=self.root / output,
            tables={"t": table}, worker=WORKER, execution_mode="local",
            secrets={CONFIG_ENV: self.env[CONFIG_ENV]}, concurrency=1,
            timeout=20, max_attempts=3, **options,
        )

    async def test_sdk_retries_transient_and_does_not_retry_implementation_failure(self):
        pa = self.pa
        await self.sidecar([
            ("fixture_add", """
import pyarrow.compute as pc
def evaluate(batch):
    return pc.add(batch.column(0), batch.column(1))
""", ["int64", "int64"], "int64"),
            ("fixture_fail", "def evaluate(batch): raise RuntimeError('test-only-private-detail')\n",
             ["int64"], "boolean"),
        ], max_rows=2, timeout_ms=10000)
        parquet = self.root / "t.parquet"
        self.pq.write_table(pa.table({"id": [1, 4, 5, 7, None], "tag": ["skip", "keep-a", "skip", "keep-b", "keep-c"]}), parquet)
        self.sidecar.drop_next = True
        plan = await self.sdk(
            "SELECT id, fixture_add(id, 10) AS added FROM t WHERE tag LIKE 'keep-%'",
            parquet, "retry-output",
        )
        self.assertEqual(plan.output_rows, 3)
        result = await self.cli("query-stage", "--output-root", self.root / "retry-output",
                                "--sql", "SELECT id, added FROM data ORDER BY id NULLS LAST")
        self.assertEqual([json.loads(line) for line in result.splitlines()],
                         [{"id": 4, "added": 14}, {"id": 7, "added": 17}, {"id": None, "added": None}])
        self.assertEqual(sum(meta["rows"] for meta, _ in self.sidecar.calls[1:]), 3)

        previous = len(self.sidecar.calls)
        with self.assertRaisesRegex(RuntimeError, "rejected by the business UDF") as failure:
            await self.sdk("SELECT id FROM t WHERE fixture_fail(id)", parquet, "error-output")
        self.assertNotIn("test-only-private-detail", str(failure.exception))
        self.assertEqual(len(self.sidecar.calls) - previous, 1)
        self.assertFalse(list((self.root / "error-output").rglob("STAGE_MANIFEST.json")))

        previous = len(self.sidecar.calls)
        await self.cli(
            "run-local", "--table", f"t={parquet}", "--sql", "SELECT id FROM t WHERE fixture_fail(id)",
            "--output-root", self.root / "local-error", "--max-attempts", 3,
            expected="trusted sidecar implementation failed",
        )
        self.assertEqual(len(self.sidecar.calls) - previous, 1)
        self.assertFalse(list((self.root / "local-error").rglob("STAGE_MANIFEST.json")))

    async def test_map_worker_executes_deferred_lance_input(self):
        path, _, expected = self.write_lance()
        await self.sidecar([("empty_navigation", FIXTURE, ["binary"], "boolean")], max_rows=3)
        positions = ", ".join(str(i) for i in range(40) if i % 10 < 4)
        sql = HISTORY_SQL.replace("is_key_frame = TRUE", f"position IN ({positions})")
        self.sidecar.drop_next = True
        sink = self.root / "local-lance"
        manifest = await self.cli(
            "run-local", "--lance-table", f"clips={path}", "--sql", sql,
            "--output-root", sink, "--max-attempts", 3,
        )
        self.assertEqual(json.loads(manifest)["output_rows"], len(expected))
        result = await self.cli("query-stage", "--output-root", sink, "--sql", "SELECT clip_id FROM data")
        self.assertEqual(sorted(json.loads(line)["clip_id"] for line in result.splitlines()), expected)
        self.assertEqual(sum(meta["rows"] for meta, _ in self.sidecar.calls[1:]), 15)

    async def test_residual_conjunction_filters_before_calls_but_disjunction_retains_rows(self):
        pa = self.pa
        await self.sidecar([("fixture_match", FIXTURE, ["binary"], "boolean")])
        parquet = self.root / "logic.parquet"
        self.pq.write_table(pa.table({
            "id": list(range(5)),
            "flag": ["alpha", None, "beta", "alpha", None],
            "payload": [b"\x01", b"\x01", b"\x01", None, b"\x00"],
        }), parquet)
        then = await self.sdk(
            "SELECT id FROM t WHERE flag LIKE 'a%' AND fixture_match(payload)", parquet, "and",
        )
        self.assertEqual(then.output_rows, 1)
        self.assertEqual(sum(meta["rows"] for meta, _ in self.sidecar.calls), 2)
        self.sidecar.calls.clear()
        either = await self.sdk(
            "SELECT id FROM t WHERE flag LIKE 'a%' OR fixture_match(payload)", parquet, "or",
        )
        self.assertEqual(either.output_rows, 4)
        self.assertEqual(sum(meta["rows"] for meta, _ in self.sidecar.calls), 5)

    async def test_a_single_oversized_argument_fails_before_any_sidecar_call(self):
        pa = self.pa
        await self.sidecar([("fixture_match", FIXTURE, ["binary"], "boolean")])
        parquet = self.root / "large.parquet"
        self.pq.write_table(pa.table({"payload": [b"x" * 5000]}), parquet)
        with self.assertRaisesRegex(RuntimeError, "one UDF row exceeds the request byte budget"):
            await self.sdk("SELECT fixture_match(payload) AS matched FROM t", parquet, "large")
        self.assertEqual(self.sidecar.calls, [])
