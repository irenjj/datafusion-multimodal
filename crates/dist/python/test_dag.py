# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import stage_sdk


class DagSdkTests(unittest.TestCase):
    def test_invalid_dag_dispatch_fails_before_opening_a_worker(self):
        kwargs = {"sql": "SELECT k FROM t", "tables": {"t": "/input"}, "output_root": "/output"}
        cases = (
            ({"execution_mode": "task", "pool_size": 2}, "only.*actor"),
            ({"execution_mode": "local", "ray_address": "auto"}, "requires.*Ray"),
            ({"execution_mode": "local", "scheduling_strategy": "SPREAD"}, "requires.*Ray"),
            ({"execution_mode": "task", "scheduling_strategy": "invalid"}, "must be SPREAD"),
            ({"execution_mode": "actor", "pool_size": 2, "worker_pool": 3}, "mutually exclusive"),
            ({"max_attempts": 65537}, "65536"),
            ({"cleanup_intermediate_shuffle": "yes"}, "boolean"),
        )
        with patch("stage_sdk.subprocess.run") as run:
            for flags, message in cases:
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                    stage_sdk.run_dag(**kwargs, **flags)
            run.assert_not_called()

    def test_spread_flag_and_invalid_stdout_for_the_dag_driver(self):
        content = b'{"manifest":{"private-content":true}}\xff'
        with patch("stage_sdk.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, content, b"")
            with self.assertRaisesRegex(ValueError, "source=driver_stdout") as error:
                stage_sdk.run_dag(sql="SELECT id FROM t", tables={"t": "/input"},
                                  output_root="/output", execution_mode="task", scheduling_strategy="SPREAD")
        self.assertIn("--scheduling-strategy=SPREAD", run.call_args.args[0])
        self.assertNotIn("--secrets-stdin", run.call_args.args[0])
        self.assertIn("DAG driver", str(error.exception))
        self.assertIn(f"bytes={len(content)} byte_offset={len(content) - 1}", str(error.exception))
        self.assertNotIn("private-content", str(error.exception))
        run.assert_called_once()


class _Clock:
    now = 0

    def __init__(self):
        self.waits = []

    def __call__(self):
        return self.now

    def wait(self, delay):
        self.waits.append(delay)
        self.now += delay


class _Coordinator:
    def __init__(self):
        self.events = []
        self.receipts = []

    def start_dag(self, _job):
        self.events.append("start")

    def commit(self, receipt):
        self.receipts.append(receipt)
        self.events.append(("commit", receipt["stage_id"]))

    def finalize_dag(self, stage_id):
        self.events.append(("finalize", stage_id))
        return {"stage_id": stage_id, "manifest": {"output_rows": 1, "dlq_rows": 0, "llm_requests": 2}}

    def cleanup_dag(self):
        self.events.append("cleanup")


class _Executor:
    def __init__(self, fail=None):
        self.submitted = []
        self.fail = fail

    def submit(self, split_id, attempt_id, *, stage_id):
        handle = stage_id, split_id, attempt_id
        self.submitted.append(handle)
        return handle

    def wait(self, handles, _timeout):
        return handles

    def result(self, handle):
        if handle == self.fail:
            raise RuntimeError("injected failure")
        stage_id, split_id, attempt_id = handle
        return {"stage_id": stage_id, "artifact": {
            "split_id": split_id, "attempt_id": attempt_id,
            "parquet": {"dlq_by_code": {"RATE_LIMITED": 1} if stage_id == 0 else {}},
        }, "metrics": {"llm_requests": 2, "input_tokens": 15, "output_tokens": 5}}

    def cancel(self, _handle):
        pass


class DagSchedulerTests(unittest.TestCase):
    job = {"dag": {"root_stage": 1, "stages": [
        {"stage_id": 0, "retryable": False, "task_count": 1},
        {"stage_id": 1, "retryable": True, "task_count": 1},
    ]}}

    def test_ai_quota_and_aimd_span_stage_boundaries(self):
        from dag_driver import drive_dag
        from rate_limiter import GlobalRateLimiter

        clock = _Clock()
        limiter = GlobalRateLimiter(max_rpm=2, max_tpm=20, adaptive_concurrency=True,
                                    adaptive_cooldown=120, adaptive_increase_every=1, clock=clock)
        coordinator, executor = _Coordinator(), _Executor()
        result = drive_dag(coordinator, executor, self.job, timeout=3, concurrency=4, max_attempts=3,
                           rate_limiter=limiter, cleanup=True, clock=clock, wait_for_dispatch=clock.wait)
        self.assertEqual(executor.submitted, [(0, 0, 0), (1, 0, 0)])
        self.assertEqual(sum(receipt["metrics"]["llm_requests"] for receipt in coordinator.receipts), 4)
        self.assertEqual(clock.waits, [60])
        self.assertEqual(limiter.stats, {
            "decreases": 1, "min_effective_concurrency": 2, "quota_waits": 1,
        })
        self.assertEqual(limiter.effective_concurrency, 2)
        self.assertEqual(coordinator.events, [
            "start", ("commit", 0), ("finalize", 0), ("commit", 1), ("finalize", 1), "cleanup",
        ])
        self.assertEqual(len(result["stages"]), 2)

    def test_retry_targets_only_the_failed_stage(self):
        from dag_driver import drive_dag

        clock = _Clock()
        coordinator, executor = _Coordinator(), _Executor(fail=(1, 0, 0))
        drive_dag(coordinator, executor, self.job, timeout=3, concurrency=4, max_attempts=2,
                  cleanup=True, clock=clock, wait_for_dispatch=clock.wait)
        self.assertEqual(executor.submitted, [(0, 0, 0), (1, 0, 0), (1, 0, 1)])
        self.assertEqual([r["stage_id"] for r in coordinator.receipts], [0, 1])

    def test_failure_keeps_prior_publication_and_never_repeats_inference(self):
        from dag_driver import drive_dag

        for stage_id, attempts in ((0, 3), (1, 1)):
            with self.subTest(stage_id=stage_id):
                clock = _Clock()
                coordinator, executor = _Coordinator(), _Executor(fail=(stage_id, 0, 0))
                with self.assertRaisesRegex(RuntimeError, f"DAG stage {stage_id}.*injected failure"):
                    drive_dag(coordinator, executor, self.job, timeout=3, concurrency=4,
                              max_attempts=attempts, cleanup=True, clock=clock,
                              wait_for_dispatch=clock.wait)
                self.assertNotIn("cleanup", coordinator.events)
                self.assertEqual(executor.submitted, [(i, 0, 0) for i in range(stage_id + 1)])
                self.assertEqual(("finalize", 0) in coordinator.events, stage_id == 1)


@unittest.skipUnless(os.environ.get("DIST_WORKER_DAG_E2E"),
                     "requires an all-feature worker, PyArrow and local Ray")
class DagEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.binary = str(Path(os.environ["DIST_WORKER_DAG_E2E"]).resolve())
        directory = tempfile.TemporaryDirectory(prefix="dist-dag-e2e-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("AWS_", "MINIO_", "OPENAI_", "DF_DIST_LLM_"))
               and key != "RAY_ADDRESS"}
        env.update(DF_DIST_LLM_BACKEND="mock", RAY_USAGE_STATS_ENABLED="0")
        environment = patch.dict(os.environ, env, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def command(self, *args):
        result = subprocess.run([self.binary, *map(os.fspath, args)], text=True,
                                capture_output=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def rows(self, root, sql):
        return [json.loads(line) for line in self.command(
            "query-stage", "--output-root", root, "--sql", sql,
        ).splitlines()]

    def fixture(self, name, count, *, long_keys=False):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.root / name
        left, right, combined = [root / directory for directory in ("l", "r", "all")]
        for directory in (left, right, combined):
            directory.mkdir(parents=True)
        uri = (root / "pixel.ppm")
        uri.write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
        for side, directory in enumerate((left, right)):
            offset = side * (count // 2)
            for part in range(3):
                ids = list(range(offset + part * count // 3, offset + (part + 1) * count // 3))
                table = {"id": ids, "side": [side] * len(ids)}
                if long_keys:
                    table["key"] = [f"{i:064x}" for i in ids]
                else:
                    table.update(key=ids, media=[uri.as_uri()] * len(ids), grp=[i % 7 for i in ids])
                path = directory / f"{part}.parquet"
                pq.write_table(pa.table(table), path, compression="NONE", use_dictionary=False)
                os.link(path, combined / f"{side}-{part}.parquet")
        single = root / "single"
        self.command("run-local", "--table", f"t={combined}", "--sql",
                     "SELECT * FROM t", "--output-root", single)
        return left, right, single

    def test_run_dag_local_ray_actor_and_task_native_differential(self):
        import ray

        small = self.fixture("small", 24)
        large = self.fixture("large", 165_000, long_keys=True)
        aggregate = """SELECT grp AS k, COUNT(*) AS n, SUM(id) AS total FROM {left}
                       GROUP BY grp ORDER BY k"""
        join = """SELECT x.id % 17 AS k, COUNT(*) AS n, SUM(y.id) AS total
                  FROM {left} x JOIN {right} y ON x.key = y.key
                  GROUP BY x.id % 17 ORDER BY k"""
        ai = """SELECT grp AS k, COUNT(*) AS n, SUM(LENGTH(answer)) AS total
                 FROM (SELECT x.grp, {inference} AS answer
                       FROM {left} x LEFT ANTI JOIN {right} y ON x.key = y.key)
                 GROUP BY grp ORDER BY total DESC, k LIMIT 5"""
        # The mock backend returns the same text for Chat and Vision. The native
        # query-stage session has no media resolver, so use Chat in its oracle.
        chat = """llm(CAST(x.id AS VARCHAR), 'vision', '{"batch_size":1}')"""
        vision = """vlm(CAST(x.id AS VARCHAR), x.media, 'vision', '{"batch_size":1}')"""
        native = {
            name: self.rows(fixture[2], sql.format(
                left="(SELECT * FROM data WHERE side=0)", right="(SELECT * FROM data WHERE side=1)",
                inference=chat,
            ))
            for name, fixture, sql in (("aggregate", small, aggregate), ("broadcast", small, join),
                                       ("partitioned", large, join), ("ai", small, ai))
        }

        session = ray.init(address="local", num_cpus=2, include_dashboard=False,
                           object_store_memory=80 * 1024**2)
        self.addCleanup(ray.shutdown)
        for mode in ("local", "actor", "task"):
            for name, fixture, sql in (("aggregate", small, aggregate), ("broadcast", small, join),
                                       ("partitioned", large, join), ("ai", small, ai)):
                with self.subTest(mode=mode, query=name):
                    out = self.root / f"{mode}-{name}"
                    address = {} if mode == "local" else {"ray_address": session.address_info["gcs_address"]}
                    pool = {"worker_pool": 2} if mode == "actor" else {}
                    result = stage_sdk.run_dag(
                        worker=self.binary, sql=sql.format(left="l", right="r", inference=vision), output_root=out,
                        tables={"l": fixture[0], "r": fixture[1]}, execution_mode=mode,
                        concurrency=2, timeout=45, **address, **pool,
                    )
                    order = "total DESC, k" if name == "ai" else "k"
                    self.assertEqual(self.rows(out, f"SELECT * FROM data ORDER BY {order}"), native[name])
                    self.assertEqual(result, stage_sdk.StageResult.load(out))
                    self.assertGreaterEqual(len(result.stages), 3)
                    self.assertTrue(result.data_uris())
                    self.assertEqual(result.dlq_uris(), [])
                    if name == "ai":
                        self.assertEqual(sum(stage.llm_requests or 0 for stage in result.stages), 12)
                        self.assertEqual(sum(not stage.retryable for stage in result.stages), 1)
                    if name in ("broadcast", "partitioned"):
                        kinds = []
                        for stage in result.stages:
                            if stage.shuffle_manifest_uri:
                                path = stage_sdk._location(stage.shuffle_manifest_uri)
                                kinds.append(json.loads(path.read_text())["partitioning"])
                        self.assertEqual(kinds.count("hash"), 1 if name == "broadcast" else 3)

    def test_local_dag_retry_and_cleanup_keep_ai_checkpoint_and_dlq(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        image = self.root / "pixel.ppm"
        image.write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
        input_path = self.root / "input.parquet"
        pq.write_table(pa.table({
            "id": [1, 2, 3], "grp": [1, 1, 2],
            "uri": [image.as_uri(), (self.root / "missing.ppm").as_uri(), image.as_uri()],
        }), input_path)
        sql = """SELECT grp, COUNT(*) AS n, COUNT(get_field(answer, 'value')) AS good
                 FROM (SELECT id, grp, vlm(CAST(id AS VARCHAR), uri, 'vision',
                                      '{"on_error":"envelope","batch_size":1}') AS answer FROM t)
                 GROUP BY grp ORDER BY grp"""
        wrapper = self.root / "fault-worker"
        wrapper.write_text(f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if args[0] == "run-dag-task":
    job = json.loads(Path(args[args.index("--job") + 1]).read_bytes())
    stages = job["dag"]["stages"]
    target = next(stage["stage_id"] + 1 for stage in stages if not stage["retryable"])
    task = tuple(int(args[args.index(flag) + 1]) for flag in ("--stage-id", "--task-id", "--attempt-id"))
    if task == (target, 0, 0):
        print("injected downstream failure", file=sys.stderr)
        sys.exit(17)
os.execv({self.binary!r}, [{self.binary!r}, *args])
""")
        wrapper.chmod(0o700)
        for max_attempts in (1, 2):
            options = dict(sql=sql, worker=wrapper, tables={"t": input_path}, timeout=30,
                           row_key="id", execution_mode="local", concurrency=2,
                           max_attempts=max_attempts, cleanup_intermediate_shuffle=True)
            out = self.root / f"attempts-{max_attempts}"
            if max_attempts == 1:
                with self.assertRaisesRegex(RuntimeError, "injected downstream failure"):
                    stage_sdk.run_dag(output_root=out, **options)
                self.assertTrue(list(out.glob("_dag/stage-*/shuffle/SHUFFLE_MANIFEST.json")))
                self.assertFalse(list(out.glob("_dag/stage-*/RETIRING.json")))
                self.assertFalse(list(out.glob("stages/*/STAGE_MANIFEST.json")))
                continue
            result = stage_sdk.run_dag(output_root=out, **options)
            self.assertEqual(self.rows(out, "SELECT grp, n, good FROM data ORDER BY grp"),
                             [{"grp": 1, "n": 2, "good": 1}, {"grp": 2, "n": 1, "good": 1}])
            self.assertEqual(result, stage_sdk.StageResult.load(out))
            effect, = [stage for stage in result.stages if not stage.retryable]
            self.assertEqual((effect.llm_requests, effect.dlq_rows), (2, 1))
            saved = stage_sdk.StageResult.load(effect.output_root)
            self.assertEqual(pq.read_table(saved.dlq_uris()[0])["row_key"].to_pylist(), [2])
            self.assertTrue(stage_sdk._location(effect.shuffle_manifest_uri).is_file())
            pure = [stage for stage in result.stages if stage.shuffle_manifest_uri and stage.retryable]
            self.assertTrue(pure)
            self.assertTrue(all(not stage_sdk._location(stage.output_root).exists() for stage in pure))
            winners = [json.loads(path.read_text()) for path in out.glob("_dag/stage-*/commits/*.json")]
            self.assertTrue(any(checkpoint["attempt_id"] == 1 for checkpoint in winners))
