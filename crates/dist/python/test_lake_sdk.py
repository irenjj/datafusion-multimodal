# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ray_driver
from stage_sdk import backfill_lance, run_stage
from test_ray_driver import ScriptedExecutor


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


class BackfillDispatchTests(unittest.TestCase):
    def test_exhaustion_cancels_other_fragments_and_does_not_finalize(self):
        failure = (0, 0)
        executor = ScriptedExecutor([(0, [failure]), (0, [(0, 1)])], failures=[failure, (0, 1)])
        args = SimpleNamespace(worker="dist-worker", backfill_dataset="/source",
                               output_root="/stage", execution_mode="task", ray_address=None,
                               timeout=60, concurrency=2, max_attempts=2, scheduling_strategy=None)
        job = {
            "job_fingerprint": "0" * 64,
            "plan": {"plan_fingerprint": "1" * 64},
            "units": [{"fragment_id": 0}, {"fragment_id": 1}],
        }

        def prepare(_worker, command, **_options):
            self.assertEqual(command[0], "prepare-lance-backfill")
            Path(command[-1]).write_text(json.dumps(job))

        with (ExitStack() as stack,
              patch("ray_driver._invoke", side_effect=prepare) as invoke,
              patch("ray_driver.RayExecutor", return_value=executor)):
            with self.assertRaisesRegex(RuntimeError, "split 0 exhausted attempts at 1"):
                ray_driver._run_backfill(stack, args, {})
            self.assertEqual(invoke.call_count, 1)
        self.assertEqual(executor.submitted, [(0, 0), (1, 0), (0, 1)])
        self.assertEqual(executor.cancelled, [(0, 0), (0, 1), (1, 0)])

    def test_receipt_from_revoked_attempt_cannot_win_the_retry(self):
        args = SimpleNamespace(worker="dist-worker", backfill_dataset="/source", output_root="/stage")
        with tempfile.TemporaryDirectory() as tmp:
            worker = ray_driver._BackfillCli(args, tmp, {})
            worker.plan_fingerprint = "1" * 64
            worker.job_fingerprint = "0" * 64
            def receipt(attempt):
                digest = hashlib.sha256(b"0" * 64 + (7).to_bytes(4, "big")
                                        + attempt.to_bytes(4, "big")).hexdigest()
                return {
                    "work_unit": {"fragment_id": 7},
                    "attempt_id": f"{attempt:08x}-{digest}",
                    "plan_fingerprint": "1" * 64,
                }

            class Executor(ScriptedExecutor):
                def result(self, ticket):
                    return receipt(0 if ticket == (7, 1) else ticket[1])

            executor = Executor([(1, []), (0, [(7, 1)]), (0, [(7, 2)])])
            with (patch.object(worker, "plan", return_value={
                    "pending_splits": [{"split_id": 7, "attempt_id": 0}],
                }),
                  patch.object(worker, "finalize", side_effect=lambda: worker.receipts)):
                receipts = ray_driver.drive(
                    worker, lambda: executor, timeout=1, max_attempts=3, clock=lambda: executor.now,
                    receipt_matches=worker.receipt_matches,
                )
            self.assertEqual(receipts, [receipt(2)])
            self.assertEqual(executor.cancelled, [(7, 0)])


@unittest.skipUnless(os.environ.get("DIST_WORKER_LAKE_E2E"),
                     "requires a Lake-enabled dist-worker, local Ray and PyArrow")
class LakeSdkEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.binary = str(Path(os.environ["DIST_WORKER_LAKE_E2E"]).resolve())
        directory = tempfile.TemporaryDirectory(prefix="dist-lake-e2e-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        environment = patch.dict(os.environ, {
            "RAY_USAGE_STATS_ENABLED": "0", "RAY_OVERRIDE_RESOURCES": '{"CPU":2}',
        })
        environment.start()
        self.addCleanup(environment.stop)

    def command(self, *args):
        result = subprocess.run([self.binary, *map(os.fspath, args)], text=True, capture_output=True,
                                timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_parallel_backfill_real_key_shuffle_and_deletions(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [5, 7, 9, 16, 33, 42, 88]
        for mode in ("local", "actor", "task"):
            with self.subTest(mode=mode):
                dataset = self.directory / f"{mode}.lance"
                shutil.copytree(FIXTURES / "lance", dataset)
                originals = {
                    path: (path.stat().st_size, path.stat().st_mtime_ns,
                           hashlib.sha256(path.read_bytes()).hexdigest())
                    for directory in ("data", "_deletions")
                    for path in (dataset / directory).iterdir()
                }
                stage = self.directory / mode
                binding = f"source={dataset}"
                manifest = json.loads(self.command(
                    "run-local", "--lance-table", binding, "--sql",
                    "SELECT id AS row_key, id * 7 AS score FROM source", "--row-key", "row_key",
                    "--output-root", stage,
                ))
                self.assertEqual(len(manifest["splits"]), 3)
                stage_dir = stage / "stages" / manifest["plan_fingerprint"]
                reordered = 0
                for split in manifest["splits"]:
                    file = stage_dir / split["data_rel_path"]
                    table = pq.read_table(file)
                    keys = table["row_key"].to_pylist()
                    reverse = pa.array(list(reversed(range(len(table)))), type=pa.int64())
                    pq.write_table(table.take(reverse), file)
                    actual = pq.read_table(file)["row_key"].to_pylist()
                    self.assertEqual(actual, list(reversed(keys)))
                    reordered += actual != keys
                    split["data_bytes"] = file.stat().st_size
                    split["data_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
                    checkpoint = stage_dir / "splits" / split["split_fingerprint"] / "COMMITTED.json"
                    checkpoint.write_text(json.dumps(split))
                self.assertEqual(reordered, 3)
                (stage_dir / "STAGE_MANIFEST.json").write_text(json.dumps(manifest))

                options = {"pool_size": 2} if mode == "actor" else {}
                version = backfill_lance(dataset, stage, worker=self.binary, execution_mode=mode,
                                         concurrency=2, timeout=45, **options)
                self.assertEqual(version, 3)
                verified = self.directory / f"{mode}-verified"
                self.command("run-local", "--lance-table", binding, "--sql",
                             "SELECT id, score FROM source", "--output-root", verified)
                actual = self.command("query-stage", "--output-root", verified, "--sql",
                                      "SELECT id, score FROM data ORDER BY id")
                self.assertEqual([json.loads(line) for line in actual.splitlines()],
                                 [{"id": i, "score": i * 7} for i in rows])
                for path, expected in originals.items():
                    self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns,
                                      hashlib.sha256(path.read_bytes()).hexdigest()), expected)

    def test_partitioned_paimon_stage_on_local_ray(self):
        for mode in ("actor", "task"):
            with self.subTest(mode=mode):
                stage = self.directory / mode
                options = {"pool_size": 2} if mode == "actor" else {}
                result = run_stage(
                    sql="SELECT id, part FROM items", output_root=stage, worker=self.binary,
                    paimon_tables={"items": FIXTURES / "paimon"}, execution_mode=mode, concurrency=2,
                    timeout=45, **options,
                )
                self.assertEqual(len(result.data_uris()), 3)
                self.assertEqual(result.output_rows, 5)
                self.assertEqual(result.dlq_rows, 0)
                actual = self.command("query-stage", "--output-root", stage, "--sql",
                                      "SELECT id, part FROM data ORDER BY id")
                self.assertEqual([json.loads(line) for line in actual.splitlines()],
                                 [{"id": i, "part": part} for i, part in
                                  ((7, "a"), (9, "a"), (42, "b"), (43, "b"), (99, "c"))])
