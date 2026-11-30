# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import ast
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from ray_driver import (
    RayExecutor, WorkerCli, _download_worker, _inherited_payload, _invoke, _read_payload,
    _read_secrets_file, _s3_worker_location, drive, main,
)


class FakeWorker:
    def __init__(self, split_ids):
        self.split_ids = split_ids
        self.winners = {}
        self.plans = 0

    def plan(self):
        self.plans += 1
        return {
            "pending_splits": [
                {"split_id": split_id, "attempt_id": 0}
                for split_id in self.split_ids
                if split_id not in self.winners
            ]
        }

    def commit(self, receipt):
        artifact = receipt["artifact"]
        split_id = artifact["split_id"]
        assert split_id not in self.winners
        self.winners[split_id] = artifact["attempt_id"]

    def finalize(self):
        assert self.winners.keys() == set(self.split_ids)
        return sorted(self.winners.items())


class ScriptedExecutor:
    def __init__(self, events, failures=(), receipts=None):
        self.events = iter(events)
        self.failures = set(failures)
        self.receipts = receipts or {}
        self.now = 0.0
        self.submitted = []
        self.cancelled = []
        self.read = []

    def submit(self, split_id, attempt_id):
        ticket = (split_id, attempt_id)
        self.submitted.append(ticket)
        return ticket

    def wait(self, active, timeout):
        assert active
        assert timeout >= 0
        elapsed, ready = next(self.events)
        self.now += elapsed
        return ready

    def result(self, ticket):
        self.read.append(ticket)
        if ticket in self.failures:
            raise RuntimeError("worker lost")
        split_id, attempt_id = self.receipts.get(ticket, ticket)
        return {"artifact": {"split_id": split_id, "attempt_id": attempt_id}}

    def cancel(self, ticket):
        self.cancelled.append(ticket)


def run(worker, executor, **kwargs):
    return drive(worker, lambda: executor, clock=lambda: executor.now, **kwargs)


class DriverTests(unittest.TestCase):
    def test_cli_reserves_stdout_for_the_result_even_with_native_writes(self):
        script = """
import json
import os
import ray_driver

def run(output):
    os.write(1, b'native startup message\\n')
    print('python diagnostic')
    print(json.dumps({'output_rows': 3}), file=output)

ray_driver.main = run
ray_driver._cli_main()
os.write(1, b'native shutdown message\\n')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(result.stdout), {"output_rows": 3})
        for diagnostic in ("native startup message", "python diagnostic", "native shutdown message"):
            self.assertIn(diagnostic, result.stderr)

    def test_empty_and_duplicate_pending_inventory(self):
        executor = Mock()
        self.assertEqual(drive(FakeWorker([]), executor), [])
        with self.assertRaisesRegex(ValueError, "Duplicate pending split"):
            drive(FakeWorker([4, 4]), executor)
        executor.assert_not_called()

    def test_replay_shortcut_finishes_before_ray_initialization(self):
        argv = ["ray_driver.py", "--base-output-root", "base", "--output-root", "out",
                "--row-key", "id", "--sql", "SELECT id FROM t", "--execution-mode", "actor"]
        summary = {"output_rows": 8, "llm_requests": 0}
        with (patch.object(sys, "argv", argv),
              patch("ray_driver._invoke", return_value={"result": summary}) as invoke,
              patch("ray_driver._actor_job") as actor_job,
              redirect_stdout(StringIO()) as stdout):
            main()
        actor_job.assert_not_called()
        self.assertEqual(invoke.call_args.args[1][0], "plan-replay-dlq")
        self.assertEqual(json.loads(stdout.getvalue()), summary)

    def test_replay_task_finalizes_prepared_retry_job_before_publishing(self):
        argv = ["ray_driver.py", "--base-output-root", "base", "--output-root", "out",
                "--row-key", "id", "--sql", "SELECT id FROM t", "--table", "t=source",
                "--execution-mode", "task"]
        calls = []
        summary = {"new_data_rows": 1}

        def invoke(_, args, **kwargs):
            calls.append(args[0])
            if args[0] == "plan-replay-dlq":
                Path(args[args.index("--out") + 1]).write_text(json.dumps({
                    "pending_splits": [{"split_id": 0, "attempt_id": 2}],
                }))
                return {"attempt_id": 7}
            if args[0] == "commit-split":
                self.assertEqual(kwargs["receipt"], {"artifact": {"split_id": 0, "attempt_id": 2}})
            if args[0] == "finalize-replay-dlq":
                self.assertEqual(args[-2:], ["--attempt-id", "7"])
                return summary

        executor = ScriptedExecutor([(0, [(0, 2)])])
        with (patch.object(sys, "argv", argv), patch("ray_driver._invoke", side_effect=invoke),
              patch("ray_driver.RayExecutor", return_value=executor),
              redirect_stdout(StringIO()) as stdout):
            main()
        self.assertEqual(calls, ["plan-replay-dlq", "commit-split", "finalize-stage", "finalize-replay-dlq"])
        self.assertEqual(json.loads(stdout.getvalue()), summary)

    def test_timeout_retries_and_discards_late_result(self):
        worker = FakeWorker([0, 1])
        executor = ScriptedExecutor([
            (1, [(1, 0)]),
            (4, []),
            (1, [(0, 0), (0, 1)]),
        ])
        self.assertEqual(run(worker, executor, timeout=5, concurrency=2), [(0, 1), (1, 0)])
        self.assertEqual(executor.submitted, [(0, 0), (1, 0), (0, 1)])
        self.assertEqual(executor.cancelled, [(0, 0)])
        self.assertEqual(executor.read, [(1, 0), (0, 1)])

    def test_worker_failure_and_mismatched_receipt_retry(self):
        worker = FakeWorker([5])
        executor = ScriptedExecutor(
            [(0, [(5, 0)]), (0, [(5, 1)]), (0, [(5, 2)])],
            failures=[(5, 0)],
            receipts={(5, 1): (5, 0)},
        )
        self.assertEqual(run(worker, executor, timeout=5), [(5, 2)])

    def test_interruption_cancels_active_work_and_resumes_from_plan(self):
        worker = FakeWorker([5, 8])
        first = ScriptedExecutor([(0, [(5, 0)])])

        def interrupt(active, timeout):
            if worker.winners:
                raise KeyboardInterrupt
            return ScriptedExecutor.wait(first, active, timeout)

        first.wait = interrupt
        with self.assertRaises(KeyboardInterrupt):
            run(worker, first, timeout=5, concurrency=2)
        self.assertEqual(worker.winners, {5: 0})
        self.assertEqual(first.cancelled, [(8, 0)])

        second = ScriptedExecutor([(0, [(8, 0)])])
        self.assertEqual(run(worker, second, timeout=5), [(5, 0), (8, 0)])
        self.assertEqual(second.submitted, [(8, 0)])
        self.assertEqual(worker.plans, 2)

    def test_attempt_exhaustion_does_not_finalize(self):
        worker = FakeWorker([0])
        executor = ScriptedExecutor([(5, [])])
        with self.assertRaisesRegex(RuntimeError, "split 0 exhausted"):
            run(worker, executor, timeout=5, max_attempts=1)
        self.assertEqual(worker.winners, {})


class RayWorkerTests(unittest.TestCase):
    def test_plan_forwards_all_table_types(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("ray_driver._invoke") as invoke):
            job = Path(directory) / "job.json"
            job.write_text("{}", encoding="utf-8")
            worker = WorkerCli("dist-worker", "SELECT id FROM source", [], job, "output",
                               stage_tables=["prior=input"], stage_dlq_tables=["bad=input"],
                               lance_tables=["source=one.lance", "other=two.lance"])
            self.assertEqual(worker.plan(), {})
            self.assertEqual(invoke.call_args.args[1][7:], [
                "--stage-table", "prior=input",
                "--stage-dlq-table", "bad=input",
                "--lance-table", "source=one.lance",
                "--lance-table", "other=two.lance",
            ])

    def test_cli_validates_bindings_and_task_pool_before_ray(self):
        args = ["ray_driver.py", "--sql=SELECT 1", "--job=unused", "--output-root=unused"]
        cases = [
            ([], "at least one"),
            (["--lance-table=t=", "--execution-mode=task"], "name=path"),
            (["--stage-table=t=prior", "--stage-dlq-table=t=prior"], "Duplicate"),
            (["--lance-table=t=one", "--execution-mode=task", "--pool-size=2"], "only.*actor"),
        ]
        with patch("ray_driver._connect_ray") as connect:
            for flags, message in cases:
                with (self.subTest(flags=flags), redirect_stderr(StringIO()) as stderr,
                      patch.object(sys, "argv", args + flags), self.assertRaises(SystemExit) as error):
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertRegex(stderr.getvalue(), message)
            connect.assert_not_called()

    def test_worker_location(self):
        for local in ("dist-worker", "/shared/dist-worker", Path("bin/dist-worker")):
            self.assertIsNone(_s3_worker_location(local))
        self.assertEqual(
            _s3_worker_location("s3://artifacts/linux/dist%20worker"),
            ("artifacts", "linux/dist worker"),
        )
        for invalid in ("s3:///key", "s3://bucket", "s3://bucket/",
                        "s3://user:pass@bucket/key", "s3://bucket/key?x=1"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "S3 object URI"):
                    _s3_worker_location(invalid)

    def test_stdin_payload_uses_only_object_ref_and_child_environment(self):
        public = {
            "AWS_ENDPOINT": "http://host:80",
            "AWS_COPY_IF_NOT_EXISTS": "header: cf-copy-destination-if-none-match: *",
            "DF_DIST_LLM_BACKEND": "openai",
            "DF_DIST_LLM_PROVIDERS": json.dumps({
                "qwen-openai": {
                    "base_url": "https://qwen.invalid/v1",
                    "api_key_env": "DF_LLM_KEY_QWEN_OPENAI",
                },
                "gpt-gateway": {
                    "base_url": "https://embed.invalid/v1",
                    "api_key_env": "CUSTOM_EMBED_API_KEY",
                    "ca_cert_env": "CUSTOM_EMBED_CA",
                },
            }),
        }
        secrets = {
            "AWS_ACCESS_KEY_ID": "fixture-id",
            "AWS_SECRET_ACCESS_KEY": "fixture-secret",
            "AWS_SESSION_TOKEN": "fixture-session",
            "OPENAI_API_KEY": "fixture-api-key",
            "DF_LLM_KEY_QWEN_OPENAI": "fixture-qwen",
            "CUSTOM_EMBED_API_KEY": "fixture-embed",
            "CUSTOM_EMBED_CA": "-----BEGIN CERTIFICATE-----\nfixture-ca\n",
        }
        payload = {**public, **secrets}
        job_bytes = b'{"pending_splits":[{"split_id":4,"attempt_id":2}]}'
        receipt = {"artifact": {"split_id": 4, "attempt_id": 2}}
        references = {}

        class Ref:
            pass

        def put(value):
            ref = Ref()
            references[ref] = value
            return ref

        def remote(task):
            # Ray resolves top-level ObjectRefs and preserves refs inside containers.
            def submit(*args):
                return put(task(
                    *(references[arg] if isinstance(arg, Ref) else arg for arg in args),
                ))
            task_submit.side_effect = submit
            return SimpleNamespace(remote=task_submit)

        task_submit = Mock()
        ray = Mock()
        ray.is_initialized.return_value = False
        ray.put.side_effect = put
        ray.get.side_effect = references.__getitem__
        ray.wait.side_effect = lambda handles, **_: (handles, [])
        ray.remote.return_value = remote

        def download(bucket, key, target, env):
            self.assertEqual((bucket, key), ("artifacts", "worker"))
            self.assertEqual(env["AWS_ENDPOINT"], "http://host:80")
            self.assertEqual(env["AWS_SECRET_ACCESS_KEY"], secrets["AWS_SECRET_ACCESS_KEY"])
            self.assertNotIn("CUSTOM_EMBED_API_KEY", env)
            self.assertEqual(ray.put.call_args_list[0], call(payload))
            target.write_bytes(b"worker binary")

        final_manifest = {"output_rows": 1}

        def run_worker(args, *, env, **kwargs):
            self.assertEqual({key: env[key] for key in payload}, payload)
            self.assertTrue(payload.keys().isdisjoint(os.environ))
            self.assertTrue(all(value not in " ".join(args) for value in secrets.values()))
            if args[1] == "plan":
                Path(args[args.index("--out") + 1]).write_bytes(job_bytes)
            else:
                self.assertEqual(Path(args[3]).read_bytes(), job_bytes)
            if args[1] == "run-split":
                path = Path(args[0])
                self.assertEqual(path.read_bytes(), b"worker binary")
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)
                self.assertEqual(args[4:], ["--split-id", "4", "--attempt-id", "2"])
                self.assertEqual(kwargs["timeout"], 12)
                return subprocess.CompletedProcess(args, 0, json.dumps(receipt), "")
            if args[1] == "commit-split":
                self.assertEqual(json.loads(kwargs["input"]), receipt)
            if args[1] == "finalize-stage":
                return subprocess.CompletedProcess(args, 0, json.dumps(final_manifest), "")
            return subprocess.CompletedProcess(args, 0, "", "")

        stdin = Mock(wraps=StringIO(json.dumps(payload)))
        stdout, stderr = StringIO(), StringIO()
        with tempfile.TemporaryDirectory() as directory:
            job_path = Path(directory) / "job.json"
            argv = ["ray_driver.py", "--execution-mode", "task",
                    "--worker", "s3://artifacts/worker", "--secrets-stdin",
                    "--ray-address", "auto", "--timeout", "12", "--job", str(job_path),
                    "--sql", "SELECT id FROM t", "--table", "t=input", "--output-root", "output"]
            with (
                patch.dict(sys.modules, {"ray": ray}), patch.dict(os.environ, clear=True),
                patch.object(sys, "argv", argv), patch.object(sys, "stdin", stdin),
                patch("ray_driver._download_worker", side_effect=download),
                patch("ray_driver.subprocess.run", side_effect=run_worker) as run,
                redirect_stdout(stdout), redirect_stderr(stderr),
            ):
                main()
            self.assertFalse(Path(run.call_args_list[1].args[0][0]).exists())
            self.assertEqual(job_path.read_bytes(), job_bytes)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["job.json"])

        ray.init.assert_called_once_with(log_to_driver=False)
        stdin.read.assert_called_once_with()
        self.assertEqual(ray.put.call_args_list, [call(payload), call(job_bytes)])
        worker, job_ref, (payload_ref,), split, attempt, timeout = task_submit.call_args.args
        self.assertEqual((worker, split, attempt, timeout), ("s3://artifacts/worker", 4, 2, 12))
        self.assertEqual(references[job_ref], job_bytes)
        self.assertEqual(references[payload_ref], payload)
        self.assertEqual(ray.get.call_args_list[0], call(payload_ref))
        ray.remote.assert_called_once_with(num_cpus=1, max_retries=0)
        self.assertEqual(json.loads(stdout.getvalue()), final_manifest)
        self.assertEqual(stderr.getvalue(), "")

    def test_ray_connection_modes_and_version_mismatch(self):
        ray = Mock()
        ray.is_initialized.return_value = False
        worker = SimpleNamespace(job_path=Mock(), executable="dist-worker", payload={})
        with patch.dict(sys.modules, {"ray": ray}):
            for address in ("http://dashboard:8265", "https://dashboard"):
                with self.assertRaisesRegex(ValueError, "submit a Ray Job"):
                    RayExecutor(worker, 1, address)
            ray.init.assert_not_called()
            ray.put.assert_not_called()
            RayExecutor(worker, 1, "auto")
            RayExecutor(worker, 1)
            RayExecutor(worker, 1, "ray://cluster:10001")
            self.assertEqual(ray.init.call_args_list, [
                call(log_to_driver=False), call(log_to_driver=False),
                call(address="ray://cluster:10001", log_to_driver=False),
            ])
            ray.init.side_effect = RuntimeError("Version mismatch: Python 3.12 vs 3.10")
            with self.assertRaisesRegex(ValueError, "Run the driver on the head"):
                RayExecutor(worker, 1, "ray://cluster:10001")
            self.assertEqual(ray.put.call_count, 3)

    def test_task_spread_keeps_paimon_aws_settings_at_the_execution_node(self):
        ray = Mock()
        worker = WorkerCli("worker", "SELECT id FROM p", (), "job.json", "/output",
                           paimon_tables=("p=\x1bs\t3://warehouse/items",), payload={
                               "AWS_ACCESS_KEY_ID": "coordinator-key",
                               "AWS_SECRET_ACCESS_KEY": "coordinator-secret",
                               "AWS_SESSION_TOKEN": "coordinator-token",
                               "AWS_ENDPOINT_URL_S3": "https://coordinator-endpoint",
                               "AWS_REGION": "us-test-1",
                               "OPENAI_API_KEY": "inference-key",
                           })
        with patch.dict(sys.modules, {"ray": ray}):
            RayExecutor(worker, 12, scheduling_strategy="SPREAD")
        ray.put.assert_called_once_with({"OPENAI_API_KEY": "inference-key"})
        ray.remote.assert_called_once_with(num_cpus=1, max_retries=0, scheduling_strategy="SPREAD")
        self.assertEqual(worker.payload["AWS_SECRET_ACCESS_KEY"], "coordinator-secret")

    def test_secrets_file_format_permissions_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "secrets.json"
            path.touch(mode=0o600)
            path.write_text('{"OPENAI_API_KEY":"fixture-secret"}')
            self.assertEqual(_read_secrets_file(path), {"OPENAI_API_KEY": "fixture-secret"})
            path.chmod(0o640)
            with self.assertRaisesRegex(ValueError, "permissions 0600"):
                _read_secrets_file(path)
            path.chmod(0o600)
            link = Path(directory) / "link.json"
            link.symlink_to(path)
            with self.assertRaisesRegex(ValueError, "Could not open"):
                _read_secrets_file(link)
            path.write_text('{"OPENAI_API_KEY":12}')
            with self.assertRaisesRegex(ValueError, "JSON object of environment names and string values"):
                _read_secrets_file(path)

    def test_payload_rejects_malformed_or_multiple_values_without_echo(self):
        for value in (
            "fixture-secret",
            '{"KEY":"fixture-secret"} {}',
            '{"INVALID=KEY":"fixture-secret"}',
            '{"KEY":null}',
        ):
            with self.assertRaises(ValueError) as invalid:
                _read_payload(StringIO(value))
            self.assertNotIn("fixture-secret", str(invalid.exception))

    def test_payload_inputs_are_mutually_exclusive(self):
        argv = ["ray_driver.py", "--secrets-stdin", "--secrets-file", "/unused",
                "--sql", "SELECT 1", "--table", "t=input", "--job", "/unused-job",
                "--output-root", "output"]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as stderr:
            with self.assertRaises(SystemExit):
                main()
        self.assertIn("not allowed with argument --secrets-stdin", stderr.getvalue())

    def test_default_payload_inherits_only_worker_settings(self):
        env = {
            "AWS_ENDPOINT": "http://s3.invalid",
            "AWS_COPY_IF_NOT_EXISTS": "multipart",
            "OPENAI_API_KEY": "fixture-key",
            "DF_DIST_LLM_PROVIDERS": '{"provider":{"api_key_env":"NAMED_KEY"}}',
            "NAMED_KEY": "fixture-named-key",
        }
        with patch.dict(os.environ, dict(env, UNRELATED_SECRET="ignored"), clear=True):
            self.assertEqual(_inherited_payload(), env)

    def test_driver_parses_with_python_310_grammar(self):
        source = Path(__file__).with_name("ray_driver.py").read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 10))

    def test_logged_worker_error_redacts_credentials(self):
        result = subprocess.CompletedProcess([], 1, "", "request failed: fixture-secret")
        with patch("ray_driver.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, r"request failed: \[redacted\]"):
                _invoke("worker", ["run-split"], payload={"TEST_KEY": "fixture-secret"})

    def test_stateless_failure_preserves_metrics_and_rejects_secret_diagnostics(self):
        details = {"code": "RATE_LIMITED", "metrics": {"llm_requests": 2}}
        result = subprocess.CompletedProcess([], 1, json.dumps({"error": details}), "failed fixture-secret")
        with patch("ray_driver.subprocess.run", return_value=result) as invoke:
            with self.assertRaisesRegex(RuntimeError, r"failed \[redacted\]") as caught:
                _invoke("worker", ["run-split"], payload={"TEST_KEY": "fixture-secret"}, report_failure=True)
        self.assertEqual(invoke.call_args.kwargs["env"]["DF_DIST_REPORT_ATTEMPT_FAILURE"], "1")
        self.assertEqual(caught.exception.code, "RATE_LIMITED")
        self.assertEqual(caught.exception.metrics, details["metrics"])

    def test_boto3_download_uses_custom_endpoint_region_and_path_style(self):
        boto3 = Mock()
        config = Mock()
        modules = {"boto3": boto3, "botocore.config": SimpleNamespace(Config=config)}
        env = {
            "AWS_ENDPOINT": "http://host:80",
            "AWS_REGION": "us-west-2",
            "AWS_VIRTUAL_HOSTED_STYLE_REQUEST": "false",
        }
        env.update(AWS_ACCESS_KEY_ID="fixture-id", AWS_SECRET_ACCESS_KEY="fixture-secret")
        with patch.dict(sys.modules, modules):
            _download_worker("artifacts", "worker", Path("/tmp/worker"), env)
        config.assert_called_once_with(s3={"addressing_style": "path"})
        boto3.client.assert_called_once_with(
            "s3", endpoint_url="http://host:80", region_name="us-west-2",
            config=config.return_value, aws_access_key_id="fixture-id",
            aws_secret_access_key="fixture-secret",
        )
        boto3.client.return_value.download_file.assert_called_once_with(
            "artifacts", "worker", "/tmp/worker",
        )

    def test_aws_cli_fallback_and_missing_downloader(self):
        env = {"AWS_ENDPOINT": "http://host:80", "AWS_REGION": "us-west-2"}
        with patch.dict(sys.modules, {"boto3": None}), patch.dict(
            os.environ, env, clear=True,
        ), patch("ray_driver.shutil.which", return_value="/bin/aws") as which, patch(
            "ray_driver.subprocess.run",
        ) as run_cli:
            _download_worker("artifacts", "worker", Path("/tmp/worker"), env)
            self.assertEqual(run_cli.call_args.args[0], [
                "/bin/aws", "s3", "cp", "s3://artifacts/worker", "/tmp/worker",
                "--only-show-errors", "--endpoint-url", "http://host:80",
                "--region", "us-west-2",
            ])
            self.assertEqual(run_cli.call_args.kwargs["env"], env)
            which.return_value = None
            with self.assertRaisesRegex(RuntimeError, "requires boto3 or the AWS CLI"):
                _download_worker("artifacts", "worker", Path("/tmp/worker"), env)
