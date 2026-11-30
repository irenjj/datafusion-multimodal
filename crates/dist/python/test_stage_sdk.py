# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

from dataclasses import FrozenInstanceError
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import stage_sdk
from stage_sdk import StageResult, replay_dlq, run_stage


FINGERPRINT = "f" * 64
MANIFEST = "STAGE_MANIFEST.json"
FIRST = "attempts/split-0000000000000000-attempt-0001"
SECOND = "attempts/split-0000000000000010-attempt-0002"


def manifest():
    return {
        "schema": "df-stage-manifest-v1",
        "plan_fingerprint": FINGERPRINT,
        "output_rows": 3,
        "dlq_rows": 1,
        "dlq_by_code": {"TIMEOUT": 1},
        "input_tokens": 45,
        "output_tokens": 18,
        "llm_requests": 4,
        "llm_retries": 1,
        "llm_usage_by_provider": {
            "example": {"input_tokens": 45, "output_tokens": 18, "requests": 4},
        },
        "splits": [
            {
                "schema": "df-checkpoint-v1", "plan_fingerprint": FINGERPRINT,
                "split_fingerprint": "0" * 64, "split_id": 0, "winning_attempt_id": 1,
                "data_rel_path": f"{FIRST}/data.parquet", "output_rows": 1,
                "dlq_rel_path": f"{FIRST}/dlq.parquet", "dlq_rows": 1,
            },
            {
                "schema": "df-checkpoint-v1", "plan_fingerprint": FINGERPRINT,
                "split_fingerprint": "1" * 64, "split_id": 16, "winning_attempt_id": 2,
                "data_rel_path": f"{SECOND}/data.parquet", "output_rows": 2,
                "dlq_rel_path": None, "dlq_rows": 0,
            },
        ],
    }


class S3Error(Exception):
    def __init__(self, code):
        super().__init__("transport error containing credential-value")
        self.response = {"Error": {"Code": code}}


class LanceSdkTests(unittest.TestCase):
    def test_backfill_dispatches_all_modes_and_sends_secrets_over_stdin(self):
        for mode in ("local", "actor", "task"):
            with self.subTest(mode=mode), patch("stage_sdk.subprocess.run") as run:
                run.return_value = subprocess.CompletedProcess([], 0, '{"dataset_version": 3}', "")
                result = stage_sdk.backfill_lance(
                    "/source.lance", "/stage", execution_mode=mode,
                    secrets={"AWS_SECRET_ACCESS_KEY": "fake-secret"},
                )
                self.assertEqual(result, 3)
                command = run.call_args.args[0]
                self.assertIn(f"--execution-mode={mode}", command)
                self.assertIn("--secrets-stdin", command)
                self.assertNotIn("fake-secret", " ".join(command))
                self.assertEqual(json.loads(run.call_args.kwargs["input"]),
                                 {"AWS_SECRET_ACCESS_KEY": "fake-secret"})

    def test_backfill_reads_secrets_file_via_stdin_and_checks_permissions(self):
        with tempfile.TemporaryDirectory() as tmp, patch("stage_sdk.subprocess.run") as run:
            path = Path(tmp) / "worker.json"
            path.write_text('{"AWS_SESSION_TOKEN":"fixture-token"}')
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "permissions 0600"):
                stage_sdk.backfill_lance("/source.lance", "/stage", secrets_file=path)
            run.assert_not_called()
            path.chmod(0o600)
            run.return_value = subprocess.CompletedProcess([], 0, '{"dataset_version": 3}', "")
            self.assertEqual(stage_sdk.backfill_lance("/source.lance", "/stage", secrets_file=path), 3)
            self.assertTrue(all(str(path) not in arg for arg in run.call_args.args[0]))
            self.assertEqual(json.loads(run.call_args.kwargs["input"]),
                             {"AWS_SESSION_TOKEN": "fixture-token"})

    def test_backfill_validates_scheduler_options_and_redacts_failures(self):
        for options in (
            {"execution_mode": "invalid"}, {"execution_mode": "task", "pool_size": 2},
            {"execution_mode": "local", "ray_address": "auto"},
            {"execution_mode": "local", "timeout": 0}, {"concurrency": 0}, {"max_attempts": 0},
            {"secrets": {}, "secrets_file": "unused"},
        ):
            with self.subTest(options=options), patch("stage_sdk.subprocess.run") as run:
                with self.assertRaises(ValueError):
                    stage_sdk.backfill_lance("/source.lance", "/stage", **options)
                run.assert_not_called()
        with patch("stage_sdk.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 1, "", "gateway echoed fake-secret")
            with self.assertRaisesRegex(RuntimeError, r"gateway echoed \[redacted\]") as caught:
                stage_sdk.backfill_lance(
                    "/source.lance", "/stage", secrets={"AWS_SECRET_ACCESS_KEY": "fake-secret"},
                )
            self.assertNotIn("fake-secret", str(caught.exception))

    def test_build_index_invokes_the_worker_and_returns_its_result(self):
        with patch("ray_driver._invoke", return_value={"dataset_version": 4, "index_name": "v"}) as invoke:
            result = stage_sdk.build_lance_index(
                "/source.lance", "embedding", kind="vector", num_partitions=3,
                metric="dot", name="v",
            )
        self.assertEqual(result, {"dataset_version": 4, "index_name": "v"})
        self.assertEqual(invoke.call_args.args[1][-6:],
                         ["--num-partitions", "3", "--metric", "dot", "--name", "v"])

    def test_stage_sdk_passes_paimon_bindings_and_checks_duplicates(self):
        with patch("stage_sdk.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Duplicate table name"):
                run_stage(sql="SELECT id FROM p", output_root="/stage",
                          paimon_tables={"p": "/paimon"}, lance_tables={"p": "/lance"})
            run.assert_not_called()
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(manifest()), "")
            result = run_stage(sql="SELECT id FROM p", output_root="/stage",
                               paimon_tables={"p": Path("/paimon")})
            self.assertEqual(result.output_rows, 3)
            self.assertIn("--paimon-table=p=/paimon", run.call_args.args[0])


class StageResultTests(unittest.TestCase):
    def test_empty_manifest_returns_empty_inventories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MANIFEST
            doc = manifest()
            doc.update(splits=[], output_rows=0, dlq_rows=0, dlq_by_code={})
            path.write_text(json.dumps(doc), encoding="utf-8")
            result = StageResult.from_manifest(path)
            self.assertEqual((result.output_rows, result.dlq_rows), (0, 0))
            self.assertEqual((result.data_uris(), result.dlq_uris()), ([], []))

    def test_duplicate_split_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MANIFEST
            for field, message in (
                ("split_id", "strictly increasing"),
                ("split_fingerprint", "checkpoint fingerprint"),
            ):
                with self.subTest(field=field):
                    doc = manifest()
                    doc["splits"][1][field] = doc["splits"][0][field]
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        StageResult.from_manifest(path)

    def test_read_only_metrics_and_local_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stage = root / "stages" / FINGERPRINT
            stage.mkdir(parents=True)
            (stage / MANIFEST).write_text(json.dumps(manifest()), encoding="utf-8")
            (root / "stages" / ("b" * 64)).mkdir()
            dirty = stage / "attempts/split-0000000000000000-attempt-0000"
            dirty.mkdir(parents=True)
            for name in ("data.parquet", "dlq.parquet"):
                (dirty / name).touch()

            result = StageResult.load(root)
            self.assertEqual(result, StageResult.load(stage))
            self.assertEqual(result, StageResult.from_manifest((stage / MANIFEST).as_uri()))
            self.assertEqual(result.plan_fingerprint, FINGERPRINT)
            self.assertEqual((result.output_rows, result.dlq_rows), (3, 1))
            self.assertEqual(result.dlq_by_code, {"TIMEOUT": 1})
            self.assertEqual((result.input_tokens, result.output_tokens), (45, 18))
            self.assertEqual((result.llm_requests, result.llm_retries), (4, 1))
            self.assertEqual(dict(result.llm_usage_by_provider["example"]), {
                "input_tokens": 45, "output_tokens": 18, "requests": 4,
            })
            self.assertEqual(result.data_uris(), [
                str(stage / FIRST / "data.parquet"), str(stage / SECOND / "data.parquet"),
            ])
            self.assertEqual(result.dlq_uris(), [str(stage / FIRST / "dlq.parquet")])
            result.data_uris().clear()
            self.assertEqual(len(result.data_uris()), 2)
            with self.assertRaises(FrozenInstanceError):
                result.output_rows = 99
            with self.assertRaises(TypeError):
                result.dlq_by_code["TIMEOUT"] = 99
            with self.assertRaises(TypeError):
                result.llm_usage_by_provider["example"]["input_tokens"] = 99

    def test_older_manifests_and_absent_dlq(self):
        doc = manifest()
        for name in ("input_tokens", "output_tokens", "llm_requests", "llm_retries", "llm_usage_by_provider"):
            del doc[name]
        doc.update(dlq_rows=0, dlq_by_code={})
        doc["splits"][0].update(dlq_rows=0, dlq_rel_path=None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MANIFEST
            path.write_text(json.dumps(doc), encoding="utf-8")
            result = StageResult.from_manifest(path)
        self.assertEqual(result.dlq_uris(), [])
        self.assertEqual((result.input_tokens, result.output_tokens, result.llm_requests, result.llm_retries), (0, 0, 0, 0))
        self.assertEqual(result.llm_usage_by_provider, {})

    def test_bad_paths_and_ambiguous_job_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "No STAGE_MANIFEST"):
                StageResult.load(root)
            stage = root / "stages" / FINGERPRINT
            stage.mkdir(parents=True)
            path = stage / MANIFEST
            for relative in ("../data.parquet", "/data.parquet", f"{SECOND}/data.parquet"):
                with self.subTest(relative=relative):
                    doc = manifest()
                    doc["splits"][0]["data_rel_path"] = relative
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid manifest data.parquet path"):
                        StageResult.from_manifest(path)
            path.write_text(json.dumps(manifest()), encoding="utf-8")
            second = root / "stages" / ("a" * 64)
            second.mkdir()
            (second / MANIFEST).write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Multiple finalized stages"):
                StageResult.load(root)
            with self.assertRaisesRegex(ValueError, "does not match the manifest plan fingerprint"):
                StageResult.load(second)
            self.assertEqual(StageResult.load(stage).output_rows, 3)

    def test_s3_manifest_resolution_is_metadata_only(self):
        client = Mock()
        prefix = "job output/stages/"
        stage = prefix + FINGERPRINT
        skipped = prefix + ("b" * 64)
        client.get_paginator.return_value.paginate.return_value = [{"CommonPrefixes": [
            {"Prefix": skipped + "/"}, {"Prefix": stage + "/"},
        ]}]
        client.head_object.side_effect = [S3Error("404"), {}]
        client.get_object.side_effect = [
            S3Error("NoSuchKey"), {"Body": io.BytesIO(json.dumps(manifest()).encode())},
            {"Body": io.BytesIO(json.dumps(manifest()).encode())},
        ]
        with patch("stage_sdk._s3_client", return_value=client):
            result = StageResult.load("s3://results/job%20output/")
            self.assertEqual(result, StageResult.from_manifest(f"s3://results/{stage}/{MANIFEST}"))
        client.get_paginator.assert_called_once_with("list_objects_v2")
        client.get_paginator.return_value.paginate.assert_called_once_with(
            Bucket="results", Prefix=prefix, Delimiter="/",
        )
        self.assertEqual([call.kwargs["Key"] for call in client.get_object.call_args_list], [
            f"job output/{MANIFEST}", f"{stage}/{MANIFEST}", f"{stage}/{MANIFEST}",
        ])
        s3_stage = f"s3://results/job%20output/stages/{FINGERPRINT}"
        self.assertEqual(result.data_uris(), [f"{s3_stage}/{FIRST}/data.parquet", f"{s3_stage}/{SECOND}/data.parquet"])
        self.assertEqual(result.dlq_uris(), [f"{s3_stage}/{FIRST}/dlq.parquet"])

    def test_s3_errors_omit_transport_details(self):
        client = Mock()
        client.get_object.side_effect = S3Error("AccessDenied")
        with patch("stage_sdk._s3_client", return_value=client):
            with self.assertRaisesRegex(OSError, "check AWS settings and permissions") as error:
                StageResult.from_manifest(f"s3://results/stage/{MANIFEST}")
        self.assertNotIn("credential-value", str(error.exception))
        client.get_object.assert_called_once()
        self.assertIn("source=s3_manifest", str(error.exception))
        self.assertIn("bytes=unknown", str(error.exception))
        with self.assertRaisesRegex(ValueError, "without embedded credentials") as error:
            StageResult.from_manifest("s3://user:credential-value@results/stage/manifest")
        self.assertNotIn("credential-value", str(error.exception))

    def test_s3_complete_invalid_json_reports_location_without_retry_or_body(self):
        uri = f"s3://results/stage/{MANIFEST}"
        content = b'{"unexpected":"private-manifest-body"}\ninvalid'
        body = io.BytesIO(content)
        client = Mock()
        client.get_object.return_value = {"Body": body, "ContentLength": len(content)}
        with patch("stage_sdk._s3_client", return_value=client):
            with self.assertRaisesRegex(ValueError, "Invalid stage manifest JSON") as error:
                StageResult.from_manifest(uri)
        detail = str(error.exception)
        for field in ("source=s3_manifest", uri, f"bytes={len(content)}", "line=2 column=1"):
            self.assertIn(field, detail)
        self.assertNotIn("private-manifest-body", detail)
        client.get_object.assert_called_once()
        self.assertTrue(body.closed)

    def test_invalid_dynamic_manifest_keys_do_not_enter_errors(self):
        doc = manifest()
        doc["dlq_by_code"] = {"private-manifest-field": "invalid"}
        client = Mock()
        client.get_object.return_value = {"Body": io.BytesIO(json.dumps(doc).encode())}
        with patch("stage_sdk._s3_client", return_value=client):
            with self.assertRaisesRegex(ValueError, "dlq_by_code") as error:
                StageResult.from_manifest(f"s3://results/stage/{MANIFEST}")
        self.assertNotIn("private-manifest-field", str(error.exception))
        client.get_object.assert_called_once()

    def test_s3_retries_only_typed_get_failures_and_conditions_the_second_body_read(self):
        try:
            from botocore.exceptions import ClientError, IncompleteReadError
        except ImportError:
            self.skipTest("requires optional botocore")
        data = json.dumps(manifest()).encode()
        body = Mock()
        body.read.side_effect = IncompleteReadError(actual_bytes=17, expected_bytes=len(data))
        version = '"immutable-object-version"'
        client = Mock()
        client.get_object.side_effect = [
            ClientError({"Error": {"Code": "SlowDown", "Message": "private-service-body"},
                         "ResponseMetadata": {"HTTPStatusCode": 503}}, "GetObject"),
            {"Body": body, "ContentLength": len(data), "ETag": version},
            {"Body": io.BytesIO(data), "ContentLength": len(data)},
        ]
        uri = f"s3://results/stage/{MANIFEST}"
        request = {"Bucket": "results", "Key": f"stage/{MANIFEST}"}
        with (patch("stage_sdk._s3_client", return_value=client),
              patch("stage_sdk.time.sleep") as sleep, self.assertLogs("stage_sdk", "DEBUG") as logs):
            self.assertEqual(StageResult.from_manifest(uri).output_rows, 3)
        self.assertEqual(client.get_object.call_args_list, [
            call(**request), call(**request), call(**request, IfMatch=version),
        ])
        body.close.assert_called_once()
        self.assertEqual(sleep.call_args_list, [call(0.1), call(0.2)])
        text = "\n".join(logs.output)
        for field in ("source=s3_manifest", uri, "bytes=17", "reason=incomplete_body"):
            self.assertIn(field, text)
        self.assertNotIn("private-service-body", text)
        self.assertNotIn("immutable-object-version", text)

    def test_missing_changed_and_authorization_errors_are_not_retried(self):
        for code, expected in (
            ("NoSuchKey", FileNotFoundError), ("PreconditionFailed", OSError),
            ("SignatureDoesNotMatch", OSError),
        ):
            client = Mock()
            client.get_object.side_effect = S3Error(code)
            with self.subTest(code=code), patch("stage_sdk._s3_client", return_value=client):
                with self.assertRaises(expected) as error:
                    StageResult.from_manifest(f"s3://results/stage/{MANIFEST}")
            self.assertNotIn("credential-value", str(error.exception))
            client.get_object.assert_called_once()

    def test_truncated_s3_read_stops_at_retry_limit(self):
        client = Mock()
        client.get_object.side_effect = [
            {"Body": io.BytesIO(b"short"), "ContentLength": 20} for _ in range(3)
        ]
        with (patch("stage_sdk._s3_client", return_value=client),
              patch("stage_sdk.time.sleep") as sleep):
            with self.assertRaisesRegex(OSError, "bytes=5 expected_bytes=20 reason=length_mismatch attempt=3"):
                StageResult.from_manifest(f"s3://results/stage/{MANIFEST}")
        self.assertEqual(client.get_object.call_count, 3)
        self.assertEqual(sleep.call_count, 2)


class RunStageTests(unittest.TestCase):
    def test_input_dialect_is_explicit_and_sql_is_forwarded_unchanged(self):
        sql = r"SELECT CAST('O\'Brien' AS STRING) AS `a``b` FROM t"
        cases = (
            (run_stage, {"tables": {"t": "/input"}}),
            (stage_sdk.run_dag, {"tables": {"t": "/input"}}),
            (replay_dlq, {"base_output_root": "/base", "row_key": "id"}),
        )
        for run_sql, kwargs in cases:
            with self.subTest(entry=run_sql.__name__), patch("stage_sdk.subprocess.run") as run:
                run.return_value = subprocess.CompletedProcess([], 1, b"", b"stop after dispatch")
                for dialect in (None, "ansi", "spark", "starrocks"):
                    with self.assertRaisesRegex(RuntimeError, "stop after dispatch"):
                        run_sql(sql=sql, output_root="/output", input_dialect=dialect, **kwargs)
                    args = run.call_args.args[0]
                    self.assertIn(f"--sql={sql}", args)
                    if dialect is None:
                        self.assertNotIn("--input-dialect", args)
                    else:
                        self.assertEqual(args[args.index("--input-dialect") + 1], dialect)
                run.reset_mock()
                with self.assertRaisesRegex(ValueError, "input_dialect"):
                    run_sql(sql=sql, output_root="/output", input_dialect="auto", **kwargs)
                run.assert_not_called()

    def test_driver_stdout_error_is_byte_accurate_and_does_not_fall_back_or_retry(self):
        content = '{"label":"私有正文"}\nunexpected worker log'.encode()
        with (patch("stage_sdk.subprocess.run") as run,
              patch("stage_sdk._s3_client") as s3):
            run.return_value = subprocess.CompletedProcess([], 0, content, b"")
            with self.assertRaisesRegex(ValueError, "Invalid stage manifest JSON") as error:
                run_stage(sql="SELECT id FROM t", tables={"t": "/input"}, output_root="s3://results/job")
        detail = str(error.exception)
        for field in ("source=driver_stdout", "Ray stage driver", f"bytes={len(content)}", "line=2 column=1"):
            self.assertIn(field, detail)
        self.assertNotIn("私有正文", detail)
        self.assertNotIn("unexpected worker log", detail)
        self.assertNotIn("text", run.call_args.kwargs)
        run.assert_called_once()
        s3.assert_not_called()

    def test_paimon_s3_binding_and_spread_reach_driver_arguments(self):
        with patch("stage_sdk.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(manifest()).encode(), b"")
            result = run_stage(sql="SELECT id FROM p", output_root="/output",
                               paimon_tables={"p": "s3://warehouse/table"}, scheduling_strategy="SPREAD")
            self.assertEqual(result.output_rows, 3)
            self.assertIn("--paimon-table=p=s3://warehouse/table", run.call_args.args[0])
            self.assertIn("--scheduling-strategy=SPREAD", run.call_args.args[0])
        with patch("stage_sdk.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "credential-free") as error:
                run_stage(sql="SELECT id FROM p", output_root="/output",
                          paimon_tables={"p": "s3://user:private-value@warehouse/table"})
            self.assertNotIn("private-value", str(error.exception))
            run.assert_not_called()

    def test_runs_through_driver_cli_with_temporary_job(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke):
            invoke.return_value = subprocess.CompletedProcess([], 0, json.dumps(manifest()), "")
            result = run_stage(
                sql="SELECT id FROM items", tables={"items": Path("input.parquet")},
                row_key="id", output_root=directory, worker=Path("/bin/dist-worker"),
                ray_address="auto", concurrency=2, timeout=5, max_attempts=2,
            )
            (args,) = invoke.call_args.args
            self.assertEqual(args[:2], [sys.executable, "-B"])
            self.assertEqual(Path(args[2]).name, "ray_driver.py")
            job_path = Path(args[args.index("--job") + 1])
            self.assertFalse(job_path.parent.exists())
            root = Path(directory).resolve()
            self.assertEqual(set(args[3:]) - {"--job", str(job_path)}, {
                "--worker=/bin/dist-worker", "--sql=SELECT id FROM items", "--table=items=input.parquet",
                f"--output-root={root}", "--row-key=id", "--ray-address=auto", "--concurrency=2",
                "--timeout=5", "--max-attempts=2",
            })
            self.assertEqual(result.data_uris()[0], str(root / "stages" / FINGERPRINT / FIRST / "data.parquet"))

    def test_passes_worker_and_scheduler_options_and_secrets_through_stdin(self):
        secrets = {"OPENAI_API_KEY": "fixture-private-key"}
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke):
            def driver(args, *, input, **kwargs):
                job = Path(args[args.index("--job") + 1])
                self.assertEqual(list(job.parent.iterdir()), [])
                self.assertEqual(json.loads(input), secrets)
                self.assertNotIn(secrets["OPENAI_API_KEY"], " ".join(args))
                self.assertTrue({
                    "--execution-mode=actor", "--pool-size=2", "--max-global-inflight=1",
                    "--max-splits-per-minute=15", "--secrets-stdin",
                    "--stage-table=upstream=/prior",
                    "--stage-dlq-table=bad=s3://results/prior",
                    "--lance-table=clips=/shared/clips.lance",
                }.issubset(args))
                return subprocess.CompletedProcess([], 1, "", "denied fixture-private-key")

            invoke.side_effect = driver
            with self.assertRaisesRegex(RuntimeError, r"denied \[redacted\]"):
                run_stage(
                    sql="SELECT id FROM clips", output_root=directory, execution_mode="actor",
                    pool_size=2, max_global_inflight=1, splits_per_minute=15,
                    stage_tables={"upstream": Path("/prior")},
                    stage_dlq_tables=["bad=s3://results/prior"],
                    lance_tables=["clips=/shared/clips.lance"], secrets=secrets,
                )
            invoke.assert_called_once()

    def test_secrets_file_requires_0600_and_redacts_values(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke):
            path = Path(directory) / "secrets.json"
            path.write_text(json.dumps({"OPENAI_API_KEY": "file-private-key"}), encoding="utf-8")
            path.chmod(0o644)
            options = dict(sql="SELECT id FROM t", tables=["t=input"], output_root=directory,
                           secrets_file=path, execution_mode="task")
            with self.assertRaisesRegex(ValueError, "0600"):
                run_stage(**options)
            invoke.assert_not_called()
            path.chmod(0o600)
            invoke.return_value = subprocess.CompletedProcess([], 1, "", "denied file-private-key")
            with self.assertRaisesRegex(RuntimeError, r"denied \[redacted\]"):
                run_stage(**options)
            self.assertIn(f"--secrets-file={path}", invoke.call_args.args[0])
            self.assertIn("--execution-mode=task", invoke.call_args.args[0])

    def test_rejects_invalid_options_before_launching(self):
        options = dict(sql="SELECT id FROM t", output_root="/output")
        cases = [
            ({}, "at least one"),
            ({"tables": ["bad"]}, "name=path"),
            ({"tables": ["t="]}, "name=path"),
            ({"tables": ["t=one", "t=two"]}, "Duplicate"),
            ({"tables": ["t=one"], "lance_tables": ["t=two"]}, "Duplicate"),
        ]
        for invalid, message in [
            ({"execution_mode": "worker"}, "execution-mode"),
            ({"execution_mode": "task", "pool_size": 2}, "only.*actor"),
            ({"pool_size": 0}, "pool-size"),
            ({"max_global_inflight": True}, "max-global-inflight"),
            ({"splits_per_minute": 0}, "splits-per-minute"),
            ({"concurrency": 0}, "concurrency"),
            ({"timeout": float("nan")}, "timeout"),
            ({"max_rpm": float("nan")}, "max-rpm"),
            ({"max_tpm": 0}, "max-tpm"),
            ({"adaptive_cooldown": 1}, "adaptive-concurrency"),
            ({"max_attempts": -1}, "max-attempts"),
            ({"secrets": {}, "secrets_file": "/unused"}, "mutually exclusive"),
            ({"secrets": {"KEY=invalid": "value"}}, "environment names"),
            ({"secrets": {"KEY": 7}}, "string values"),
        ]:
            cases.append(({"tables": ["t=input"], **invalid}, message))
        with patch("stage_sdk.subprocess.run") as invoke:
            for invalid, message in cases:
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, message):
                    run_stage(**options, **invalid)
            invoke.assert_not_called()

    def test_quota_and_aimd_options_and_transient_report(self):
        stats = {"decreases": 2, "min_effective_concurrency": 1, "quota_waits": 3}
        with patch("stage_sdk.subprocess.run") as invoke:
            invoke.return_value = subprocess.CompletedProcess(
                [], 0, json.dumps({**manifest(), "rate_limit_stats": stats}), "",
            )
            result = run_stage(
                sql="SELECT id FROM t", tables={"t": "input"}, output_root="/out",
                max_rpm=50, max_tpm=1000, adaptive_concurrency=True,
                adaptive_cooldown=2.5, adaptive_increase_every=3,
            )
        self.assertTrue({
            "--max-rpm=50", "--max-tpm=1000", "--adaptive-concurrency",
            "--adaptive-cooldown=2.5", "--adaptive-increase-every=3",
        }.issubset(invoke.call_args.args[0]))
        self.assertEqual(result.rate_limit_stats, stats)
        with self.assertRaises(TypeError):
            result.rate_limit_stats["decreases"] = 9

    def test_import_does_not_require_ray_or_driver(self):
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent)}
        subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; sys.modules['ray'] = sys.modules['ray_driver'] = None; import stage_sdk"],
            env=env, check=True, capture_output=True,
        )

    def test_driver_failure_preserves_diagnostics_and_redacts_credentials(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke,
              patch.dict("os.environ", {"AWS_SECRET_ACCESS_KEY": "credential-value"})):
            invoke.return_value = subprocess.CompletedProcess([], 1, "", "Access denied credential-value")
            with self.assertRaisesRegex(RuntimeError, "Access denied") as error:
                run_stage(sql="SELECT id FROM t", tables=["t=input.parquet"], output_root=directory)
            self.assertNotIn("credential-value", str(error.exception))


class ReplayDlqTests(unittest.TestCase):
    def test_replay_returns_standard_stage_result_and_uses_secrets_stdin(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke):
            root = Path(directory)
            invoke.return_value = subprocess.CompletedProcess([], 0, json.dumps({
                **manifest(), "prev_data_rows": 2, "new_data_rows": 1, "remaining_dlq_rows": 1,
            }), "")
            result = replay_dlq(
                base_output_root=root / "base", output_root=root / "out",
                sql="SELECT id FROM items", tables={"items": root / "input.parquet"},
                row_key="id", execution_mode="actor", ray_address="auto",
                batch_size=16, pool_size=2, secrets={"PROVIDER_KEY": "sentinel-secret"},
            )
            (args,) = invoke.call_args.args
            self.assertEqual(Path(args[2]).name, "ray_driver.py")
            self.assertIn(f"--base-output-root={root / 'base'}", args)
            self.assertIn("--execution-mode=actor", args)
            self.assertIn("--batch-size=16", args)
            self.assertIn("--pool-size=2", args)
            self.assertIn("--secrets-stdin", args)
            self.assertNotIn("sentinel-secret", " ".join(args))
            self.assertEqual(json.loads(invoke.call_args.kwargs["input"]), {
                "PROVIDER_KEY": "sentinel-secret",
            })
            self.assertEqual(result.data_uris()[0], str(root / "out" / FIRST / "data.parquet"))
            self.assertEqual((result.output_rows, result.dlq_rows), (3, 1))

    def test_replay_quotas_imply_ray_and_conflicting_options_fail_early(self):
        options = dict(base_output_root="/base", output_root="/out", sql="SELECT id FROM t",
                       row_key="id", max_rpm=100, max_tpm=200, adaptive_concurrency=True)
        with patch("stage_sdk.subprocess.run") as invoke:
            with self.assertRaisesRegex(ValueError, "require actor or task"):
                replay_dlq(**options, execution_mode="local")
            with self.assertRaisesRegex(ValueError, "pool-size.*only.*actor"):
                replay_dlq(**options, execution_mode="task", pool_size=2)
            invoke.assert_not_called()
            invoke.return_value = subprocess.CompletedProcess([], 0, json.dumps(manifest()), "")
            replay_dlq(**options)
        self.assertTrue({
            "--execution-mode=actor", "--max-rpm=100", "--max-tpm=200", "--adaptive-concurrency",
        }.issubset(invoke.call_args.args[0]))

    def test_replay_redacts_explicit_secrets_on_failure(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch("stage_sdk.subprocess.run") as invoke):
            invoke.return_value = subprocess.CompletedProcess([], 1, "", "error sentinel-secret")
            with self.assertRaisesRegex(RuntimeError, r"error \[redacted\]") as error:
                replay_dlq(
                    base_output_root=Path(directory) / "base", output_root=directory,
                    sql="SELECT id FROM t", row_key="id", execution_mode="local",
                    secrets={"KEY": "sentinel-secret"},
                )
            self.assertNotIn("sentinel-secret", str(error.exception))


class GcStageTests(unittest.TestCase):
    def test_gc_worker_arguments_and_json_report(self):
        payload = {"candidate_objects": 3, "candidate_bytes": 17, "deleted_objects": 0}
        with patch("ray_driver._invoke", return_value=payload) as invoke:
            self.assertEqual(stage_sdk.gc_stage("s3://test/out", dry_run=True, worker="worker"), payload)
        self.assertEqual(invoke.call_args.args, (
            "worker", ["gc-stage", "--output-root", "s3://test/out", "--dry-run"],
        ))


@unittest.skipUnless(os.environ.get("DIST_WORKER_REPLAY_E2E"),
                     "requires an AI-enabled dist-worker, PyArrow and local Ray")
class ReplayEndToEndTests(unittest.TestCase):
    def test_replays_with_local_worker_ray_actor_and_ray_task(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import ray

        binary = Path(os.environ["DIST_WORKER_REPLAY_E2E"]).resolve()
        driver = Path(__file__).with_name("ray_driver.py").resolve()
        env = {
            name: value for name, value in os.environ.items()
            if not name.startswith(("AWS_", "MINIO_", "OPENAI_", "DF_DIST_LLM_"))
            and name != "RAY_ADDRESS"
        }
        env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
        env["DF_DIST_LLM_BACKEND"] = "mock"
        with tempfile.TemporaryDirectory(prefix="dist-dlq-e2e-") as directory:
            root = Path(directory)
            image = root / "image.ppm"
            image.write_bytes(b"P6\n1 1\n255\n\xff\0\0")
            valid, invalid = image.as_uri(), (root / "absent.ppm").as_uri()
            source = root / "source.parquet"
            base, local = root / "base", root / "local"
            pq.write_table(pa.table({
                "id": ["already-ok", "recovered", "still-failed"],
                "old_uri": [valid, invalid, invalid],
                "new_uri": [valid, valid, invalid],
            }), source)
            sql = """SELECT id, vlm(id, {uri}, '{model}', '{{"on_error":"envelope"}}') AS label FROM t"""
            initial = subprocess.run(
                [binary, "run-local", "--sql", sql.format(uri="old_uri", model="base"),
                 "--table", f"t={source}", "--output-root", str(base), "--row-key", "id"],
                env=env, capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(initial.returncode, 0, initial.stderr)
            retry_sql = sql.format(uri="new_uri", model="retry")

            def check_result(result, out):
                self.assertEqual(result, StageResult.load(out))
                self.assertEqual((result.output_rows, result.dlq_rows, result.llm_requests), (2, 1, 1))
                self.assertEqual(result.llm_usage_by_provider["default"]["requests"], 1)
                rows = [row for path in result.data_uris() for row in pq.read_table(path).to_pylist()]
                self.assertEqual(sorted(rows, key=lambda row: row["id"]), [
                    {"id": "already-ok", "label": "mock[base]: already-ok"},
                    {"id": "recovered", "label": "mock[retry]: recovered"},
                ])
                self.assertEqual(pq.read_table(result.dlq_uris()[0])["row_key"].to_pylist(), ["still-failed"])

            with patch.dict(os.environ, env, clear=True):
                check_result(replay_dlq(
                    base_output_root=base, output_root=local, sql=retry_sql,
                    row_key="id", tables={"t": source}, worker=binary, batch_size=1,
                ), local)
                orphan = local / "attempts" / "split-0000000000000000-attempt-f00d" / "dlq.parquet"
                orphan.parent.mkdir()
                orphan.write_bytes(b"late orphan")
                reserved = local / "_replay" / "00000000" / "RESERVED"
                reservation = reserved.read_bytes()
                dry = stage_sdk.gc_stage(local, dry_run=True, worker=binary)
                self.assertEqual((dry["candidate_objects"], dry["candidate_bytes"]), (1, 11))
                self.assertGreaterEqual(dry["replay_bytes"], len(reservation))
                self.assertTrue(orphan.is_file())
                actual = stage_sdk.gc_stage(local, worker=binary)
                self.assertEqual(actual["deleted_objects"], 1)
                self.assertFalse(orphan.exists())
                self.assertEqual(reserved.read_bytes(), reservation)
                check_result(StageResult.load(local), local)
                ray_context = ray.init(address="local", num_cpus=2, include_dashboard=False,
                                       object_store_memory=80 * 1024**2)
                self.addCleanup(ray.shutdown)
                for mode in ("actor", "task"):
                    with self.subTest(mode=mode):
                        out = root / mode
                        secret = "fixture-only-secret"
                        result = subprocess.run(
                            [binary, "replay-dlq", "--base-output-root", str(base),
                             "--output-root", str(out), "--sql", retry_sql, "--row-key", "id",
                             "--table", f"t={source}", "--batch-size", "1", "--concurrency", "2",
                             "--max-rpm", "100", "--max-tpm", "50000", "--adaptive-concurrency",
                             "--execution-mode", mode, "--ray-driver", str(driver),
                             "--ray-address", ray_context.address_info["gcs_address"], "--secrets-stdin"],
                            input=json.dumps({"OPENAI_API_KEY": secret}), capture_output=True,
                            text=True, timeout=120, check=False,
                        )
                        self.assertNotIn(secret, result.stdout + result.stderr)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        summary = json.loads(result.stdout)
                        self.assertEqual(summary["remaining_dlq_rows"], 1)
                        self.assertEqual(summary["rate_limit_stats"]["min_effective_concurrency"], 2)
                        check_result(StageResult._from_document(summary, out), out)


@unittest.skipUnless(os.environ.get("DIST_WORKER_429_E2E"),
                     "requires an HTTP-enabled dist-worker, PyArrow and local Ray")
class ThrottlingEndToEndTests(unittest.TestCase):
    def test_ray_actors_and_tasks_back_off_on_a_failed_429_attempt(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        import pyarrow as pa
        import pyarrow.parquet as pq
        import ray

        class Provider(BaseHTTPRequestHandler):
            requests = 0

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                Provider.requests += 1
                if Provider.requests % 2:
                    self.send_response(429)
                    body = b'{"error":{"message":"fixture rate limit"}}'
                else:
                    self.send_response(200)
                    body = b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":4,"completion_tokens":1}}'
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        binary = Path(os.environ["DIST_WORKER_429_E2E"]).resolve()
        worker_env = {key: value for key, value in os.environ.items()
                      if not key.startswith(("AWS_", "MINIO_", "OPENAI_", "DF_DIST_LLM_"))
                      and key != "RAY_ADDRESS"}
        with (tempfile.TemporaryDirectory() as directory, HTTPServer(("127.0.0.1", 0), Provider) as server,
              patch.dict(os.environ, worker_env, clear=True)):
            root = Path(directory)
            source = root / "input.parquet"
            pq.write_table(pa.table({"id": [1]}), source)
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                session = ray.init(address="local", num_cpus=2, include_dashboard=False,
                                   object_store_memory=80 * 1024**2)
                for mode in ("actor", "task"):
                    with self.subTest(mode=mode):
                        result = run_stage(
                            sql='''SELECT id, llm(CAST(id AS VARCHAR), 'chat', '{"on_error":"raise","max_retries":0}') AS answer FROM t''',
                            tables={"t": source}, output_root=root / mode,
                            worker=binary, execution_mode=mode, concurrency=2, max_attempts=2,
                            ray_address=session.address_info["gcs_address"],
                            max_tpm=100, adaptive_concurrency=True,
                            secrets={
                                "DF_DIST_LLM_BACKEND": "openai", "OPENAI_API_KEY": "mock-key",
                                "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                            },
                        )
                        self.assertEqual(result.rate_limit_stats["decreases"], 1)
                        self.assertEqual(result.rate_limit_stats["min_effective_concurrency"], 1)
                        self.assertEqual((result.output_rows, result.llm_requests, result.input_tokens,
                                          result.output_tokens), (1, 1, 4, 1))
                        self.assertIn("attempt-0001", result.data_uris()[0])
                        self.assertEqual(pq.read_table(result.data_uris()[0]).to_pylist(), [{"id": 1, "answer": "ok"}])
                self.assertEqual(Provider.requests, 4)
            finally:
                ray.shutdown()
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
