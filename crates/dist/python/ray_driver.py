# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Run distributed Parquet stages with Ray workers or an injected executor."""

import argparse
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from threading import Event
import time
from urllib.parse import unquote, urlsplit

if __package__:
    from .rate_limiter import GlobalRateLimiter, _positive_int
else:
    from rate_limiter import GlobalRateLimiter, _positive_int


_AWS_ENV = {
    "AWS_ENDPOINT", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3",
    "AWS_ALLOW_HTTP", "AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "AWS_COPY_IF_NOT_EXISTS",
    "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_BUCKET",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN",
    "AWS_TOKEN",
    "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
}
_WORKER_ENV = _AWS_ENV | {
    "DF_DIST_S3_CREATE_COPY_MAX_BYTES", "DF_DIST_BUSINESS_UDF_CONFIG",
    "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_CA_CERT_FILE", "OPENAI_CA_CERT_PEM",
    "DF_DIST_LLM_PROVIDERS", "DF_DIST_LLM_PROVIDER", "DF_DIST_LLM_BACKEND",
}
_TABLE_FLAGS = ("--table", "--stage-table", "--stage-dlq-table", "--lance-table", "--paimon-table")
_INPUT_DIALECTS = ("ansi", "spark", "starrocks")
_URL_LEADING_CONTROLS = "".join(map(chr, range(33)))
_URL_EMBEDDED_CONTROLS = str.maketrans("", "", "\t\r\n")


def _input_dialect_args(input_dialect):
    if input_dialect is None:
        return ()
    if input_dialect not in _INPUT_DIALECTS:
        raise ValueError("input_dialect must be ansi, spark, or starrocks")
    return ("--input-dialect", input_dialect)


@dataclass(frozen=True)
class _Attempt:
    split_id: int
    attempt_id: int
    tries: int
    deadline: float

    @property
    def key(self):
        return self.split_id, self.attempt_id


class _AttemptError(RuntimeError):
    def __init__(self, message, *, code=None, metrics=None, dlq_by_code=None):
        super().__init__(message)
        self.code = code
        self.metrics = metrics
        self.dlq_by_code = dlq_by_code


def _attempt_error(message, details):
    if not isinstance(details, Mapping):
        return RuntimeError(message)
    return _AttemptError(message, code=details.get("code"), metrics=details.get("metrics"),
                         dlq_by_code=details.get("dlq_by_code"))


def _receipt_artifact(receipt, attempt, stage_id=None):
    if not isinstance(receipt, Mapping) or (stage_id is not None and receipt.get("stage_id") != stage_id):
        return None
    artifact = receipt.get("artifact")
    if isinstance(artifact, Mapping) and (artifact.get("split_id"), artifact.get("attempt_id")) == attempt.key:
        return artifact


def drive(worker, executor_factory, *, timeout=60.0, concurrency=4,
          max_attempts=3, clock=time.monotonic, rate_limiter=None,
          wait_for_dispatch=None, receipt_matches=None, stage_id=None):
    """Plan, execute, commit, and finalize using a worker command adapter.

    An executor provides submit(split_id, attempt_id), wait(handles, timeout),
    result(handle), and cancel(handle). Under an inflight limit, cancel must confirm
    that the attempt stopped or raise. Only the driver can publish a receipt.
    """
    _validate_dispatch(timeout, concurrency, max_attempts)
    def dispatch_key(split_id, attempt_id):
        return (split_id, attempt_id) if stage_id is None else (stage_id, split_id, attempt_id)

    observes_attempts = rate_limiter is not None and rate_limiter.observes_attempts
    if rate_limiter is not None:
        rate_limiter.set_concurrency(concurrency)

    job = worker.plan()
    pending = deque(
        (split["split_id"], split["attempt_id"], 1)
        for split in job["pending_splits"]
    )
    if len({split_id for split_id, _, _ in pending}) != len(pending):
        raise ValueError("Duplicate pending split ID in stage job")
    if not pending:
        return worker.finalize()

    executor = executor_factory()
    active = {}
    if wait_for_dispatch is None:
        wait_for_dispatch = Event().wait

    def retire(handle, receipt=None, error=None, *, success=False):
        attempt = active.pop(handle)
        if rate_limiter is not None:
            artifact = _receipt_artifact(receipt, attempt, stage_id)
            parquet = (artifact.get("parquet") or artifact) if artifact is not None else None
            rate_limiter.release(
                dispatch_key(*attempt.key),
                metrics=receipt.get("metrics") if artifact is not None else getattr(error, "metrics", None),
                dlq_by_code=parquet.get("dlq_by_code") if parquet is not None else getattr(error, "dlq_by_code", None),
                error_code=getattr(error, "code", None), success=success,
            )

    def retry(attempt, error):
        if getattr(error, "code", None) == "BUSINESS_UDF_PERMANENT":
            raise RuntimeError(f"split {attempt.split_id} rejected by the business UDF: {error}") from error
        if attempt.tries >= max_attempts or attempt.attempt_id == 0xFFFFFFFF:
            raise RuntimeError(
                f"split {attempt.split_id} exhausted attempts at {attempt.attempt_id}: {error}"
            ) from error
        pending.append((attempt.split_id, attempt.attempt_id + 1, attempt.tries + 1))

    try:
        while pending or active:
            while pending and len(active) < concurrency:
                split_id, attempt_id, tries = pending[0]
                key = dispatch_key(split_id, attempt_id)
                if rate_limiter is not None and not rate_limiter.try_acquire(key):
                    break
                pending.popleft()
                try:
                    if stage_id is None:
                        handle = executor.submit(split_id, attempt_id)
                    else:
                        handle = executor.submit(split_id, attempt_id, stage_id=stage_id)
                except BaseException:
                    if rate_limiter is not None:
                        rate_limiter.release(key)
                    raise
                active[handle] = _Attempt(split_id, attempt_id, tries, clock() + timeout)

            dispatch_delay = math.inf
            if rate_limiter is not None and pending and len(active) < concurrency:
                dispatch_delay = rate_limiter.delay()
            if not active:
                wait_for_dispatch(dispatch_delay)
                continue

            deadline = min(attempt.deadline for attempt in active.values())
            ready = executor.wait(
                tuple(active), min(dispatch_delay, max(0, deadline - clock())),
            )
            now = clock()
            for handle in ready:
                attempt = active.get(handle)
                if attempt is None:
                    continue
                expired = attempt.deadline <= now
                if expired and not observes_attempts:
                    continue
                try:
                    receipt = executor.result(handle)
                except Exception as error:
                    executor.cancel(handle)
                    retire(handle, error=error)
                    retry(attempt, error)
                    continue
                valid = bool(receipt_matches(receipt, attempt) if receipt_matches is not None
                             else _receipt_artifact(receipt, attempt, stage_id))
                if expired:
                    executor.cancel(handle)
                retire(handle, receipt, success=valid and not expired)
                if expired:
                    retry(attempt, TimeoutError(f"attempt {attempt.attempt_id} expired"))
                elif not valid:
                    retry(attempt, ValueError("receipt does not match the active attempt"))
                else:
                    worker.commit(receipt)

            for handle, attempt in tuple(active.items()):
                if attempt.deadline <= now:
                    outcome = executor.cancel(handle)
                    if observes_attempts and isinstance(outcome, Exception):
                        retire(handle, error=outcome)
                    else:
                        retire(handle, receipt=outcome if observes_attempts else None)
                    retry(attempt, TimeoutError(f"attempt {attempt.attempt_id} expired"))
    finally:
        for handle in tuple(active):
            _cancel(executor, handle)
            retire(handle)

    return worker.finalize()


def _cancel(executor, handle):
    with suppress(Exception):
        executor.cancel(handle)


def _redact(detail, payload):
    values = set()
    for secret in payload.values():
        if secret:
            values.update((secret, json.dumps(secret)[1:-1]))
            values.update(secret.splitlines())
    for value in sorted(values - {""}, key=lambda value: (-len(value), value)):
        detail = detail.replace(value, "[redacted]")
    return detail


def _redact_worker_error(detail, payload):
    return _redact(detail, {**_inherited_payload(), **payload})


def _invoke(executable, args, *, payload, receipt=None, timeout=None, report_failure=False):
    environment = {**os.environ, **payload}
    if report_failure or (
        args[0] in ("run-split", "run-dag-task")
        and "DF_DIST_BUSINESS_UDF_CONFIG" in environment
    ):
        environment["DF_DIST_REPORT_ATTEMPT_FAILURE"] = "1"
    try:
        result = subprocess.run(
            [executable, *args],
            env=environment,
            input=None if receipt is None else json.dumps(receipt),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"dist-worker {args[0]} timed out") from None
    if result.returncode:
        detail = _redact_worker_error(result.stderr, payload)
        message = f"dist-worker {args[0]} exited {result.returncode}: {detail.strip()}"
        if args[0] in ("run-split", "run-dag-task"):
            with suppress(ValueError, AttributeError):
                failure = json.loads(result.stdout).get("error")
                raise _attempt_error(message, failure)
        raise RuntimeError(message)
    try:
        return json.loads(result.stdout) if result.stdout.strip() else None
    except ValueError:
        raise RuntimeError(f"dist-worker {args[0]} returned invalid JSON") from None


def _invoke_attempt(executable, job_path, split_id, attempt_id, *, payload, timeout,
                    backfill=False, report_failure=False, stage_id=None):
    if stage_id is not None:
        command, flag = "run-dag-task", "--task-id"
    elif backfill:
        command, flag = "write-lance-backfill-unit", "--fragment-id"
    else:
        command, flag = "run-split", "--split-id"
    args = [command, "--job", str(job_path), flag, str(split_id), "--attempt-id", str(attempt_id)]
    if stage_id is not None:
        args.extend(("--stage-id", str(stage_id)))
    return _invoke(executable, args, payload=payload, timeout=timeout, report_failure=report_failure)


def _s3_worker_location(worker):
    worker = os.fspath(worker)
    if not worker.startswith("s3://"):
        return None
    uri = urlsplit(worker)
    key = unquote(uri.path[1:])
    if (not uri.netloc or not key or "@" in uri.netloc or ":" in uri.netloc
            or uri.query or uri.fragment):
        raise ValueError("--worker expects an S3 object URI (s3://bucket/key)")
    return uri.netloc, key


def _download_worker(bucket, key, path, env):
    endpoint = (env.get("AWS_ENDPOINT_URL_S3")
                or env.get("AWS_ENDPOINT_URL")
                or env.get("AWS_ENDPOINT"))
    region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION")
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        aws = shutil.which("aws")
        if aws is None:
            raise RuntimeError(
                "An S3 --worker requires boto3 or the AWS CLI on the coordinator "
                "and Ray workers"
            ) from error
        args = [aws, "s3", "cp", f"s3://{bucket}/{key}", str(path), "--only-show-errors"]
        if endpoint:
            args.extend(("--endpoint-url", endpoint))
        if region:
            args.extend(("--region", region))
        try:
            subprocess.run(args, check=True, env=env, capture_output=True)
        except subprocess.CalledProcessError:
            raise RuntimeError("AWS CLI could not download the S3 worker") from None
    else:
        virtual_host = env.get("AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "").lower()
        config = None
        if virtual_host in ("true", "false"):
            style = "virtual" if virtual_host == "true" else "path"
            config = Config(s3={"addressing_style": style})
        credentials = {
            option: env[var] for option, var in (
                ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
                ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
                ("aws_session_token", "AWS_SESSION_TOKEN"),
            ) if var in env
        }
        try:
            client = boto3.client(
                "s3", endpoint_url=endpoint, region_name=region, config=config,
                **credentials,
            )
            client.download_file(bucket, key, str(path))
        except Exception:
            raise RuntimeError("boto3 could not download the S3 worker") from None


def _worker_executable(worker, directory, payload):
    location = _s3_worker_location(worker)
    if location is None:
        return worker
    bucket, key = location
    target = Path(directory) / "dist-worker"
    _download_worker(bucket, key, target, {
        **{name: value for name, value in os.environ.items() if name not in payload},
        **{name: value for name, value in payload.items() if name in _AWS_ENV},
    })
    target.chmod(0o700)
    return str(target)


class WorkerCli:
    """Adapter for the worker's serde JSON and Parquet artifact protocol."""

    redact = staticmethod(_redact_worker_error)

    def __init__(self, executable, sql, tables, job_path, output_root, row_key=None,
                 *, local_executable=None, payload=None, stage_tables=(),
                 stage_dlq_tables=(), lance_tables=(), paimon_tables=(), prepared=False,
                 input_dialect=None):
        self.executable = executable
        self.local_executable = local_executable or executable
        self.sql = sql
        self.input_dialect = input_dialect
        self.tables = tables
        self.stage_tables = stage_tables
        self.stage_dlq_tables = stage_dlq_tables
        self.lance_tables = lance_tables
        self.paimon_tables = paimon_tables
        self.job_path = Path(job_path)
        self.output_root = output_root
        self.row_key = row_key
        self.payload = payload or {}
        self._prepared = prepared

    def _plan_args(self, command):
        args = [command, "--sql", self.sql, "--out", str(self.job_path),
                "--output-root", self.output_root]
        args.extend(_input_dialect_args(self.input_dialect))
        for flag, tables in zip(_TABLE_FLAGS, (
                self.tables, self.stage_tables, self.stage_dlq_tables, self.lance_tables,
                self.paimon_tables)):
            for table in tables:
                args.extend((flag, table))
        if self.row_key is not None:
            args.extend(("--row-key", self.row_key))
        return args

    def plan(self):
        if not self._prepared:
            _invoke(self.local_executable, self._plan_args("plan"), payload=self.payload)
        return json.loads(self.job_path.read_bytes())

    def commit(self, receipt):
        _invoke(self.local_executable, ["commit-split", "--job", str(self.job_path)],
                receipt=receipt, payload=self.payload)

    def finalize(self):
        return _invoke(self.local_executable, ["finalize-stage", "--job", str(self.job_path)],
                       payload=self.payload)


class RayExecutor:
    """Run one child process per Ray task and return its small JSON receipt."""

    def __init__(self, worker, timeout, address=None, *, confirm_stop=False, report_failure=False,
                 backfill=False, scheduling_strategy=None):
        ray = _connect_ray(address)
        ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
        self._ray = ray
        self._confirm_stop = confirm_stop
        self._payload = ray.put(_ray_worker_payload(worker))
        self._job_path = worker.job_path
        self._job = None
        self._worker = worker.executable
        self._timeout = timeout

        @ray.remote(num_cpus=1, max_retries=0, **_ray_scheduling_options(scheduling_strategy))
        def run_split(executable, job, payload_refs, split_id, attempt_id, timeout, stage_id=None):
            # Ray dereferences top-level task arguments before executing the task.
            payload = ray.get(payload_refs[0])
            with tempfile.TemporaryDirectory(prefix="dist-worker-") as directory:
                path = Path(directory) / "stage-job.json"
                path.write_bytes(job)
                return _invoke_attempt(
                    _worker_executable(executable, directory, payload),
                    path, split_id, attempt_id,
                    timeout=timeout,
                    payload=payload,
                    backfill=backfill,
                    report_failure=report_failure,
                    stage_id=stage_id,
                )

        self._run_split = run_split

    def submit(self, split_id, attempt_id, *, stage_id=None):
        if self._job is None:
            self._job = self._ray.put(self._job_path.read_bytes())
        args = (self._worker, self._job, (self._payload,), split_id, attempt_id, self._timeout)
        if stage_id is not None:
            args += (stage_id,)
        return self._run_split.remote(*args)

    def wait(self, handles, timeout):
        return _wait_ready(self._ray, handles, timeout)

    def result(self, handle):
        return self._ray.get(handle)

    def cancel(self, handle):
        if not self._confirm_stop:
            with suppress(Exception):
                self._ray.cancel(handle)
            return
        # The stateless task's subprocess timeout kills and reaps the child.
        # Wait for its completion before reissuing an inflight permit.
        try:
            return self._ray.get(handle, timeout=self._timeout)
        except self._ray.exceptions.RayTaskError as error:
            return error
        except self._ray.exceptions.RayError:
            with suppress(Exception):
                self._ray.cancel(handle)
            raise RuntimeError("Could not confirm termination of expired task") from None


def _connect_ray(address):
    import ray

    _validate_ray_address(address)
    if not ray.is_initialized():
        # Keep forwarded Ray worker logs out of the driver's JSON stdout.
        if address in (None, "auto"):
            ray.init(log_to_driver=False)
        else:
            try:
                ray.init(address=address, log_to_driver=False)
            except RuntimeError as error:
                if address.startswith("ray://") and str(error).startswith("Version mismatch:"):
                    raise ValueError(
                        f"{error}\nRay Client requires matching Ray and Python major.minor "
                        "versions. Run the driver on the head with --ray-address auto."
                    ) from None
                raise
    return ray


def _wait_ready(ray, handles, timeout):
    ready, pending = ray.wait(list(handles), timeout=timeout)
    if ready and pending:
        also_ready, _ = ray.wait(pending, num_returns=len(pending), timeout=0)
        ready.extend(also_ready)
    return ready


def _actor_job(stack, worker, args, *, observe_attempts=False, backfill=False, dag=False):
    import worker_pool

    ray = _connect_ray(args.ray_address)
    # Ship code by value so Ray nodes do not need the driver's source directory.
    ray.cloudpickle.register_pickle_by_value(worker_pool)
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])

    @ray.remote(num_cpus=1, max_concurrency=2, max_restarts=0, max_task_retries=0,
                **_ray_scheduling_options(args.scheduling_strategy))
    class WorkerActor(worker_pool.DistWorkerActor):
        def __init__(self, executable, job_id, job, payload_refs, timeout):
            super().__init__(
                executable, job_id, job, ray.get(payload_refs[0]), timeout,
                _worker_executable, _redact_worker_error, backfill=backfill, dag=dag,
            )

    executor = worker_pool.RayActorExecutor(
        ray, worker, args.timeout, WorkerActor, _wait_ready, payload=_ray_worker_payload(worker),
        observe_attempts=observe_attempts,
    )
    stack.callback(executor.close)
    coordinator = worker
    if not backfill:
        coordinator = worker_pool.ServeCoordinator(worker, executor.job_id, dag=dag)
        stack.callback(coordinator.close)
    pool_size = args.concurrency if args.pool_size is None else args.pool_size
    capacity = int(ray.cluster_resources().get("CPU", 0))
    return coordinator, executor, min(args.concurrency, pool_size, max(1, capacity))


def _validate_ray_address(address):
    if address and address.lower().startswith(("http://", "https://")):
        raise ValueError("Use a ray:// client address or submit a Ray Job to the HTTP dashboard")


def _validate_dispatch(timeout, concurrency, max_attempts):
    if type(timeout) not in (int, float) or not 0 < timeout <= sys.float_info.max:
        raise ValueError("--timeout must be positive and finite")
    _positive_int(concurrency, "--concurrency")
    _positive_int(max_attempts, "--max-attempts")


def _validate_scheduler(execution_mode, pool_size, limiter, *, allow_local=False, ray_address=None):
    if execution_mode == "local" and allow_local:
        if limiter is not None or pool_size is not None or ray_address is not None:
            raise ValueError("Ray scheduling options require actor or task execution")
        return
    if execution_mode not in ("actor", "task"):
        modes = "local, actor, or task" if allow_local else "actor or task"
        raise ValueError(f"--execution-mode must be {modes}")
    if pool_size is not None and execution_mode != "actor":
        raise ValueError("--pool-size applies only to actor mode")
    if pool_size is not None:
        _positive_int(pool_size, "--pool-size")


def _validate_scheduling_strategy(execution_mode, strategy):
    if strategy is None:
        return
    if strategy != "SPREAD":
        raise ValueError("--scheduling-strategy must be SPREAD")
    if execution_mode == "local":
        raise ValueError("--scheduling-strategy requires Ray actor or task execution")


def _ray_scheduling_options(strategy):
    return {} if strategy is None else {"scheduling_strategy": strategy}


def _rate_limiter(max_global_inflight, splits_per_minute, **options):
    limiter = GlobalRateLimiter(max_global_inflight, splits_per_minute, **options)
    if limiter.observes_attempts or max_global_inflight is not None or splits_per_minute is not None:
        return limiter


def _table_bindings(*groups, required=True):
    names = set()
    for flag, group in zip(_TABLE_FLAGS, groups):
        if group is None:
            continue
        try:
            if isinstance(group, Mapping):
                if any(not isinstance(name, str) or "=" in name for name in group):
                    raise ValueError(f"{flag} expects name=path bindings")
                group = [f"{name}={os.fspath(path)}" for name, path in group.items()]
            if isinstance(group, (str, bytes)):
                raise TypeError
            bindings = list(group)
        except TypeError:
            raise ValueError(f"{flag} expects a mapping or iterable of name=path bindings") from None
        for binding in bindings:
            if not isinstance(binding, str) or "\0" in binding:
                raise ValueError(f"{flag} expects name=path bindings")
            name, _, path = binding.partition("=")
            if not name.strip() or name != name.strip() or not path.strip():
                raise ValueError(f"{flag} expects name=path bindings")
            if flag == "--paimon-table" and _is_paimon_s3_path(path):
                try:
                    uri = urlsplit(path.lstrip(_URL_LEADING_CONTROLS))
                except ValueError:
                    raise ValueError("--paimon-table requires a credential-free S3 URI") from None
                if not uri.netloc or any(c in uri.netloc for c in "@:") or "?" in path or "#" in path:
                    raise ValueError("--paimon-table requires a credential-free S3 URI")
            if name in names:
                raise ValueError(f"Duplicate table name in {flag}")
            names.add(name)
            yield flag, binding
    if required and not names:
        raise ValueError("Supply at least one " + ", ".join(_TABLE_FLAGS[:-1])
                         + f" or {_TABLE_FLAGS[-1]}")


def _is_paimon_s3_path(path):
    # Use the same URL normalization as the Rust planner when deciding
    # whether AWS settings stay on the execution node.
    scheme, colon, _ = path.lstrip(_URL_LEADING_CONTROLS).partition(":")
    return bool(colon) and scheme.translate(_URL_EMBEDDED_CONTROLS).lower() == "s3"


def _ray_worker_payload(worker):
    if any(_is_paimon_s3_path(binding.partition("=")[2])
           for binding in getattr(worker, "paimon_tables", ())):
        # The planner may use its own AWS settings. Paimon S3 workers get AWS
        # credentials and endpoint options from their local environment.
        return {name: value for name, value in worker.payload.items() if not name.startswith("AWS_")}
    return worker.payload


def _read_payload(stream):
    try:
        payload = json.load(stream)
    except (UnicodeError, ValueError):
        raise ValueError("Expected one JSON object of environment names and string values") from None
    return _validate_payload(payload)


def _validate_payload(payload):
    if not isinstance(payload, dict) or not all(
            isinstance(name, str) and name and "=" not in name and "\0" not in name
            and isinstance(value, str) and "\0" not in value
            for name, value in payload.items()):
        raise ValueError("Expected one JSON object of environment names and string values")
    return payload


def _read_secrets_file(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as stream:
            mode = os.fstat(stream.fileno()).st_mode
            if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
                raise ValueError("--secrets-file must be a regular file with permissions 0600")
            return _read_payload(stream)
    except OSError:
        raise ValueError("Could not open or read --secrets-file") from None


def _inherited_payload():
    names = set(_WORKER_ENV)
    with suppress(ValueError, AttributeError):
        for config in json.loads(os.environ.get("DF_DIST_LLM_PROVIDERS", "{}")).values():
            for field in ("api_key_env", "ca_cert_env"):
                name = config.get(field)
                if isinstance(name, str):
                    names.add(name)
    return {name: os.environ[name] for name in names if name in os.environ}


def _replay_args(args):
    options = ["--base-output-root", args.base_output_root, "--output-root", args.output_root,
               "--sql", args.sql, "--row-key", args.row_key, "--batch-size", str(args.batch_size)]
    options.extend(_input_dialect_args(args.input_dialect))
    for flag, tables in (("--table", args.table), ("--stage-table", args.stage_table)):
        for table in tables:
            options.extend((flag, table))
    return options


def _run_stage(stack, args, payload, limiter):
    directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="dist-coordinator-"))
    job_path = args.job or str(Path(directory) / "stage-job.json")
    replay = _replay_args(args) if args.base_output_root is not None else None
    worker = WorkerCli(args.worker, args.sql, args.table, job_path, args.output_root,
                       args.row_key, payload=payload, prepared=replay is not None,
                       stage_tables=args.stage_table, stage_dlq_tables=args.stage_dlq_table,
                       lance_tables=args.lance_table, paimon_tables=args.paimon_table,
                       input_dialect=args.input_dialect)
    if replay is not None:
        worker.local_executable = _worker_executable(args.worker, directory, payload)
        if args.execution_mode == "local":
            return _invoke(worker.local_executable, ["replay-dlq", *replay,
                                                     "--timeout-secs", str(args.timeout),
                                                     "--max-attempts", str(args.max_attempts)],
                           payload=payload)
        prepared = _invoke(worker.local_executable, ["plan-replay-dlq", *replay, "--out", job_path],
                           payload=payload)
        if "result" in prepared:
            if limiter is not None:
                limiter.set_concurrency(min(args.concurrency, args.pool_size or args.concurrency))
            return prepared["result"]
        attempt_id = prepared["attempt_id"]
    if args.execution_mode == "actor":
        coordinator, executor, concurrency = _actor_job(
            stack, worker, args, observe_attempts=limiter is not None and limiter.observes_attempts,
        )
    else:
        coordinator, concurrency = worker, args.concurrency
        executor = RayExecutor(worker, args.timeout, args.ray_address,
                               confirm_stop=limiter is not None and limiter.confirm_stop,
                               report_failure=limiter is not None and limiter.observes_attempts,
                               scheduling_strategy=args.scheduling_strategy)
    if replay is None:
        worker.local_executable = _worker_executable(args.worker, directory, payload)
    manifest = drive(coordinator, lambda: executor, timeout=args.timeout, concurrency=concurrency,
                     max_attempts=args.max_attempts, rate_limiter=limiter)
    if replay is not None:
        return _invoke(worker.local_executable,
                       ["finalize-replay-dlq", *replay, "--attempt-id", str(attempt_id)],
                       payload=payload)
    return manifest


class _BackfillCli:
    """Collect successful receipts in the driver until the shared scheduler finishes."""

    def __init__(self, args, directory, payload):
        self.executable = args.worker
        self.local_executable = _worker_executable(args.worker, directory, payload)
        self.job_path = Path(directory) / "backfill-job.json"
        self.payload = payload
        self.dataset = args.backfill_dataset
        self.output_root = args.output_root
        self.receipts = []

    def plan(self):
        _invoke(self.local_executable, [
            "prepare-lance-backfill", "--dataset", self.dataset,
            "--stage-output-root", self.output_root, "--out", str(self.job_path),
        ], payload=self.payload)
        job = json.loads(self.job_path.read_bytes())
        self.plan_fingerprint = job["plan"]["plan_fingerprint"]
        self.job_fingerprint = job["job_fingerprint"]
        return {"pending_splits": [
            {"split_id": unit["fragment_id"], "attempt_id": 0} for unit in job["units"]
        ]}

    def receipt_matches(self, receipt, attempt):
        work_unit = receipt.get("work_unit") if isinstance(receipt, Mapping) else None
        if not isinstance(work_unit, Mapping) or work_unit.get("fragment_id") != attempt.split_id:
            return False
        digest = sha256(self.job_fingerprint.encode("ascii") +
                        attempt.split_id.to_bytes(4, "big") +
                        attempt.attempt_id.to_bytes(4, "big")).hexdigest()
        return (receipt.get("plan_fingerprint") == self.plan_fingerprint
                and receipt.get("attempt_id") == f"{attempt.attempt_id:08x}-{digest}")

    def commit(self, receipt):
        self.receipts.append(receipt)

    def finalize(self):
        return _invoke(self.local_executable, ["finalize-lance-backfill", "--job", str(self.job_path)],
                       receipt=self.receipts, payload=self.payload)


class _LocalExecutor:
    """Run bounded subprocesses under the same coordination and retry loop as Ray."""

    def __init__(self, worker, concurrency, timeout, *, backfill=False, report_failure=False):
        self._worker = worker
        self._pool = ThreadPoolExecutor(max_workers=concurrency)
        self._timeout = timeout
        self._backfill = backfill
        self._report_failure = report_failure

    def submit(self, split_id, attempt_id, *, stage_id=None):
        return self._pool.submit(
            _invoke_attempt, self._worker.local_executable, self._worker.job_path, split_id,
            attempt_id, payload=self._worker.payload, timeout=self._timeout, backfill=self._backfill,
            report_failure=self._report_failure, stage_id=stage_id,
        )

    def wait(self, handles, timeout):
        return wait(handles, timeout=timeout, return_when=FIRST_COMPLETED).done

    def result(self, handle):
        return handle.result()

    def cancel(self, handle):
        if not handle.cancel():
            # _invoke reaps the child before its per-attempt timeout is reported.
            try:
                return handle.result()
            except Exception as error:
                return error

    def close(self):
        self._pool.shutdown(cancel_futures=True)


def _run_backfill(stack, args, payload):
    directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="dist-backfill-"))
    worker = _BackfillCli(args, directory, payload)
    concurrency = args.concurrency
    if args.execution_mode == "actor":
        _, executor, concurrency = _actor_job(stack, worker, args, backfill=True)
    elif args.execution_mode == "task":
        executor = RayExecutor(worker, args.timeout, args.ray_address, confirm_stop=True, backfill=True,
                               scheduling_strategy=args.scheduling_strategy)
    else:
        executor = _LocalExecutor(worker, concurrency, args.timeout, backfill=True)
        stack.callback(executor.close)
    return drive(worker, lambda: executor, timeout=args.timeout, concurrency=concurrency,
                 max_attempts=args.max_attempts, receipt_matches=worker.receipt_matches)


def main(output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker", default="dist-worker", help="Local executable or s3://bucket/key",
    )
    work = parser.add_mutually_exclusive_group(required=True)
    work.add_argument("--sql")
    work.add_argument("--backfill-dataset", help="Backfill a Lance dataset from --output-root")
    parser.add_argument("--input-dialect", choices=_INPUT_DIALECTS,
                        help="Input SQL dialect (default: ansi)")
    for flag in _TABLE_FLAGS:
        parser.add_argument(flag, action="append", default=[])
    parser.add_argument("--job")
    parser.add_argument("--dag", action="store_true", help="Plan and execute the SQL as a DAG")
    parser.add_argument("--cleanup-intermediate-shuffle", action="store_true")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--base-output-root", help="Replay the failed keys from this finalized stage")
    parser.add_argument("--batch-size", type=int, default=8192, help="Maximum replay source rows per split")
    parser.add_argument("--row-key")
    parser.add_argument("--ray-address")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--secrets-stdin", action="store_true", help="Read the worker environment JSON from stdin")
    source.add_argument("--secrets-file", type=Path, help="Read the worker environment JSON from a 0600 file")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--execution-mode", choices=("local", "actor", "task"), default="actor")
    parser.add_argument("--scheduling-strategy", choices=("SPREAD",),
                        help="Prefer spreading Ray tasks and actors across nodes")
    parser.add_argument("--pool-size", type=int, help="Maximum actor count (defaults to --concurrency)")
    parser.add_argument("--max-global-inflight", type=int, help="Maximum active split attempts per job")
    parser.add_argument("--max-splits-per-minute", "--splits-per-minute", type=int,
                        help="Maximum split dispatch rate per job")
    parser.add_argument("--max-rpm", type=int, help="Soft job budget for inference requests per minute")
    parser.add_argument("--max-tpm", type=int, help="Soft job budget for inference tokens per minute")
    parser.add_argument("--adaptive-concurrency", action="store_true", help="Adjust split concurrency on retry or throttling signals")
    parser.add_argument("--adaptive-cooldown", type=float, help="Seconds between AIMD adjustments after throttling (default 30)")
    parser.add_argument("--adaptive-increase-every", type=int, help="Clean receipts per AIMD increase (default 8)")
    args = parser.parse_args()
    with ExitStack() as stack:
        payload = {}
        try:
            _validate_ray_address(args.ray_address)
            _validate_dispatch(args.timeout, args.concurrency, args.max_attempts)
            _validate_scheduling_strategy(args.execution_mode, args.scheduling_strategy)
            limiter = _rate_limiter(
                args.max_global_inflight, args.max_splits_per_minute,
                max_rpm=args.max_rpm, max_tpm=args.max_tpm,
                adaptive_concurrency=args.adaptive_concurrency,
                adaptive_cooldown=args.adaptive_cooldown,
                adaptive_increase_every=args.adaptive_increase_every,
            )
            backfill = args.backfill_dataset is not None
            if args.dag:
                if __package__:
                    from . import dag_driver
                else:
                    import dag_driver
                if backfill or args.base_output_root is not None:
                    raise ValueError("--dag applies only to SQL queries")
                dag_driver.validate_dag_dispatch(
                    args.execution_mode, args.pool_size, args.ray_address,
                    args.max_attempts, args.cleanup_intermediate_shuffle,
                )
            else:
                if args.cleanup_intermediate_shuffle:
                    raise ValueError("--cleanup-intermediate-shuffle requires --dag")
                _validate_scheduler(
                    args.execution_mode, args.pool_size, limiter,
                    allow_local=backfill or args.base_output_root is not None, ray_address=args.ray_address,
                )
            if backfill:
                if (args.job or args.row_key or args.base_output_root or limiter is not None
                        or any(getattr(args, flag[2:].replace("-", "_")) for flag in _TABLE_FLAGS)):
                    raise ValueError("--backfill-dataset uses a finalized stage and takes no stage planning options")
            elif args.base_output_root is None:
                if not args.job and not args.dag:
                    raise ValueError("--job is required when planning a stage")
                list(_table_bindings(args.table, args.stage_table, args.stage_dlq_table,
                                     args.lance_table, args.paimon_table))
            else:
                if not args.row_key or args.batch_size < 1:
                    raise ValueError("Replay requires --row-key and a positive --batch-size")
                if (args.stage_dlq_table or args.lance_table or args.paimon_table
                        or len(args.table) + len(args.stage_table) > 1):
                    raise ValueError("Replay accepts one --table or --stage-table source")
                list(_table_bindings(args.table, args.stage_table, required=False))
            if args.secrets_stdin:
                payload = _read_payload(sys.stdin)
            elif args.secrets_file:
                payload = _read_secrets_file(args.secrets_file)
            else:
                payload = _inherited_payload()
            if args.dag:
                result = dag_driver.run_dag(stack, args, payload, limiter)
                if limiter is not None and limiter.observes_attempts:
                    result["manifest"]["rate_limit_stats"] = limiter.stats
            else:
                result = (_run_backfill(stack, args, payload) if backfill
                          else _run_stage(stack, args, payload, limiter))
                if limiter is not None and limiter.observes_attempts:
                    result = {**result, "rate_limit_stats": limiter.stats}
        except ValueError as error:
            parser.error(_redact(str(error), {**_inherited_payload(), **payload}))
        except (OSError, RuntimeError, ImportError) as error:
            parser.exit(1, f"{_redact(str(error), {**_inherited_payload(), **payload})}\n")
    print(json.dumps(result), file=output)


def _cli_main():
    # Ray and native dependencies can write directly to fd 1 even with
    # log_to_driver disabled. Keep the result pipe dedicated to the protocol.
    stdout = sys.stdout.fileno()
    with os.fdopen(os.dup(stdout), "w", encoding="utf-8") as result:
        os.dup2(sys.stderr.fileno(), stdout)
        main(output=result)


if __name__ == "__main__":
    _cli_main()
