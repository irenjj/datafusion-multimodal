# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Run a distributed stage and load its winning Parquet inventory."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
import json
import logging
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
from types import MappingProxyType
from urllib.parse import quote, unquote, urlsplit

_MANIFEST = "STAGE_MANIFEST.json"
_SCHEMA = "df-stage-manifest-v1"
_FINGERPRINT = re.compile(r"[a-f0-9]{64}")
_U64_MAX = (1 << 64) - 1
_S3_GET_ATTEMPTS = 3
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class DagStageSummary:
    """Published paths for one stage of a DAG, in its output store."""

    stage_id: int
    task_count: int
    retryable: bool
    plan_fingerprint: str
    output_root: str
    shuffle_manifest_uri: str | None
    parquet_manifest_uri: str | None
    output_rows: int | None
    dlq_rows: int | None
    llm_requests: int | None


@dataclass(frozen=True)
class StageResult:
    """Immutable metrics and winning paths for a finalized stage."""

    plan_fingerprint: str
    output_rows: int
    dlq_rows: int
    dlq_by_code: Mapping[str, int]
    input_tokens: int
    output_tokens: int
    llm_requests: int
    llm_retries: int
    llm_usage_by_provider: Mapping[str, Mapping[str, int]]
    _data: tuple[str, ...] = field(repr=False)
    _dlq: tuple[str, ...] = field(repr=False)
    rate_limit_stats: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({}), compare=False,
    )

    stages: tuple[DagStageSummary, ...] = field(default=(), compare=False)

    @classmethod
    def from_manifest(cls, path_or_uri):
        """Load a local manifest file or S3 object, using its directory for paths."""
        location = _location(path_or_uri)
        if isinstance(location, _S3Path):
            content = _read_s3(_s3_client(), location)
        else:
            location = location.parent.resolve() / location.name
            content = _read_local(location)
        return cls._from_content(content, location)

    @classmethod
    def load(cls, output_root):
        """Load a stage directory or a job root with exactly one finalized stage."""
        root = _location(output_root)
        if isinstance(root, _S3Path):
            client = _s3_client()
            path = root.joinpath(_MANIFEST)
            content = _read_s3(client, path, missing_ok=True)
            if content is None:
                path = _one_manifest(_s3_manifests(client, root), root.uri())
                content = _read_s3(client, path)
        else:
            root = root.resolve()
            path = root / _MANIFEST
            if not _exists(path):
                path = _one_manifest(_local_manifests(root), str(root))
            content = _read_local(path)
        return cls._from_content(content, path)

    @classmethod
    def _from_content(cls, content, location):
        source = "s3_manifest" if isinstance(location, _S3Path) else "local_manifest"
        document = _decode_manifest(content, source=source, location=_uri(location))
        return cls._from_document(document, location.parent)

    def data_uris(self) -> list[str]:
        """Return winning data paths in split ID order."""
        return list(self._data)

    def dlq_uris(self) -> list[str]:
        """Return winning DLQ paths in split ID order, or an empty list."""
        return list(self._dlq)

    @classmethod
    def _from_document(cls, manifest, stage_root):
        fingerprint = _plan_fingerprint(manifest)
        if stage_root.parent.name == "stages" and stage_root.name != fingerprint:
            raise ValueError("Stage directory does not match the manifest plan fingerprint")
        splits = manifest.get("splits")
        if not isinstance(splits, list):
            raise ValueError("Stage manifest must contain a list of winning splits")

        data, dlq = [], []
        previous_id = -1
        fingerprints = set()
        data_rows = dlq_rows = 0
        for split in splits:
            if not isinstance(split, dict) or split.get("schema") != "df-checkpoint-v1":
                raise ValueError("Invalid checkpoint schema in stage manifest")
            split_id = _count(split, "split_id")
            if split_id <= previous_id:
                raise ValueError("Manifest split IDs must be strictly increasing")
            previous_id = split_id
            split_fingerprint = split.get("split_fingerprint")
            if (split.get("plan_fingerprint") != fingerprint
                    or not _is_fingerprint(split_fingerprint)
                    or split_fingerprint in fingerprints):
                raise ValueError(f"Invalid manifest checkpoint fingerprint for split {split_id}")
            fingerprints.add(split_fingerprint)

            attempt_id = _count(split, "winning_attempt_id", maximum=(1 << 32) - 1)
            attempt = f"split-{split_id:016x}-attempt-{attempt_id:04x}"
            data.append(_winner_uri(stage_root, attempt, "data.parquet", split.get("data_rel_path")))
            data_rows += _count(split, "output_rows")
            failed_rows = _count(split, "dlq_rows")
            dlq_path = split.get("dlq_rel_path")
            if (dlq_path is not None) != (failed_rows > 0):
                raise ValueError(f"Invalid manifest DLQ path or row count for split {split_id}")
            if dlq_path is not None:
                dlq.append(_winner_uri(stage_root, attempt, "dlq.parquet", dlq_path))
            dlq_rows += failed_rows

        if (data_rows, dlq_rows) != (_count(manifest, "output_rows"), _count(manifest, "dlq_rows")):
            raise ValueError("Manifest row totals do not match the winning splits")
        by_code = _object(manifest, "dlq_by_code")
        usage = _object(manifest, "llm_usage_by_provider", default={})
        rate_limit_stats = _object(manifest, "rate_limit_stats", default={})
        return cls(
            plan_fingerprint=fingerprint,
            output_rows=data_rows,
            dlq_rows=dlq_rows,
            dlq_by_code=MappingProxyType({
                code: _count(by_code, code, label="dlq_by_code") for code in by_code
            }),
            input_tokens=_count(manifest, "input_tokens", default=0),
            output_tokens=_count(manifest, "output_tokens", default=0),
            llm_requests=_count(manifest, "llm_requests", default=0),
            llm_retries=_count(manifest, "llm_retries", default=0),
            llm_usage_by_provider=MappingProxyType({
                provider: MappingProxyType({
                    name: _count(_object(usage, provider, label="llm_usage_by_provider"), name)
                    for name in ("input_tokens", "output_tokens", "requests")
                }) for provider in usage
            }),
            _data=tuple(data),
            _dlq=tuple(dlq),
            rate_limit_stats=MappingProxyType({
                name: _count(rate_limit_stats, name, label="rate_limit_stats")
                for name in rate_limit_stats
            }),
        )


def run_stage(*, sql, output_root, tables=None, row_key=None, worker="dist-worker",
              ray_address=None, concurrency=4, timeout=60.0, max_attempts=3,
              execution_mode=None, pool_size=None, max_global_inflight=None,
              splits_per_minute=None, secrets=None, secrets_file=None,
              stage_tables=None, stage_dlq_tables=None, lance_tables=None, paimon_tables=None,
              max_rpm=None, max_tpm=None, adaptive_concurrency=False,
              adaptive_cooldown=None, adaptive_increase_every=None,
              input_dialect=None, scheduling_strategy=None) -> StageResult:
    """Plan, run and finalize a stage through the Ray driver CLI.

    Table bindings are mappings of names to locations or iterables of
    ``name=path`` strings. Supply at least one binding. For Paimon S3 tables,
    each worker uses its own AWS environment, including credentials.
    The default execution mode is actor. ``pool_size`` applies only to actors.
    Set ``scheduling_strategy="SPREAD"`` to prefer placing Ray actors or tasks
    on different nodes.
    ``max_rpm`` and ``max_tpm`` are soft budgets for the coordinator. Enable
    ``adaptive_concurrency`` to tune dispatch on worker feedback. The returned
    result includes this driver's ``rate_limit_stats`` when these features run.
    ``timeout`` is the per-attempt timeout in seconds. Supply worker environment
    variables through ``secrets`` (JSON sent on stdin) or a regular
    ``secrets_file`` with mode 0600.
    ``input_dialect`` accepts ``ansi`` (default), ``spark`` or ``starrocks``.
    """
    if __package__:
        from . import ray_driver
    else:
        import ray_driver

    dialect_args = ray_driver._input_dialect_args(input_dialect)
    ray_driver._validate_ray_address(ray_address)
    ray_driver._validate_dispatch(timeout, concurrency, max_attempts)
    limiter, rate_flags = _rate_limit_args(
        ray_driver, max_global_inflight, splits_per_minute, max_rpm, max_tpm,
        adaptive_concurrency, adaptive_cooldown, adaptive_increase_every,
    )
    mode = "actor" if execution_mode is None else execution_mode
    ray_driver._validate_scheduler(mode, pool_size, limiter)
    ray_driver._validate_scheduling_strategy(mode, scheduling_strategy)
    bindings = list(ray_driver._table_bindings(
        tables, stage_tables, stage_dlq_tables, lance_tables, paimon_tables,
    ))
    if secrets is not None and secrets_file is not None:
        raise ValueError("secrets and secrets_file are mutually exclusive")
    secret_flags = []
    secret_input = None
    redactions = ray_driver._inherited_payload()
    if secrets is not None:
        payload = ray_driver._validate_payload(secrets)
        redactions.update(payload)
        secret_flags.append("--secrets-stdin")
        secret_input = json.dumps(payload)
    elif secrets_file is not None:
        redactions.update(ray_driver._read_secrets_file(secrets_file))
        secret_flags.append(f"--secrets-file={os.fspath(secrets_file)}")

    root = _location(output_root)
    if isinstance(root, Path):
        root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="dist-coordinator-") as directory:
        # Running the driver as __main__ lets Ray ship its task helpers to workers.
        command = [
            sys.executable, "-B", str(Path(ray_driver.__file__).resolve()),
            f"--worker={os.fspath(worker)}", f"--sql={sql}", f"--output-root={_uri(root)}",
            "--job", str(Path(directory) / "stage-job.json"),
            f"--concurrency={concurrency}", f"--timeout={timeout}", f"--max-attempts={max_attempts}",
            *dialect_args,
        ]
        command.extend(f"{flag}={binding}" for flag, binding in bindings)
        command.extend(f"{flag}={value}" for flag, value in (
            ("--row-key", row_key), ("--ray-address", ray_address),
            ("--execution-mode", execution_mode), ("--pool-size", pool_size),
            ("--scheduling-strategy", scheduling_strategy),
        ) if value is not None)
        command.extend(rate_flags)
        command.extend(secret_flags)
        manifest = _driver_result(
            ray_driver, command, secret_input, name="Ray stage driver", redactions=redactions,
        )
    stage_root = root.joinpath("stages", _plan_fingerprint(manifest))
    return StageResult._from_document(manifest, stage_root)


def run_dag(*, sql, output_root, tables=None, stage_tables=None, paimon_tables=None,
            lance_tables=None, stage_dlq_tables=None, row_key=None, execution_mode="actor",
            pool_size=None, concurrency=4, max_global_inflight=None, max_rpm=None, max_tpm=None,
            adaptive_concurrency=False, adaptive_cooldown=None, adaptive_increase_every=None,
            splits_per_minute=None, timeout=60.0, max_attempts=3, worker_pool=None,
            cleanup_intermediate_shuffle=False, secrets=None, secrets_file=None,
            worker="dist-worker", ray_address=None, input_dialect=None, scheduling_strategy=None) -> StageResult:
    """Execute a physical DAG and return its final Parquet result and stage publications.

    Use a fresh output root. Local mode runs independent child processes. Actor
    mode reuses a single Ray worker pool and task mode uses one Ray task per
    attempt. Actor capacity can be set with either pool_size or worker_pool.
    Set ``scheduling_strategy="SPREAD"`` to spread Ray placements.
    Inputs and output must be reachable by every worker. For AI error envelopes,
    row_key identifies a non-null field present at the inference boundary.
    ``input_dialect`` accepts ``ansi`` (default), ``spark`` or ``starrocks``.
    """
    if __package__:
        from . import dag_driver, ray_driver
    else:
        import dag_driver
        import ray_driver

    dialect_args = ray_driver._input_dialect_args(input_dialect)
    if worker_pool is not None:
        if pool_size is not None:
            raise ValueError("pool_size and worker_pool are mutually exclusive")
        pool_size = worker_pool
    ray_driver._validate_ray_address(ray_address)
    ray_driver._validate_dispatch(timeout, concurrency, max_attempts)
    dag_driver.validate_dag_dispatch(
        execution_mode, pool_size, ray_address, max_attempts, cleanup_intermediate_shuffle,
    )
    ray_driver._validate_scheduling_strategy(execution_mode, scheduling_strategy)
    _, rate_flags = _rate_limit_args(
        ray_driver, max_global_inflight, splits_per_minute, max_rpm, max_tpm,
        adaptive_concurrency, adaptive_cooldown, adaptive_increase_every,
    )
    bindings = list(ray_driver._table_bindings(
        tables, stage_tables, stage_dlq_tables, lance_tables, paimon_tables,
    ))
    payload = (None if secrets is None and secrets_file is None
               else _worker_payload(ray_driver, secrets, secrets_file))
    root = _location(output_root)
    if isinstance(root, Path):
        root = root.resolve()
    command = [
        sys.executable, "-B", str(Path(ray_driver.__file__).resolve()), "--dag",
        f"--worker={os.fspath(worker)}", f"--sql={sql}", f"--output-root={_uri(root)}",
        f"--execution-mode={execution_mode}", f"--concurrency={concurrency}",
        f"--timeout={timeout}", f"--max-attempts={max_attempts}",
        *dialect_args,
    ]
    command.extend(f"{flag}={binding}" for flag, binding in bindings)
    command.extend(f"{flag}={value}" for flag, value in (
        ("--ray-address", ray_address), ("--pool-size", pool_size), ("--row-key", row_key),
        ("--scheduling-strategy", scheduling_strategy),
    ) if value is not None)
    command.extend(rate_flags)
    if cleanup_intermediate_shuffle:
        command.append("--cleanup-intermediate-shuffle")
    if payload is not None:
        command.append("--secrets-stdin")
    document = _driver_result(
        ray_driver, command, None if payload is None else json.dumps(payload),
        name="DAG driver", redactions={**ray_driver._inherited_payload(), **(payload or {})},
    )
    try:
        stages = tuple(DagStageSummary(**stage) for stage in document["stages"])
        final_manifest = document["manifest"]
        final_root = _location(stages[-1].output_root)
    except (TypeError, KeyError, IndexError, ValueError):
        raise ValueError("Invalid DAG driver response envelope") from None
    final = StageResult._from_document(final_manifest, final_root)
    return replace(final, stages=stages)


def replay_dlq(*, base_output_root, output_root, sql, row_key, tables=(), stage_table=None,
               worker="dist-worker", execution_mode=None, ray_address=None,
               concurrency=4, pool_size=None, batch_size=8192, timeout=60.0,
               max_attempts=3, secrets=None, max_global_inflight=None,
               splits_per_minute=None, max_rpm=None, max_tpm=None,
               adaptive_concurrency=False, adaptive_cooldown=None,
               adaptive_increase_every=None, input_dialect=None, scheduling_strategy=None) -> StageResult:
    """Replay failed keys and load the merged stage using the regular manifest layout.

    Bind the replay SQL's source to one Parquet location in ``tables``, or pass a
    ``name=path`` string in ``stage_table``. Secrets are sent as worker environment
    settings over stdin. A Ray address, pool size, scheduling strategy or
    coordinator limits select actor mode by default. With none of these
    options, replay runs locally.
    ``input_dialect`` selects the replay SQL syntax as in ``run_stage``.
    """
    if __package__:
        from . import ray_driver
    else:
        import ray_driver

    dialect_args = ray_driver._input_dialect_args(input_dialect)
    ray_driver._validate_ray_address(ray_address)
    ray_driver._validate_dispatch(timeout, concurrency, max_attempts)
    limiter, rate_flags = _rate_limit_args(
        ray_driver, max_global_inflight, splits_per_minute, max_rpm, max_tpm,
        adaptive_concurrency, adaptive_cooldown, adaptive_increase_every,
    )
    bindings = list(ray_driver._table_bindings(
        tables, [stage_table] if stage_table is not None else None, required=False,
    ))
    if execution_mode is None:
        execution_mode = "actor" if any(value is not None for value in (
            ray_address, pool_size, limiter, scheduling_strategy,
        )) else "local"
    ray_driver._validate_scheduler(execution_mode, pool_size, limiter,
                                   allow_local=True, ray_address=ray_address)
    ray_driver._validate_scheduling_strategy(execution_mode, scheduling_strategy)
    base = _location(base_output_root)
    root = _location(output_root)
    if isinstance(base, Path):
        base = base.resolve()
    if isinstance(root, Path):
        root = root.resolve()
    command = [
        sys.executable, "-B", str(Path(ray_driver.__file__).resolve()),
        f"--worker={os.fspath(worker)}", f"--sql={sql}", f"--row-key={row_key}",
        f"--base-output-root={_uri(base)}", f"--output-root={_uri(root)}",
        f"--execution-mode={execution_mode}", f"--batch-size={batch_size}",
        f"--concurrency={concurrency}", f"--timeout={timeout}", f"--max-attempts={max_attempts}",
        *dialect_args,
    ]
    command.extend(f"{flag}={binding}" for flag, binding in bindings)
    for flag, value in (("ray-address", ray_address), ("pool-size", pool_size),
                        ("scheduling-strategy", scheduling_strategy)):
        if value is not None:
            command.append(f"--{flag}={value}")
    command.extend(rate_flags)
    payload = {}
    if secrets is not None:
        payload = ray_driver._validate_payload(dict(secrets))
        command.append("--secrets-stdin")
    document = _driver_result(
        ray_driver, command, None if secrets is None else json.dumps(payload),
        name="Replay driver", redactions={**ray_driver._inherited_payload(), **payload},
    )
    return StageResult._from_document(document, root)


def _driver_result(ray_driver, command, secret_input, *, name, redactions):
    result = subprocess.run(
        command, input=None if secret_input is None else secret_input.encode("utf-8"),
        capture_output=True, check=False,
    )
    if result.returncode:
        detail = result.stderr
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        detail = ray_driver._redact(detail, redactions)
        raise RuntimeError(f"{name} exited {result.returncode}: {detail.strip()}")
    return _decode_manifest(result.stdout, source="driver_stdout", location=name)


def _rate_limit_args(ray_driver, max_global_inflight, splits_per_minute, max_rpm, max_tpm,
                     adaptive_concurrency, adaptive_cooldown, adaptive_increase_every):
    limiter = ray_driver._rate_limiter(
        max_global_inflight, splits_per_minute, max_rpm=max_rpm, max_tpm=max_tpm,
        adaptive_concurrency=adaptive_concurrency, adaptive_cooldown=adaptive_cooldown,
        adaptive_increase_every=adaptive_increase_every,
    )
    flags = [f"--{name}={value}" for name, value in (
        ("max-global-inflight", max_global_inflight), ("max-splits-per-minute", splits_per_minute),
        ("max-rpm", max_rpm), ("max-tpm", max_tpm), ("adaptive-cooldown", adaptive_cooldown),
        ("adaptive-increase-every", adaptive_increase_every),
    ) if value is not None]
    if adaptive_concurrency:
        flags.append("--adaptive-concurrency")
    return limiter, flags


def gc_stage(output_root, dry_run=False, worker="dist-worker"):
    """Validate a published stage and report or remove its orphan attempt files."""
    if __package__:
        from . import ray_driver
    else:
        import ray_driver

    if type(dry_run) is not bool:
        raise ValueError("dry_run must be a boolean")
    args = ["gc-stage", "--output-root", _uri(_location(output_root))]
    if dry_run:
        args.append("--dry-run")
    payload = ray_driver._inherited_payload()
    with tempfile.TemporaryDirectory(prefix="dist-gc-") as directory:
        executable = ray_driver._worker_executable(worker, directory, payload)
        return ray_driver._invoke(executable, args, payload=payload)


def backfill_lance(dataset, stage_output_root, *, worker="dist-worker",
                   execution_mode="local", concurrency=4, pool_size=None, ray_address=None,
                   timeout=60.0, max_attempts=3, secrets=None, secrets_file=None,
                   scheduling_strategy=None) -> int:
    """Publish a Lance backfill from a complete stage and return the new version.

    Use local subprocesses, Ray actors, or Ray tasks. Timeout and retries apply
    to each fragment attempt. All workers need access to both locations.
    """
    if __package__:
        from . import ray_driver
    else:
        import ray_driver

    ray_driver._validate_ray_address(ray_address)
    ray_driver._validate_dispatch(timeout, concurrency, max_attempts)
    ray_driver._validate_scheduler(execution_mode, pool_size, None, allow_local=True,
                                   ray_address=ray_address)
    ray_driver._validate_scheduling_strategy(execution_mode, scheduling_strategy)
    payload = _worker_payload(ray_driver, secrets, secrets_file)
    command = [
        sys.executable, "-B", str(Path(ray_driver.__file__).resolve()),
        f"--worker={os.fspath(worker)}", f"--backfill-dataset={_uri(_location(dataset))}",
        f"--output-root={_uri(_location(stage_output_root))}",
        f"--execution-mode={execution_mode}", f"--concurrency={concurrency}",
        f"--timeout={timeout}", f"--max-attempts={max_attempts}", "--secrets-stdin",
    ]
    command.extend(f"{flag}={value}" for flag, value in (
        ("--ray-address", ray_address), ("--pool-size", pool_size),
        ("--scheduling-strategy", scheduling_strategy),
    ) if value is not None)
    document = _driver_result(
        ray_driver, command, json.dumps(payload), name="Lance backfill driver",
        redactions={**ray_driver._inherited_payload(), **payload},
    )
    return _count(document, "dataset_version")


def build_lance_index(dataset, column, *, kind, num_partitions=None, metric=None, name=None,
                      worker="dist-worker", secrets=None, secrets_file=None) -> dict:
    """Create an IVF-Flat vector or BM25 full-text index on a Lance column."""
    if __package__:
        from . import ray_driver
    else:
        import ray_driver

    if not isinstance(column, str) or not column.strip():
        raise ValueError("column must be nonempty")
    if kind not in ("vector", "fts"):
        raise ValueError("kind must be vector or fts")
    if kind == "fts" and (metric is not None or num_partitions is not None):
        raise ValueError("metric and num_partitions apply only to vector indexes")
    if metric is not None and metric not in ("l2", "cosine", "dot"):
        raise ValueError("metric must be l2, cosine, or dot")
    if num_partitions is not None and (type(num_partitions) is not int or not 0 < num_partitions <= 0xFFFFFFFF):
        raise ValueError("num_partitions must be a positive u32")
    if name is not None and (not isinstance(name, str) or not name.strip() or name.startswith("__lance_")):
        raise ValueError("Invalid Lance index name")
    payload = _worker_payload(ray_driver, secrets, secrets_file)
    args = ["build-lance-index", "--dataset", _uri(_location(dataset)),
            "--column", column, "--kind", kind]
    for flag, value in (("--num-partitions", num_partitions), ("--metric", metric), ("--name", name)):
        if value is not None:
            args.extend((flag, str(value)))
    with tempfile.TemporaryDirectory(prefix="dist-index-") as directory:
        payload = {**ray_driver._inherited_payload(), **payload}
        executable = ray_driver._worker_executable(worker, directory, payload)
        return ray_driver._invoke(executable, args, payload=payload)


def _worker_payload(ray_driver, secrets, secrets_file):
    if secrets is not None and secrets_file is not None:
        raise ValueError("secrets and secrets_file are mutually exclusive")
    if secrets is not None:
        return ray_driver._validate_payload(secrets)
    if secrets_file is not None:
        return ray_driver._read_secrets_file(secrets_file)
    return ray_driver._inherited_payload()


@dataclass(frozen=True)
class _S3Path:
    bucket: str
    key: str

    @property
    def name(self):
        return self.key.rpartition("/")[2]

    @property
    def parent(self):
        return _S3Path(self.bucket, self.key.rpartition("/")[0])

    def joinpath(self, *parts):
        return _S3Path(self.bucket, "/".join(filter(None, (self.key, *parts))))

    def uri(self):
        return f"s3://{self.bucket}/{quote(self.key)}"


def _location(value):
    value = os.fspath(value)
    if not value:
        raise ValueError("A stage location cannot be empty")
    if "://" not in value:
        return Path(value)
    try:
        uri = urlsplit(value)
    except ValueError:
        raise ValueError("Invalid stage URI") from None
    if "?" in value or "#" in value:
        raise ValueError("Stage URIs cannot contain queries or fragments")
    path = unquote(uri.path, errors="strict")
    if uri.scheme == "file" and uri.netloc in ("", "localhost") and path.startswith("/"):
        return Path(path)
    if uri.scheme != "s3" or not re.fullmatch(r"[a-zA-Z0-9._-]+", uri.netloc):
        raise ValueError("Expected a local path or an S3 URI without embedded credentials")
    key = path.strip("/")
    if key and any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError("Invalid S3 stage key")
    return _S3Path(uri.netloc, key)


def _uri(path):
    return path.uri() if isinstance(path, _S3Path) else str(path)


def _is_fingerprint(value):
    return isinstance(value, str) and bool(_FINGERPRINT.fullmatch(value))


def _plan_fingerprint(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != _SCHEMA:
        raise ValueError("Unsupported stage manifest schema")
    fingerprint = manifest.get("plan_fingerprint")
    if not _is_fingerprint(fingerprint):
        raise ValueError("Invalid stage manifest plan fingerprint")
    return fingerprint


def _count(mapping, name, *, default=None, maximum=_U64_MAX, label=None):
    value = mapping.get(name, default)
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"Invalid integer for manifest field {label or name}")
    return value


def _object(mapping, name, *, default=None, label=None):
    value = mapping.get(name, default)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid object for manifest field {label or name}")
    return value


def _winner_uri(root, attempt, filename, relative):
    if relative != f"attempts/{attempt}/{filename}":
        raise ValueError(f"Invalid manifest {filename} path for {attempt}")
    path = root.joinpath("attempts", attempt, filename)
    if isinstance(path, Path):
        _check_local_path(path)
    return _uri(path)


def _check_local_path(path):
    if path.resolve() != path:
        raise ValueError(f"Stage file must stay under its output root without symlinks: {path}")


def _read_local(path):
    _check_local_path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise OSError(f"Expected a regular stage manifest file at {path}")
    return path.read_bytes()


def _exists(path):
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _local_manifests(root):
    stages = root / "stages"
    if not _exists(stages):
        return
    _check_local_path(stages)
    for entry in stages.iterdir():
        if _is_fingerprint(entry.name) and entry.is_dir() and _exists(entry / _MANIFEST):
            yield entry / _MANIFEST


def _one_manifest(paths, root):
    paths = iter(paths)
    path = next(paths, None)
    if path is None:
        raise FileNotFoundError(f"No {_MANIFEST} under {root}")
    if next(paths, None) is not None:
        raise ValueError(f"Multiple finalized stages under {root}; use a stage directory")
    return path


def _decode_manifest(content, *, source, location):
    try:
        return json.loads(content)
    except json.JSONDecodeError as error:
        position = f"line={error.lineno} column={error.colno} char_offset={error.pos}"
    except UnicodeDecodeError as error:
        position = f"byte_offset={error.start}"
    except (ValueError, RecursionError):
        position = "offset=unknown"
    length = len(content.encode("utf-8", errors="surrogatepass") if isinstance(content, str) else content)
    raise ValueError(
        f"Invalid stage manifest JSON (source={source} location={location!r} bytes={length} {position})"
    ) from None


def _s3_client():
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise RuntimeError("Loading an S3 stage manifest requires boto3") from None
    endpoint = (os.getenv("AWS_ENDPOINT_URL_S3") or os.getenv("AWS_ENDPOINT_URL")
                or os.getenv("AWS_ENDPOINT"))
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    virtual = os.getenv("AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "").lower()
    style = {"true": "virtual", "false": "path"}.get(virtual)
    # Retries are decided by the read operation using typed transport failures.
    config = Config(
        retries={"total_max_attempts": 1},
        s3={"addressing_style": style} if style else None,
    )
    try:
        return boto3.client("s3", endpoint_url=endpoint, region_name=region, config=config)
    except Exception:
        raise RuntimeError("Could not configure boto3 for the S3 stage manifest") from None


def _s3_missing(error):
    return _s3_error_code(error) in ("NoSuchKey", "404", "NotFound")


def _s3_error_code(error):
    response = getattr(error, "response", None) or {}
    return (response.get("Error") or {}).get("Code")


def _s3_read_failure(error):
    # Use only modeled S3 error codes, HTTP status, and typed I/O failures.
    # Exception strings can contain the response body and signed request URLs.
    code = _s3_error_code(error)
    if code in ("AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken"):
        return "authorization", False, None
    try:
        from botocore import exceptions
    except ImportError:
        return "request_failed", False, None
    if isinstance(error, exceptions.ClientError):
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in ("SlowDown", "Throttling", "RequestTimeout", "ServiceUnavailable", "InternalError"):
            return "temporary_service_error", True, None
        if status in (429, 500, 502, 503, 504):
            return f"http_{status}", True, None
    if isinstance(error, exceptions.IncompleteReadError):
        return "incomplete_body", True, _byte_count(error.kwargs.get("actual_bytes"))
    if isinstance(error, (exceptions.ConnectTimeoutError, exceptions.ReadTimeoutError,
                          exceptions.ConnectionClosedError, exceptions.ResponseStreamingError)):
        return "interrupted_transport", True, None
    return "request_failed", False, None


def _byte_count(value):
    return value if type(value) is int and value >= 0 else None


def _read_s3(client, location, *, missing_ok=False):
    request = {"Bucket": location.bucket, "Key": location.key}
    for attempt in range(1, _S3_GET_ATTEMPTS + 1):
        obj = None
        expected = None
        try:
            obj = client.get_object(**request)
            expected = _byte_count(obj.get("ContentLength"))
            if isinstance(obj.get("ETag"), str):
                request.setdefault("IfMatch", obj["ETag"])
            with closing(obj["Body"]) as body:
                content = body.read()
            length = len(content)
            if expected is None or length == expected:
                return content
            reason, retry = "length_mismatch", length < expected
        except Exception as error:
            if obj is None and _s3_missing(error):
                if missing_ok:
                    return None
                raise FileNotFoundError(
                    f"No stage manifest (source=s3_manifest location={location.uri()!r} bytes=unknown)"
                ) from None
            reason, retry, length = _s3_read_failure(error)
        detail = (
            f"source=s3_manifest location={location.uri()!r} bytes={length if length is not None else 'unknown'} "
            f"expected_bytes={expected if expected is not None else 'unknown'} "
            f"reason={reason} attempt={attempt}"
        )
        if not retry or attempt == _S3_GET_ATTEMPTS:
            raise OSError(
                f"Could not read S3 stage manifest ({detail}); check AWS settings and permissions"
            ) from None
        _LOG.debug("Retrying stage manifest GET (%s)", detail)
        time.sleep(0.1 * (2 ** (attempt - 1)))


def _s3_manifests(client, root):
    prefix = root.joinpath("stages").key + "/"
    try:
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=root.bucket, Prefix=prefix, Delimiter="/",
        )
        for page in pages:
            for entry in page.get("CommonPrefixes", ()):
                stage = entry["Prefix"].removeprefix(prefix).rstrip("/")
                if _is_fingerprint(stage):
                    manifest = root.joinpath("stages", stage, _MANIFEST)
                    try:
                        client.head_object(Bucket=manifest.bucket, Key=manifest.key)
                    except Exception as error:
                        if _s3_missing(error):
                            continue
                        raise
                    yield manifest
    except Exception:
        raise OSError(
            f"Could not discover finalized stages (source=s3_manifest location={root.uri()!r} "
            "bytes=unknown); check AWS settings and permissions"
        ) from None
