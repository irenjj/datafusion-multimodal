# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Publish DAG stages in order while sharing the attempt executor and quota state."""

import json
from pathlib import Path
import tempfile
import time

if __package__:
    from .ray_driver import (RayExecutor, WorkerCli, _LocalExecutor, _actor_job, _invoke,
                             _validate_scheduler, _worker_executable, drive)
else:
    from ray_driver import (RayExecutor, WorkerCli, _LocalExecutor, _actor_job, _invoke,
                            _validate_scheduler, _worker_executable, drive)


class DagCli(WorkerCli):
    def plan_dag(self, workers, max_attempts):
        _invoke(self.local_executable, [
            *self._plan_args("plan-dag"), "--workers", str(workers),
            "--max-attempts", str(max_attempts),
        ], payload=self.payload)
        return json.loads(self.job_path.read_bytes())

    def start_dag(self, _job):
        _invoke(self.local_executable, ["start-dag", "--job", str(self.job_path)],
                payload=self.payload)

    def commit(self, receipt):
        _invoke(self.local_executable, ["commit-dag-task", "--job", str(self.job_path)],
                receipt=receipt, payload=self.payload)

    def finalize_dag(self, stage_id):
        return _invoke(self.local_executable, [
            "finalize-dag", "--job", str(self.job_path), "--stage-id", str(stage_id),
        ], payload=self.payload)

    def cleanup_dag(self):
        _invoke(self.local_executable, ["cleanup-dag", "--job", str(self.job_path)],
                payload=self.payload)


class _Stage:
    def __init__(self, coordinator, stage_id, task_count):
        self.coordinator = coordinator
        self.stage_id = stage_id
        self.task_count = task_count

    def plan(self):
        return {"pending_splits": [
            {"split_id": task_id, "attempt_id": 0} for task_id in range(self.task_count)
        ]}

    def commit(self, receipt):
        self.coordinator.commit(receipt)

    def finalize(self):
        return self.coordinator.finalize_dag(self.stage_id)


def drive_dag(coordinator, executor, job, *, timeout, concurrency, max_attempts,
              rate_limiter=None, cleanup=False, clock=time.monotonic, wait_for_dispatch=None):
    """Run the validated Rust inventory to completion with stage-scoped leases."""
    plan = job["dag"]
    coordinator.start_dag(job)
    summaries = []
    manifest = None
    for stage in plan["stages"]:
        stage_id = stage["stage_id"]
        adapter = _Stage(coordinator, stage_id, stage["task_count"])
        try:
            outcome = drive(
                adapter, lambda: executor, stage_id=stage_id, timeout=timeout,
                concurrency=concurrency, max_attempts=max_attempts if stage["retryable"] else 1,
                rate_limiter=rate_limiter, clock=clock, wait_for_dispatch=wait_for_dispatch,
            )
        except RuntimeError as error:
            raise RuntimeError(f"DAG stage {stage_id}: {error}") from error
        if outcome["stage_id"] != stage_id:
            raise RuntimeError(f"Publication does not match DAG stage {stage_id}")
        published = outcome.pop("manifest")
        summaries.append({
            **outcome, "retryable": stage["retryable"], "task_count": stage["task_count"],
            "output_rows": published["output_rows"] if published is not None else None,
            "dlq_rows": published["dlq_rows"] if published is not None else None,
            "llm_requests": published["llm_requests"] if published is not None else None,
        })
        if stage_id == plan["root_stage"]:
            manifest = published
    if manifest is None:
        raise RuntimeError("The DAG completed without a final Parquet manifest")
    if cleanup:
        coordinator.cleanup_dag()
    return {"manifest": manifest, "stages": summaries}


def validate_dag_dispatch(execution_mode, pool_size, ray_address, max_attempts, cleanup):
    if max_attempts > 65536:
        raise ValueError("DAG max_attempts must be at most 65536")
    if type(cleanup) is not bool:
        raise ValueError("cleanup_intermediate_shuffle must be a boolean")
    if execution_mode == "local" and ray_address is not None:
        raise ValueError("A Ray address requires Ray actor or task execution")
    # Local DAG execution supports the same admission control without importing Ray.
    _validate_scheduler(execution_mode, pool_size, None, allow_local=True, ray_address=ray_address)


def run_dag(stack, args, payload, limiter):
    directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="dist-dag-"))
    worker = DagCli(
        args.worker, args.sql, args.table, args.job or Path(directory) / "dag-job.json",
        args.output_root, args.row_key, payload=payload, stage_tables=args.stage_table,
        stage_dlq_tables=args.stage_dlq_table, lance_tables=args.lance_table,
        paimon_tables=args.paimon_table, input_dialect=args.input_dialect,
        local_executable=_worker_executable(args.worker, directory, payload),
    )
    job = worker.plan_dag(args.concurrency, args.max_attempts)
    coordinator = worker
    concurrency = args.concurrency
    observe = limiter is not None and limiter.observes_attempts
    if args.execution_mode == "actor":
        coordinator, executor, concurrency = _actor_job(
            stack, worker, args, observe_attempts=observe, dag=True,
        )
    elif args.execution_mode == "task":
        executor = RayExecutor(worker, args.timeout, args.ray_address,
                               confirm_stop=True, report_failure=observe,
                               scheduling_strategy=args.scheduling_strategy)
    else:
        executor = _LocalExecutor(worker, concurrency, args.timeout, report_failure=observe)
        stack.callback(executor.close)
    return drive_dag(
        coordinator, executor, job, timeout=args.timeout, concurrency=concurrency,
        max_attempts=args.max_attempts, rate_limiter=limiter, cleanup=args.cleanup_intermediate_shuffle,
    )
