# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Persistent worker transport and the job-scoped Ray actor pool."""

import asyncio
from collections import deque
from contextlib import suppress
import itertools
import json
import os
import sys
import tempfile
from uuid import uuid4


# Ray can kill the actor without running Python cleanup. Arm the signal in a fresh
# interpreter before exec, since running Python in a forked Ray worker is unsafe.
_GUARDED_EXEC = """\
import ctypes, os, signal, sys
PR_SET_PDEATHSIG = 1
if ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0):
    sys.exit(1)
if os.getppid() != int(sys.argv[1]):
    sys.exit(1)
os.execvp(sys.argv[2], sys.argv[2:])
"""


class _ProtocolError(RuntimeError):
    pass


class _CommandError(RuntimeError):
    def __init__(self, message, *, code=None, metrics=None, dlq_by_code=None):
        super().__init__(message)
        self.code = code
        self.metrics = metrics
        self.dlq_by_code = dlq_by_code


class ServeProcess:
    """One job per daemon, with one request outstanding at a time."""

    def __init__(self, executable, job_id, job, payload, redact, *, backfill=False, dag=False):
        self._executable = os.fspath(executable)
        self._job_id = job_id
        self._job = job
        self._payload = payload
        self._redact = redact
        self._load_command = ("load_dag" if dag else
                              "load_lance_backfill_job" if backfill else "load_job")
        self._process = None

    async def _start(self):
        args = [self._executable, "serve"]
        if sys.platform == "linux":
            args[:0] = [sys.executable, "-c", _GUARDED_EXEC, str(os.getpid())]
        self._process = await asyncio.create_subprocess_exec(
            *args, env={**os.environ, **self._payload},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            # Forward structured, redacted errors only. Raw diagnostics can contain secrets.
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await self._exchange(self._load_command, job_id=self._job_id, job=self._job)
        except _CommandError:
            await self.abort()
            raise

    async def _exchange(self, command, **fields):
        request = json.dumps({"command": command, **fields}, separators=(",", ":"))
        self._process.stdin.write(request.encode("utf-8") + b"\n")
        await self._process.stdin.drain()
        line = bytearray()
        while True:
            chunk = await self._process.stdout.read(65536)
            if not chunk:
                raise _ProtocolError("daemon closed stdout before replying")
            line.extend(chunk)
            if b"\n" in chunk:
                break
        try:
            reply = json.loads(line)
        except (ValueError, UnicodeError):
            raise _ProtocolError("invalid JSON reply") from None
        if isinstance(reply, dict):
            if reply.get("ok") is True and "result" in reply:
                return reply["result"]
            if reply.get("ok") is False and isinstance(reply.get("error"), dict):
                error = reply["error"]
                message = error.get("message")
                if isinstance(message, str):
                    detail = self._redact(message, self._payload)
                    raise _CommandError(f"dist-worker serve {command}: {detail}",
                                        code=error.get("code"), metrics=error.get("metrics"),
                                        dlq_by_code=error.get("dlq_by_code"))
        raise _ProtocolError("invalid reply envelope")

    async def request(self, command, *, timeout=None, **fields):
        async def exchange():
            if self._process is None:
                await self._start()
            return await self._exchange(command, job_id=self._job_id, **fields)

        try:
            return await asyncio.wait_for(exchange(), timeout)
        except asyncio.CancelledError:
            await self.abort()
            raise
        except asyncio.TimeoutError:
            await self.abort()
            raise TimeoutError(f"dist-worker serve {command} timed out") from None
        except (OSError, _ProtocolError) as error:
            await self.abort()
            detail = self._redact(str(error), self._payload)
            raise RuntimeError(f"dist-worker serve {command}: {detail}") from None

    async def abort(self):
        if self._process is not None:
            with suppress(ProcessLookupError):
                self._process.kill()
            await self._process.communicate()
            self._process = None

    async def close(self):
        async def shutdown():
            await self._exchange("shutdown")
            self._process.stdin.close()
            await self._process.wait()
            self._process = None

        if self._process is not None:
            try:
                await asyncio.wait_for(shutdown(), 5)
            except (asyncio.TimeoutError, OSError, _ProtocolError, _CommandError):
                await self.abort()


class ServeCoordinator:
    """Use one local daemon for all commits and finalization after CLI planning."""

    def __init__(self, worker, job_id, *, dag=False):
        self._worker = worker
        self._job_id = job_id
        self._dag = dag
        self._session = None
        self._loop = asyncio.new_event_loop()

    def _load(self, job):
        self._session = ServeProcess(
            self._worker.local_executable, self._job_id, job, self._worker.payload,
            self._worker.redact, dag=self._dag,
        )

    def plan(self):
        job = self._worker.plan()
        self._load(job)
        return job

    def start_dag(self, job):
        self._load(job)
        self._request("start_dag")

    def _request(self, command, **fields):
        task = self._loop.create_task(self._session.request(command, **fields))
        try:
            return self._loop.run_until_complete(task)
        except KeyboardInterrupt:
            task.cancel()
            with suppress(asyncio.CancelledError):
                self._loop.run_until_complete(task)
            raise

    def commit(self, receipt):
        self._request("commit_dag_task" if self._dag else "commit_split", receipt=receipt)

    def finalize(self):
        return self._request("finalize_stage")

    def finalize_dag(self, stage_id):
        return self._request("finalize_dag", stage_id=stage_id)

    def cleanup_dag(self):
        self._request("cleanup_dag")

    def close(self):
        try:
            if self._session is not None:
                self._loop.run_until_complete(self._session.close())
        finally:
            self._loop.close()


class DistWorkerActor:
    """Own a worker executable and restart its daemon after a revoked lease."""

    def __init__(self, executable, job_id, job, payload, timeout, resolve, redact, *,
                 backfill=False, dag=False):
        self._directory = tempfile.TemporaryDirectory(prefix="dist-worker-")
        executable = resolve(executable, self._directory.name, payload)
        self._session = ServeProcess(executable, job_id, job, payload, redact,
                                     backfill=backfill, dag=dag)
        self._command, self._split_field = (
            ("write_lance_backfill_unit", "fragment_id") if backfill else ("run_split", "split_id")
        )
        self._timeout = timeout
        self._revoked = -1
        self._current = None

    async def run_split(self, ticket, split_id, attempt_id, stage_id=None):
        if ticket <= self._revoked:
            raise RuntimeError("Split lease revoked")
        if self._current is not None:
            raise RuntimeError("Worker already executing a split")
        if stage_id is None:
            request = self._session.request(self._command, attempt_id=attempt_id,
                                            timeout=self._timeout, **{self._split_field: split_id})
        else:
            request = self._session.request("run_dag_task", timeout=self._timeout, task={
                "stage_id": stage_id, "task_id": split_id, "attempt_id": attempt_id,
            })
        task = asyncio.create_task(request)
        self._current = (ticket, task)
        try:
            return await task
        finally:
            self._current = None

    async def revoke(self, ticket):
        self._revoked = max(self._revoked, ticket)
        if self._current is not None and ticket == self._current[0]:
            _, task = self._current
            task.cancel()
            with suppress(asyncio.CancelledError, RuntimeError, TimeoutError):
                await task
            await self._session.abort()

    async def close(self):
        if self._current is not None:
            await self.revoke(self._current[0])
        await self._session.close()
        self._directory.cleanup()


class RayActorExecutor:
    """Dispatch at most one attempt per actor and confirm revocation before reuse."""

    def __init__(self, ray, worker, timeout, create_actor, wait_ready, *, payload=None, observe_attempts=False):
        self.job_id = uuid4().hex
        self._ray = ray
        self._wait_ready = wait_ready
        self._timeout = timeout
        self._worker = worker
        self._create_actor = create_actor
        self._observe_attempts = observe_attempts
        self._job = None
        self._payload = ray.put(worker.payload if payload is None else payload)
        self._tickets = itertools.count()
        self._actors = set()
        self._idle = deque()
        self._active = {}

    def submit(self, split_id, attempt_id, *, stage_id=None):
        if self._idle:
            actor = self._idle.popleft()
        else:
            if self._job is None:
                self._job = self._ray.put(json.loads(self._worker.job_path.read_bytes()))
            actor = self._create_actor.remote(
                self._worker.executable, self.job_id, self._job, (self._payload,), self._timeout,
            )
            self._actors.add(actor)
        ticket = next(self._tickets)
        args = (ticket, split_id, attempt_id) if stage_id is None else (ticket, split_id, attempt_id, stage_id)
        handle = actor.run_split.remote(*args)
        self._active[handle] = (actor, ticket)
        return handle

    def wait(self, handles, timeout):
        return self._wait_ready(self._ray, handles, timeout)

    def result(self, handle):
        actor, _ = self._active[handle]
        try:
            receipt = self._ray.get(handle)
        except self._ray.exceptions.ActorDiedError:
            self._actors.remove(actor)
            del self._active[handle]
            raise
        except self._ray.exceptions.RayTaskError:
            # The method returned an error after cleaning up its request.
            self._idle.append(actor)
            del self._active[handle]
            raise
        self._idle.appendleft(actor)
        del self._active[handle]
        return receipt

    def cancel(self, handle):
        if handle not in self._active:
            return
        actor, ticket = self._active[handle]
        try:
            self._ray.get(actor.revoke.remote(ticket), timeout=self._timeout)
        except self._ray.exceptions.ActorDiedError:
            self._actors.remove(actor)
        except Exception:
            self._ray.kill(actor, no_restart=True)
            try:
                self._ray.get(actor.revoke.remote(ticket), timeout=self._timeout)
            except self._ray.exceptions.ActorDiedError:
                self._actors.remove(actor)
            except Exception:
                raise RuntimeError("Could not confirm termination of expired worker") from None
            else:
                self._actors.remove(actor)
        else:
            # Prefer an already healthy daemon to this actor's next cold start.
            self._idle.append(actor)
        del self._active[handle]
        if self._observe_attempts:
            # Revocation can race a finished receipt. It reports usage but cannot publish.
            try:
                return self._ray.get(handle, timeout=0)
            except self._ray.exceptions.RayTaskError as error:
                return error
            except self._ray.exceptions.RayError:
                pass

    def close(self):
        try:
            refs = [actor.close.remote() for actor in self._actors]
            with suppress(self._ray.exceptions.RayError):
                if refs:
                    self._ray.get(refs, timeout=self._timeout)
        finally:
            for actor in self._actors:
                with suppress(self._ray.exceptions.RayError):
                    self._ray.kill(actor, no_restart=True)
            self._active.clear()
            self._idle.clear()
            self._actors.clear()
