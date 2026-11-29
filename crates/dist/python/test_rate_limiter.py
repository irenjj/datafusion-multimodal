# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import math
import unittest

from rate_limiter import GlobalRateLimiter
from test_ray_driver import FakeWorker, ScriptedExecutor, run


class GlobalRateLimiterTests(unittest.TestCase):
    def test_refill_does_not_accumulate_burst_or_release_active_permit(self):
        now = 0
        limiter = GlobalRateLimiter(1, 2, clock=lambda: now)
        self.assertTrue(limiter.try_acquire())
        self.assertEqual(limiter.delay(), math.inf)
        now = 120
        self.assertFalse(limiter.try_acquire())
        limiter.release()
        self.assertTrue(limiter.try_acquire())
        limiter.release()
        self.assertEqual(limiter.delay(), 30)
        now = 149
        self.assertFalse(limiter.try_acquire())
        now = 150
        self.assertTrue(limiter.try_acquire())
        limiter.release()

    def test_driver_waits_for_tokens_and_reuses_permits(self):
        class Executor(ScriptedExecutor):
            def __init__(self):
                super().__init__([])
                self.dispatched_at = []
                self.wakeups = []
                self.finished_at = {}

            def submit(self, split_id, attempt_id):
                ticket = super().submit(split_id, attempt_id)
                self.dispatched_at.append(self.now)
                self.finished_at[ticket] = self.now + (45 if split_id == 1 else 1)
                return ticket

            def wait(self, active, timeout):
                self.now = min(self.now + timeout, *(self.finished_at[h] for h in active))
                return [h for h in active if self.finished_at[h] <= self.now]

            def dispatch_wait(self, delay):
                self.wakeups.append(delay)
                self.now += delay

        executor = Executor()
        limiter = GlobalRateLimiter(1, 2, clock=lambda: executor.now)
        worker = FakeWorker([0, 1, 2])
        self.assertEqual(
            run(worker, executor, concurrency=4, rate_limiter=limiter,
                wait_for_dispatch=executor.dispatch_wait),
            [(0, 0), (1, 0), (2, 0)],
        )
        self.assertEqual(executor.dispatched_at, [0, 30, 75])
        self.assertEqual(executor.wakeups, [29])
        self.assertEqual(limiter.delay(), 29)

    def test_dispatch_timer_wakes_while_another_attempt_is_running(self):
        executor = ScriptedExecutor([(30, []), (1, [(1, 0)]), (1, [(0, 0)])])
        wait = executor.wait

        def check_wait(active, timeout):
            if executor.now == 0:
                self.assertEqual(timeout, 30)
            return wait(active, timeout)

        executor.wait = check_wait
        limiter = GlobalRateLimiter(2, 2, clock=lambda: executor.now)
        self.assertEqual(run(FakeWorker([0, 1]), executor, rate_limiter=limiter),
                         [(0, 0), (1, 0)])

    def test_revocation_precedes_inflight_permit_reuse(self):
        executor = ScriptedExecutor([(5, []), (1, [(0, 0), (0, 1)])])
        limiter = GlobalRateLimiter(1, clock=lambda: executor.now)
        cancel = executor.cancel

        def confirm_reap(handle):
            self.assertFalse(limiter.try_acquire())
            cancel(handle)

        executor.cancel = confirm_reap
        self.assertEqual(run(FakeWorker([0]), executor, rate_limiter=limiter, timeout=5),
                         [(0, 1)])
        self.assertEqual(executor.cancelled, [(0, 0)])
        self.assertEqual(executor.read, [(0, 1)])
        self.assertTrue(limiter.try_acquire())
        limiter.release()

    def test_unconfirmed_revocation_stops_dispatch(self):
        executor = ScriptedExecutor([(5, [])])
        limiter = GlobalRateLimiter(1, clock=lambda: executor.now)

        def unavailable(_handle):
            raise RuntimeError("worker termination unconfirmed")

        executor.cancel = unavailable
        with self.assertRaisesRegex(RuntimeError, "termination unconfirmed"):
            run(FakeWorker([0, 1]), executor, rate_limiter=limiter, timeout=5)
        self.assertEqual(executor.submitted, [(0, 0)])

    def test_quotas_settle_measured_usage_and_expire_at_the_earliest_fit(self):
        now = 0
        limiter = GlobalRateLimiter(max_rpm=10, max_tpm=100, clock=lambda: now)
        self.assertTrue(limiter.try_acquire("probe"))
        self.assertFalse(limiter.try_acquire("too soon"))
        self.assertEqual(limiter.delay(), math.inf)
        now = 1
        limiter.release("probe", metrics={"llm_requests": 2, "input_tokens": 15,
                                          "output_tokens": 5}, success=True)
        self.assertTrue(limiter.try_acquire("first"))
        self.assertTrue(limiter.try_acquire("second"))
        now = 2
        limiter.release("second", metrics={"llm_requests": 5, "input_tokens": 50,
                                           "output_tokens": 15})
        self.assertEqual(limiter.delay(), 60)
        limiter.release("first")
        self.assertEqual(limiter.delay(), 59)
        now = 61
        self.assertEqual(limiter.delay(), 0)
        self.assertTrue(limiter.try_acquire("next"))
        limiter.release("next")

    def test_tpm_and_split_bucket_delays_combine_with_inflight(self):
        now = 0
        limiter = GlobalRateLimiter(2, 2, max_tpm=60, clock=lambda: now)
        self.assertTrue(limiter.try_acquire(0))
        limiter.release(0, metrics={"input_tokens": 30, "output_tokens": 5}, success=True)
        self.assertEqual(limiter.delay(), 60)
        now = 60
        self.assertTrue(limiter.try_acquire(1))
        self.assertEqual(limiter.delay(), math.inf)
        limiter.release(1, metrics={"input_tokens": 5}, success=True)
        self.assertEqual(limiter.delay(), 30)
        now = 90
        self.assertTrue(limiter.try_acquire(2))
        now = 120
        self.assertTrue(limiter.try_acquire(3))
        self.assertEqual(limiter.delay(), math.inf)
        limiter.release(3)
        limiter.release(2)

    def test_oversized_estimate_drains_both_windows_and_dispatches_exclusively(self):
        now = 0
        limiter = GlobalRateLimiter(max_rpm=6, max_tpm=20, clock=lambda: now)
        self.assertTrue(limiter.try_acquire(0))
        limiter.release(0, metrics={"llm_requests": 1, "output_tokens": 28}, success=True)
        now = 59
        self.assertEqual(limiter.delay(), 1)
        self.assertFalse(limiter.try_acquire(1))
        now = 60
        with self.assertLogs("rate_limiter", level="WARNING") as log:
            self.assertTrue(limiter.try_acquire(1))
        self.assertEqual(len(log.output), 1)
        self.assertEqual(limiter.delay(), math.inf)
        limiter.release(1, metrics={"llm_requests": 1})
        self.assertEqual(limiter.delay(), 60)
        now = 120
        with self.assertNoLogs("rate_limiter", level="WARNING"):
            self.assertTrue(limiter.try_acquire(2))
        limiter.release(2)
        self.assertEqual(limiter.stats["quota_waits"], 1)

    def test_aimd_cooldown_floor_and_recovery(self):
        now = 0
        limiter = GlobalRateLimiter(8, adaptive_concurrency=True, adaptive_cooldown=10,
                                    adaptive_increase_every=2, clock=lambda: now)
        limiter.set_concurrency(12)

        def complete(*, metrics=None, dlq_by_code=None, error_code=None, success=True):
            self.assertTrue(limiter.try_acquire())
            limiter.release(metrics=metrics, dlq_by_code=dlq_by_code,
                            error_code=error_code, success=success)

        self.assertEqual(limiter.effective_concurrency, 8)
        complete(metrics={"llm_retries": 1})
        self.assertEqual(limiter.effective_concurrency, 4)
        now = 9
        complete(dlq_by_code={"RATE_LIMITED": 1})
        complete()
        complete()
        self.assertEqual(limiter.effective_concurrency, 4)
        now = 10
        complete(dlq_by_code={"RATE_LIMITED": 1})
        self.assertEqual(limiter.effective_concurrency, 2)
        now = 20
        complete(error_code="RATE_LIMITED", success=False)
        self.assertEqual(limiter.effective_concurrency, 1)
        now = 30
        complete(metrics={"llm_retries": 1})
        self.assertEqual(limiter.effective_concurrency, 1)
        now = 39
        complete()
        now = 40
        complete()
        self.assertEqual(limiter.effective_concurrency, 1)
        complete(success=False)
        complete()
        self.assertEqual(limiter.effective_concurrency, 1)
        complete()
        self.assertEqual(limiter.effective_concurrency, 2)
        for expected in range(3, 9):
            complete()
            self.assertEqual(limiter.effective_concurrency, expected - 1)
            complete()
            self.assertEqual(limiter.effective_concurrency, expected)
        complete()
        complete()
        self.assertEqual(limiter.effective_concurrency, 8)
        self.assertEqual(limiter.stats, {
            "decreases": 3, "min_effective_concurrency": 1, "quota_waits": 0,
        })

    def test_decrease_leaves_active_attempts_running(self):
        limiter = GlobalRateLimiter(adaptive_concurrency=True, clock=lambda: 0)
        limiter.set_concurrency(4)
        for i in range(4):
            self.assertTrue(limiter.try_acquire(i))
        limiter.release(1, metrics={"llm_retries": 1}, success=True)
        self.assertEqual(limiter.effective_concurrency, 2)
        self.assertEqual(limiter.delay(), math.inf)
        limiter.release(2, success=True)
        self.assertFalse(limiter.try_acquire(4))
        limiter.release(3, success=True)
        self.assertTrue(limiter.try_acquire(4))
        limiter.release(0)
        limiter.release(4)

    def test_failed_attempts_with_metrics_are_charged_and_retried(self):
        class Executor(ScriptedExecutor):
            def result(self, ticket):
                receipt = super().result(ticket)
                if ticket == (0, 0):
                    error = RuntimeError("test provider throttled the attempt")
                    error.metrics = {"llm_requests": 3, "output_tokens": 10}
                    error.code = "RATE_LIMITED"
                    raise error
                return {**receipt, "metrics": {"llm_requests": 1, "output_tokens": 9}}

        executor = Executor([(1, [(0, 0)]), (1, [(0, 1)])])
        limiter = GlobalRateLimiter(max_rpm=3, max_tpm=20, adaptive_concurrency=True,
                                    clock=lambda: executor.now)
        waits = []

        def wait(delay):
            waits.append(delay)
            executor.now += delay

        result = run(FakeWorker([0]), executor, concurrency=2, rate_limiter=limiter,
                     wait_for_dispatch=wait)
        self.assertEqual(result, [(0, 1)])
        self.assertEqual(waits, [60])
        self.assertEqual(executor.cancelled, [(0, 0)])
        self.assertEqual(limiter.stats, {
            "decreases": 1, "min_effective_concurrency": 1, "quota_waits": 1,
        })

    def test_expired_receipt_is_metered_without_committing_it(self):
        class Executor(ScriptedExecutor):
            def result(self, ticket):
                receipt = super().result(ticket)
                receipt["metrics"] = {"llm_requests": 1}
                return receipt

        for ready_at_deadline in (False, True):
            with self.subTest(ready_at_deadline=ready_at_deadline):
                executor = Executor([(5, [(0, 0)] if ready_at_deadline else []), (1, [(0, 1)])])
                limiter = GlobalRateLimiter(max_rpm=2, clock=lambda: executor.now)
                waits = []

                def wait(delay):
                    waits.append(delay)
                    executor.now += delay

                def cancel(ticket):
                    ScriptedExecutor.cancel(executor, ticket)
                    if not ready_at_deadline:
                        return executor.result(ticket)

                executor.cancel = cancel
                self.assertEqual(run(FakeWorker([0]), executor, timeout=5, rate_limiter=limiter,
                                     wait_for_dispatch=wait), [(0, 1)])
                self.assertEqual(waits, [60])
                self.assertEqual(executor.read, [(0, 0), (0, 1)])
                self.assertEqual(executor.cancelled, [(0, 0)])

    def test_invalid_limits_and_aimd_settings(self):
        for options, flag in (
            ({"max_rpm": 0}, "max-rpm"), ({"max_tpm": -1}, "max-tpm"),
            ({"max_rpm": float("nan")}, "max-rpm"), ({"max_tpm": True}, "max-tpm"),
            ({"adaptive_concurrency": "yes"}, "adaptive-concurrency"),
            ({"adaptive_cooldown": 30}, "requires.*adaptive-concurrency"),
            ({"adaptive_increase_every": 2}, "requires.*adaptive-concurrency"),
            ({"adaptive_concurrency": True, "adaptive_cooldown": float("nan")}, "adaptive-cooldown"),
            ({"adaptive_concurrency": True, "adaptive_cooldown": 0}, "adaptive-cooldown"),
            ({"adaptive_concurrency": True, "adaptive_increase_every": -1}, "adaptive-increase-every"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, flag):
                GlobalRateLimiter(**options)
