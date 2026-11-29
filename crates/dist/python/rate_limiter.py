# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Admission control for the single coordinator of a distributed stage."""

from collections import deque
from collections.abc import Mapping
import logging
import math
import sys
import time


DEFAULT_ADAPTIVE_COOLDOWN = 30.0
DEFAULT_ADAPTIVE_INCREASE_EVERY = 8
_WINDOW_SECONDS = 60
_LOG = logging.getLogger("rate_limiter")


def _positive_int(value, flag):
    if type(value) is not int or value < 1:
        raise ValueError(f"{flag} must be a positive integer")


def _count(values, key):
    value = values.get(key) if isinstance(values, Mapping) else None
    return value if type(value) is int and value > 0 else 0


class _UsageWindow:
    def __init__(self, limit):
        self.limit = limit
        self.reserved = 0
        self._settled = 0
        self._expirations = deque()
        self._sample_total = 0
        self._samples = 0

    def estimate(self):
        if not self._samples:
            # A single cold split reserves the full budget while we have no sample.
            return self.limit
        return max(1, (self._sample_total + self._samples - 1) // self._samples)

    def _expire(self, now):
        while self._expirations and self._expirations[0][0] <= now:
            _, amount = self._expirations.popleft()
            self._settled -= amount

    def delay(self, now, estimate, exclusive):
        self._expire(now)
        available = 0 if exclusive else self.limit - estimate
        if self.reserved > available:
            return math.inf
        excess = self._settled + self.reserved - available
        if excess > 0:
            for expires, amount in self._expirations:
                excess -= amount
                if excess <= 0:
                    return expires - now
        return 0

    def settle(self, now, reserved, usage, sample):
        self._expire(now)
        self.reserved -= reserved
        if usage:
            self._settled += usage
            self._expirations.append((now + _WINDOW_SECONDS, usage))
        if sample:
            self._sample_total += usage
            self._samples += 1


class GlobalRateLimiter:
    """Combine a split dispatch bucket, per-attempt usage reservations, and AIMD."""

    def __init__(self, max_inflight=None, splits_per_minute=None, *, max_rpm=None,
                 max_tpm=None, adaptive_concurrency=False, adaptive_cooldown=None,
                 adaptive_increase_every=None, clock=time.monotonic):
        for value, flag in (
            (max_inflight, "--max-global-inflight"),
            (splits_per_minute, "--max-splits-per-minute"),
            (max_rpm, "--max-rpm"),
            (max_tpm, "--max-tpm"),
            (adaptive_increase_every, "--adaptive-increase-every"),
        ):
            if value is not None:
                _positive_int(value, flag)
        if splits_per_minute is not None and splits_per_minute > sys.float_info.max:
            raise ValueError("--max-splits-per-minute is too large")
        if type(adaptive_concurrency) is not bool:
            raise ValueError("--adaptive-concurrency must be a boolean")
        if not adaptive_concurrency and (adaptive_cooldown is not None
                                         or adaptive_increase_every is not None):
            raise ValueError("AIMD tuning requires --adaptive-concurrency")
        if adaptive_cooldown is not None and (
                type(adaptive_cooldown) not in (int, float)
                or not 0 < adaptive_cooldown <= sys.float_info.max):
            raise ValueError("--adaptive-cooldown must be positive and finite")

        self._max_inflight = max_inflight
        self._interval = 0 if splits_per_minute is None else 60 / splits_per_minute
        self._clock = clock
        self._next_token = -math.inf
        self._inflight = 0
        self._windows = {
            unit: _UsageWindow(limit) for unit, limit in (("requests", max_rpm), ("tokens", max_tpm))
            if limit is not None
        }
        self._reservations = {}
        self._warned_oversized = False
        self._quota_waits = 0
        self._adaptive = adaptive_concurrency
        self._cooldown = adaptive_cooldown or DEFAULT_ADAPTIVE_COOLDOWN
        self._increase_every = adaptive_increase_every or DEFAULT_ADAPTIVE_INCREASE_EVERY
        self._cooldown_until = -math.inf
        self._clean_receipts = 0
        self._decreases = 0
        self._ceiling = self._effective = self._minimum = max_inflight

    def set_concurrency(self, concurrency):
        """Use the driver's capacity after applying actor pool and CPU limits."""
        _positive_int(concurrency, "--concurrency")
        self._ceiling = min(concurrency, self._max_inflight or concurrency)
        self._effective = min(self._effective or self._ceiling, self._ceiling)
        self._minimum = min(self._minimum or self._effective, self._effective)

    @property
    def effective_concurrency(self):
        return self._effective

    @property
    def observes_attempts(self):
        return bool(self._windows) or self._adaptive

    @property
    def confirm_stop(self):
        return self._max_inflight is not None or self.observes_attempts

    @property
    def stats(self):
        return {
            "decreases": self._decreases,
            "min_effective_concurrency": self._minimum,
            "quota_waits": self._quota_waits,
        }

    def _at_capacity(self):
        return self._effective is not None and self._inflight >= self._effective

    def _quota_check(self, now):
        estimates = {unit: window.estimate() for unit, window in self._windows.items()}
        oversized = any(estimate > self._windows[unit].limit for unit, estimate in estimates.items())
        if oversized and self._inflight:
            return math.inf, estimates, oversized
        delay = max((window.delay(now, estimates[unit], oversized)
                     for unit, window in self._windows.items()), default=0)
        return delay, estimates, oversized

    def delay(self):
        """Seconds until admission, or infinity until an attempt releases its permit."""
        if self._at_capacity():
            return math.inf
        now = self._clock()
        quota_delay, _, _ = self._quota_check(now)
        return max(quota_delay, self._next_token - now)

    def try_acquire(self, attempt=None):
        """Reserve the current estimate under a stable key until this attempt retires."""
        if self._at_capacity():
            return False
        now = self._clock()
        quota_delay, estimates, oversized = self._quota_check(now)
        if quota_delay:
            self._quota_waits += 1
        if quota_delay or self._next_token > now:
            return False
        if estimates:
            if attempt in self._reservations:
                raise RuntimeError("An attempt already holds a quota permit")
            if oversized and not self._warned_oversized:
                _LOG.warning("Estimated split usage exceeds a job quota. Dispatching exclusively after the window clears.")
                self._warned_oversized = True
            self._reservations[attempt] = estimates
            for unit, amount in estimates.items():
                self._windows[unit].reserved += amount
        self._inflight += 1
        self._next_token = now + self._interval
        return True

    def release(self, attempt=None, *, metrics=None, dlq_by_code=None, error_code=None,
                success=False):
        """Return the reservation and settle reported usage, including on failure."""
        if self._inflight == 0:
            raise RuntimeError("No split permit to release")
        if self._windows:
            if attempt not in self._reservations:
                raise RuntimeError("No quota permit for this attempt")
            estimates = self._reservations.pop(attempt)
            now = self._clock()
            for unit, keys in (("requests", ("llm_requests",)),
                               ("tokens", ("input_tokens", "output_tokens"))):
                if unit in estimates:
                    sample = success and isinstance(metrics, Mapping) and any(key in metrics for key in keys)
                    self._windows[unit].settle(
                        now, estimates[unit], sum(_count(metrics, key) for key in keys), sample,
                    )
        self._inflight -= 1
        if self._adaptive:
            self._observe(metrics, dlq_by_code, error_code, success)

    def _observe(self, metrics, dlq_by_code, error_code, success):
        now = self._clock()
        if now < self._cooldown_until:
            return
        if (_count(metrics, "llm_retries") or error_code == "RATE_LIMITED"
                or _count(dlq_by_code, "RATE_LIMITED")):
            reduced = max(1, self._effective // 2)
            self._decreases += reduced < self._effective
            self._effective = reduced
            self._minimum = min(self._minimum, reduced)
            self._cooldown_until = now + self._cooldown
            self._clean_receipts = 0
        elif not success:
            self._clean_receipts = 0
        elif self._effective < self._ceiling:
            self._clean_receipts += 1
            if self._clean_receipts == self._increase_every:
                self._effective += 1
                self._clean_receipts = 0
