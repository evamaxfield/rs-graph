#!/usr/bin/env python

"""Count requests, retries and errors per API, so rate limits show up in the batch logs."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import requests

###############################################################################

KINDS = (
    "requests",
    "retries",
    "rate_limited",
    "secondary_limit",
    "server_error",
    "client_error",
    "other_error",
)


@dataclass
class ApiStats:
    """Request and error counts per API, with each API's first and last request time."""

    counts: Counter[str] = field(default_factory=Counter)  # "openalex:retries" -> n
    windows: dict[str, tuple[float, float]] = field(default_factory=dict)

    def add(self, api: str, kind: str) -> None:
        """Count one event, and widen the API's request window on a request."""
        self.counts[f"{api}:{kind}"] += 1
        if kind == "requests":
            now = time.time()
            first, last = self.windows.get(api, (now, now))
            self.windows[api] = (min(first, now), max(last, now))

    def merge(self, other: ApiStats) -> None:
        """Sum another set of counts into this one, keeping the widest request windows."""
        self.counts.update(other.counts)
        for api, (first, last) in other.windows.items():
            own_first, own_last = self.windows.get(api, (first, last))
            self.windows[api] = (min(first, own_first), max(last, own_last))

    def summary(self) -> dict[str, dict[str, float]]:
        """Return every kind plus the seconds and requests per second, for each API seen."""
        summary: dict[str, dict[str, float]] = {}
        for api in sorted({key.split(":")[0] for key in self.counts}):
            first, last = self.windows.get(api, (0.0, 0.0))
            seconds = last - first
            n_requests = self.counts[f"{api}:requests"]
            summary[api] = {kind: self.counts[f"{api}:{kind}"] for kind in KINDS}
            summary[api]["seconds"] = round(seconds, 1)
            summary[api]["req_per_s"] = round(n_requests / seconds, 1) if seconds > 0 else 0.0
        return summary


def classify_status(status: int, body: str) -> str | None:
    """Return the error kind of an HTTP status, or None when it is not an error."""
    if status < 400:
        return None
    if "secondary rate limit" in body.lower():
        return "secondary_limit"
    if status == 429 or (status == 403 and "rate limit" in body.lower()):
        return "rate_limited"
    if status >= 500:
        return "server_error"
    return "client_error"


###############################################################################

# Each task gets its own stats (a Dask worker runs one task per thread)
_task_stats: ContextVar[ApiStats | None] = ContextVar("api_task_stats", default=None)
# Calls made outside a task, and the totals the orchestrator merges the tasks' stats into
_process_stats = ApiStats()
_lock = threading.Lock()


def record(api: str, kind: str) -> None:
    """Count one event in the current task's stats, else in the process stats."""
    task_stats = _task_stats.get()
    if task_stats is not None:
        task_stats.add(api, kind)
    else:
        with _lock:
            _process_stats.add(api, kind)


def record_status(api: str, status: int, body: str = "") -> str | None:
    """Count the error kind of an HTTP status, if it is an error, and return the kind."""
    kind = classify_status(status, body)
    if kind is not None:
        record(api, kind)
    return kind


def count_responses(api: str) -> dict[str, list[Any]]:
    """Return requests `hooks` that count each response as a request, plus its error kind."""

    def hook(response: requests.Response, *args: Any, **kwargs: Any) -> None:
        record(api, "requests")
        status = response.status_code
        record_status(api, status, response.text if status >= 400 else "")

    return {"response": [hook]}


@contextmanager
def collect() -> Iterator[ApiStats]:
    """Count this task's API calls separately from every other task's."""
    stats = ApiStats()
    token = _task_stats.set(stats)
    try:
        yield stats
    finally:
        _task_stats.reset(token)


def merge(stats: ApiStats) -> None:
    """Add a finished task's stats to the process stats."""
    with _lock:
        _process_stats.merge(stats)


def take() -> dict[str, dict[str, float]]:
    """Return the summary of the process stats, then start them over."""
    global _process_stats
    with _lock:
        summary = _process_stats.summary()
        _process_stats = ApiStats()
    return summary
