#!/usr/bin/env python

import pytest

from rs_graph.utils import api_stats

###############################################################################


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, "", None),
        (304, "", None),
        (404, "", "client_error"),
        (429, "", "rate_limited"),
        (403, "API rate limit exceeded", "rate_limited"),
        (403, "You have exceeded a secondary rate limit", "secondary_limit"),
        (403, "Forbidden", "client_error"),
        (500, "", "server_error"),
        (503, "", "server_error"),
    ],
)
def test_classify_status(status: int, body: str, expected: str | None) -> None:
    assert api_stats.classify_status(status, body) == expected


def test_merge_sums_counts_and_widens_windows() -> None:
    first = api_stats.ApiStats()
    first.add("github", "requests")
    first.add("github", "rate_limited")
    second = api_stats.ApiStats()
    second.add("github", "requests")
    second.add("openalex", "requests")
    first.windows["github"] = (100.0, 110.0)
    second.windows["github"] = (90.0, 105.0)

    first.merge(second)

    assert first.counts["github:requests"] == 2
    assert first.counts["github:rate_limited"] == 1
    assert first.counts["openalex:requests"] == 1
    assert first.windows["github"] == (90.0, 110.0)


def test_summary_reports_every_kind_and_the_rate() -> None:
    stats = api_stats.ApiStats()
    for _ in range(20):
        stats.add("openalex", "requests")
    stats.add("openalex", "retries")
    stats.windows["openalex"] = (100.0, 110.0)

    summary = stats.summary()

    assert set(summary) == {"openalex"}
    assert set(api_stats.KINDS) <= set(summary["openalex"])
    assert summary["openalex"]["requests"] == 20
    assert summary["openalex"]["retries"] == 1
    assert summary["openalex"]["rate_limited"] == 0
    assert summary["openalex"]["seconds"] == 10.0
    assert summary["openalex"]["req_per_s"] == 2.0


def test_collect_keeps_task_counts_out_of_the_process_stats() -> None:
    api_stats.take()
    with api_stats.collect() as stats:
        api_stats.record("github", "requests")
    assert stats.counts["github:requests"] == 1
    assert api_stats.take() == {}

    api_stats.merge(stats)
    assert api_stats.take()["github"]["requests"] == 1
