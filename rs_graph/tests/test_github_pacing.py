#!/usr/bin/env python

import pytest

from rs_graph.bin.armm_inferred_source_pipeline import _github_pacing_wait_seconds


def test_pacing_waits_out_the_rest_of_the_minimum_batch_time() -> None:
    # 797 requests on 9 tokens at 85% of 5000 an hour need 75 s
    wait = _github_pacing_wait_seconds(797, elapsed_seconds=60, n_tokens=9, pacing_share=0.85)
    assert wait == pytest.approx(15, abs=0.1)


def test_pacing_does_not_wait_when_the_batch_was_slow_enough() -> None:
    assert _github_pacing_wait_seconds(797, 97, 9, 0.85) == 0
    assert _github_pacing_wait_seconds(0, 1, 9, 0.85) == 0
