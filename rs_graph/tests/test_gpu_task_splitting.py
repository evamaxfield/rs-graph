#!/usr/bin/env python

from rs_graph.bin.pipeline_utils import _balanced_lists


def test_balanced_lists_evens_out_weight() -> None:
    groups = _balanced_lists([8, 1, 1, 1, 1, 4, 4], n_lists=3, weight=lambda item: item)

    assert sorted(item for group in groups for item in group) == [1, 1, 1, 1, 4, 4, 8]
    assert sorted(sum(group) for group in groups) == [6, 6, 8]


def test_balanced_lists_drops_empty_lists() -> None:
    assert _balanced_lists([1, 2], n_lists=3, weight=lambda _: 1) == [[1], [2]]
    assert _balanced_lists([], n_lists=3, weight=lambda _: 1) == []

