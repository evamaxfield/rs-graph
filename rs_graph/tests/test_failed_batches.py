#!/usr/bin/env python

from pathlib import Path

import polars as pl

from rs_graph.bin.armm_inferred_source_pipeline import (
    _read_unprocessed_links,
    _record_failed_rows,
)


def _links(tmp_path: Path) -> str:
    path = tmp_path / "links.parquet"
    pl.DataFrame(
        {
            "paper_doi": ["a", "b", "c"],
            "alternate_dois": [[], [], []],
            "github_link": ["x", "y", "z"],
        }
    ).write_parquet(path)
    return str(path)


def test_failed_rows_are_retried_once_then_set_aside(tmp_path: Path) -> None:
    failed_file = tmp_path / "failed-rows.parquet"
    batch = ({"paper_doi": "a", "github_link": "x"}, {"paper_doi": "b", "github_link": "y"})

    # After one failure both rows are tried again
    _record_failed_rows(batch, "boom", 0, failed_file)
    links = _read_unprocessed_links(_links(tmp_path), tmp_path / "none.parquet", failed_file)
    assert links["paper_doi"].to_list() == ["a", "b", "c"]

    # After the second failure they are set aside, and the attempt count reached 2
    _record_failed_rows(batch, "boom again", 0, failed_file)
    assert pl.read_parquet(failed_file)["attempt"].to_list() == [1, 1, 2, 2]
    links = _read_unprocessed_links(_links(tmp_path), tmp_path / "none.parquet", failed_file)
    assert links["paper_doi"].to_list() == ["c"]
