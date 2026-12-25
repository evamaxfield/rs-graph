"""Tests for link extraction's restart behaviour: chunk naming, skip-done, atomic writes and a
simulated interruption. No network, no Coiled."""

from pathlib import Path

import polars as pl
import pytest

from rs_graph.sources.armm_inferred import api_cache, run_layout
from rs_graph.sources.armm_inferred.run_layout import RunFolder

TABLES = run_layout.FETCH_STAGE_TABLES


def _chunk_tables(value: int) -> dict[str, pl.DataFrame]:
    return {table: pl.DataFrame({"article_id": [str(value)]}) for table in TABLES}


###############################################################################
# Chunk layout


def test_split_into_chunks_keeps_every_row_once_with_stable_names() -> None:
    chunks = run_layout.split_into_chunks(pl.DataFrame({"a": list(range(5))}), 2)
    assert list(chunks) == ["chunk-0000", "chunk-0001", "chunk-0002"]
    assert pl.concat(chunks.values())["a"].to_list() == [0, 1, 2, 3, 4]


def test_split_into_chunks_rejects_an_empty_chunk_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_layout.split_into_chunks(pl.DataFrame({"a": [1]}), 0)


def test_a_chunk_is_finished_only_when_its_last_table_exists(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    folder.write_table(run_layout.LINKS, "chunk-0000", pl.DataFrame({"a": [1]}))
    assert folder.finished_chunks(TABLES) == set()
    folder.write_chunk(TABLES, "chunk-0001", _chunk_tables(1))
    assert folder.finished_chunks(TABLES) == {"chunk-0001"}


###############################################################################
# Atomic writes and a simulated interruption


def test_an_interruption_mid_chunk_leaves_no_finished_chunk_and_a_rerun_completes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = RunFolder(tmp_path)
    real_write_atomic = api_cache.write_atomic
    calls = {"n": 0}

    def crash_on_the_third_file(path: Path, data: bytes) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            # The crash happens after the temporary file is written and before it is renamed
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(path.suffix + ".tmp").write_bytes(data[: len(data) // 2])
            raise KeyboardInterrupt
        real_write_atomic(path, data)

    monkeypatch.setattr(api_cache, "write_atomic", crash_on_the_third_file)
    with pytest.raises(KeyboardInterrupt):
        folder.write_chunk(TABLES, "chunk-0000", _chunk_tables(0))

    # The marker table never appeared, so the chunk is not finished; a half file is only a .tmp
    assert folder.finished_chunks(TABLES) == set()
    assert not folder.path(run_layout.FETCH, "chunk-0000").exists()
    assert len(list(tmp_path.rglob("*.tmp"))) == 1

    # The rerun deletes leftovers, redoes the chunk and ends with identical, complete files
    monkeypatch.setattr(api_cache, "write_atomic", real_write_atomic)
    assert folder.remove_unfinished_files() == 1
    folder.write_chunk(TABLES, "chunk-0000", _chunk_tables(0))
    assert folder.finished_chunks(TABLES) == {"chunk-0000"}
    assert folder.read_table(run_layout.LINKS)["article_id"].to_list() == ["0"]
    assert list(tmp_path.rglob("*.tmp")) == []


def test_read_table_stacks_chunks_in_order_and_skips_empty_ones(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    folder.write_table("pairs", "chunk-0001", pl.DataFrame({"a": [2]}))
    folder.write_table("pairs", "chunk-0000", pl.DataFrame({"a": [1]}))
    folder.write_table("pairs", "chunk-0002", pl.DataFrame())
    assert folder.read_table("pairs")["a"].to_list() == [1, 2]
    assert folder.read_table("never-written").is_empty()
