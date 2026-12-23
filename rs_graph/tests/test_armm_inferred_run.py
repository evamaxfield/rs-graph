"""Tests for the pipeline's restart behaviour: chunk naming, skip-done, atomic writes, a
simulated interruption, the chunk runner and the dataset hand-off. No network, no Coiled."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from rs_graph.bin import armm_inferred_pipeline as pipeline
from rs_graph.sources.armm_inferred import (
    api_cache,
    dataset,
    enrich,
    run_layout,
    scoring,
    sources,
)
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


###############################################################################
# The chunk runner: skip-done, write on arrival, failures left for the next run


class FakeFuture:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome

    def result(self) -> Any:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeTask:
    """Stands in for a Prefect task: `submit` returns a future that is already done."""

    def __init__(self, fails_on: set[str]) -> None:
        self.fails_on = fails_on
        self.submitted: list[str] = []

    def submit(self, **arguments: Any) -> FakeFuture:
        name = arguments["name"]
        self.submitted.append(name)
        return FakeFuture(
            RuntimeError("worker died") if name in self.fails_on else name.upper()
        )


def test_run_chunks_writes_each_result_and_counts_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline, "wait", lambda futures, timeout: SimpleNamespace(done=set(futures))
    )
    task = FakeTask(fails_on={"b"})
    written: dict[str, str] = {}
    n_failed = pipeline._run_chunks(
        task,
        {name: {"name": name} for name in "abc"},
        max_in_flight=2,
        on_result=written.__setitem__,
    )
    assert n_failed == 1
    assert written == {"a": "A", "c": "C"}


def test_a_rerun_only_does_the_chunks_without_a_marker(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    chunks = {"chunk-0000": 0, "chunk-0001": 1, "chunk-0002": 2}
    folder.write_chunk(TABLES, "chunk-0001", _chunk_tables(1))
    todo = pipeline._chunks_still_to_do(folder, TABLES, chunks)
    assert list(todo) == ["chunk-0000", "chunk-0002"]


###############################################################################
# The lookup stage restarts where it stopped


def test_lookups_resume_after_an_interruption_without_repeating_finished_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = sources.SOURCES["chemrxiv"]
    folder = RunFolder(tmp_path)
    linking = pl.DataFrame({"article_id": ["a", "b", "c"]})
    folder.write_table(run_layout.ARTICLES_WITH_LINKS, "chunk-0000", linking)
    folder.write_table(
        run_layout.LINKS, "chunk-0000", pl.DataFrame({"article_id": ["a", "b", "c"]})
    )
    folder.write_table(
        run_layout.FETCH, "chunk-0000", pl.DataFrame({"article_id": ["a", "b", "c"]})
    )
    seen: list[str] = []

    def fake_enrich_tables(source, frame, links_df, fetch_df, settings):
        article = frame["article_id"][0]
        seen.append(article)
        if article == "b" and len(seen) == 2:
            raise KeyboardInterrupt
        return enrich.EnrichResult(
            pairs=pl.DataFrame({"article_id": [article]}),
            armm_inputs=pl.DataFrame({"pair_id": [article], "text": ["t"]}),
            responses=pl.DataFrame({"key": [article]}),
        )

    monkeypatch.setattr(enrich, "enrich_tables", fake_enrich_tables)
    settings = enrich.EnrichSettings()
    with pytest.raises(KeyboardInterrupt):
        pipeline._lookup_stage(source, folder, settings, chunk_articles=1)
    assert folder.finished_chunks(run_layout.LOOKUP_STAGE_TABLES) == {"chunk-0000"}

    pipeline._lookup_stage(source, folder, settings, chunk_articles=1)
    assert seen == ["a", "b", "b", "c"]
    assert folder.read_table(run_layout.PAIRS)["article_id"].to_list() == ["a", "b", "c"]


###############################################################################
# Scoring and the hand-off to ingestion


def test_score_texts_scores_in_order_across_batches() -> None:
    def classifier(texts: list[str]) -> list[dict[str, Any]]:
        return [{"label": "match" if "x" in t else "no-match", "score": 0.5} for t in texts]

    texts = ["x"] * 100 + ["y"] * 3
    labels, scores = scoring.score_texts(classifier, texts)
    assert labels == ["match"] * 100 + ["no-match"] * 3
    assert scores == [0.5] * 103


def test_get_dataset_returns_only_new_pairs_over_the_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = pl.DataFrame(
        {
            "status": ["scored", "scored", "scored", "scoring_failed"],
            "armm_label": ["match", "match", "no-match", None],
            "armm_confidence": [0.99999, 0.9, None, None],
            "in_rs_graph": [False, False, False, False],
            "repo_url": ["https://github.com/o/a", "https://github.com/o/b", "u", "v"],
            "primary_doi": ["10.1/a", "10.1/b", "10.1/c", "10.1/d"],
            "alternate_doi": [None, None, None, None],
        },
        schema_overrides={"alternate_doi": pl.String},
    )
    folder = RunFolder(tmp_path)
    folder.write_table(".", "results", results)
    monkeypatch.setattr(
        sources.SOURCES["chemrxiv"].__class__, "run_folder", lambda self, name: folder
    )
    out = dataset.get_dataset("chemrxiv")
    assert [p.paper_doi for p in out.successful_results] == ["10.1/a"]
