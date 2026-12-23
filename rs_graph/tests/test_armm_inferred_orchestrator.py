"""A whole small run through the orchestrator, with the bucket held in memory and the servers
simulated: launching a server runs its command's work at once, in this process.

It checks the control flow (frame to fetch to enrich to score to results), that finished shards
are skipped when the run is resumed, and that the cost cap pauses a source. No network."""

import io
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest

from rs_graph.sources.armm_inferred import (
    aws,
    chemrxiv,
    enrich,
    instance,
    orchestrator,
    run_layout,
    run_status,
    sources,
)
from rs_graph.sources.armm_inferred.run_store import RunStore


class MemoryStore:
    """Stands in for `RunStore`: the same methods, over a dict."""

    def __init__(self) -> None:
        self.bucket = "test-bucket"
        self.objects: dict[str, bytes] = {}

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))

    def exists(self, key: str) -> bool:
        return key in self.objects

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def write_bytes(self, data: bytes, key: str) -> None:
        self.objects[key] = data

    def read_parquet(self, key: str) -> pl.DataFrame:
        return pl.read_parquet(io.BytesIO(self.objects[key]))

    def write_parquet(self, table: pl.DataFrame, key: str) -> None:
        buffer = io.BytesIO()
        table.write_parquet(buffer)
        self.objects[key] = buffer.getvalue()


def make_frame_shard(article_id: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "article_id": [article_id],
            "source_doi": [article_id],
            "abstract": ["code is at https://github.com/foo/bar"],
        }
    )


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Wire the orchestrator to a memory bucket and simulated servers; return the pieces."""
    store = MemoryStore()
    launches: list[tuple[str, str]] = []
    for index in range(2):
        store.write_bytes(b"", "code/COMMIT")
        shard = run_layout.shard_name(index)
        store.write_parquet(
            make_frame_shard(f"10.26434/chemrxiv-{index}"),
            run_layout.table_key("chemrxiv", run_layout.FRAME, shard, "frame"),
        )

    def launch(
        user_data: str, name: str, instance_type: str, profile: str, **kwargs: Any
    ) -> str:
        launches.append((name, instance_type))
        shards = (
            user_data.split("--shards ")[1].split()[0].split(",")
            if "--shards" in user_data
            else []
        )
        for shard in shards:
            instance.fetch_shard("test-bucket", "chemrxiv", shard)
        # A scoring server: write a score for each of its shards' texts
        for item in user_data.split("--item ")[1:]:
            source_name, shard = item.split()[0].split(":")
            inputs = store.read_parquet(
                run_layout.table_key(source_name, run_layout.ENRICH, shard, "armm-inputs")
            )
            store.write_parquet(
                pl.DataFrame(
                    {
                        "pair_id": inputs["pair_id"],
                        "label": ["match"] * len(inputs),
                        "score": [0.9999] * len(inputs),
                    }
                ),
                run_layout.table_key(source_name, run_layout.SCORE, shard, "armm-scores"),
            )
            store.write_bytes(b"", run_layout.done_key(source_name, run_layout.SCORE, shard))
        return f"i-{len(launches)}"

    def fake_enrich_tables(source, frame, links_df, fetch_df, settings):
        article_id = frame["article_id"][0]
        pairs = pl.DataFrame(
            {
                "source": ["chemrxiv"],
                "article_id": [article_id],
                "source_doi": [article_id],
                "repo_identifier": ["foo/bar"],
                "status": ["pending_score"],
            }
        )
        inputs = pl.DataFrame({"pair_id": [f"{article_id}|foo/bar"], "text": ["input text"]})
        return enrich.EnrichResult(pairs, inputs, pl.DataFrame({"api": []}))

    monkeypatch.setattr(instance, "RunStore", lambda bucket: store)
    monkeypatch.setattr(aws, "launch", launch)
    monkeypatch.setattr(aws, "is_ended", lambda instance_id: True)
    monkeypatch.setattr(aws, "terminate", lambda instance_id: "terminated")
    monkeypatch.setattr(orchestrator.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(enrich, "enrich_tables", fake_enrich_tables)
    monkeypatch.setattr(chemrxiv, "_crossref_relation", lambda doi: {"relation": {}})
    monkeypatch.setattr(instance, "Path", lambda p: tmp_path / p.lstrip("/"))
    # The real merge needs the model's name and version, which need no network
    ledger = run_status.CostLedger(cap_usd=100.0)
    secret_paths = {
        name: tmp_path / name
        for name in ("github-tokens", "open-alex-tokens", "semantic-scholar-key")
    }
    for path in secret_paths.values():
        path.write_text("x")
    config = orchestrator.RunConfig(sources=["chemrxiv"], cap_usd=100.0)
    status = run_status.RunStatus(cast(RunStore, store), ledger, ["chemrxiv"])
    built = orchestrator.Orchestrator(
        cast(RunStore, store),
        config,
        ledger,
        status,
        run_status.Alerter(None, []),
        secret_paths,
        pl.DataFrame(),
        tmp_path,
    )
    return {
        "store": store,
        "launches": launches,
        "orchestrator": built,
        "ledger": ledger,
        "status": status,
    }


def test_a_source_goes_from_frame_to_results(run: dict[str, Any]) -> None:
    run["orchestrator"].run_source("chemrxiv")
    store = run["store"]
    # Both shards were fetched, enriched and scored, and the results folder exists
    for stage in (run_layout.FETCH, run_layout.ENRICH, run_layout.SCORE):
        done = run_layout.finished_shards(
            store.list_keys(f"runs/chemrxiv/{stage}/"), "chemrxiv", stage
        )
        assert done == {"shard-0000", "shard-0001"}
    results = store.read_parquet(run_layout.results_key("chemrxiv", "results.parquet"))
    assert results["status"].to_list() == ["scored", "scored"]
    assert results["pass_09994"].to_list() == [True, True]
    assert run["status"].sources["chemrxiv"].stage == "done"
    # One fetch server (chemrxiv's plan) and one scoring server, both on the ledger
    assert [t for _, t in run["launches"]] == ["c7i.xlarge", "g4dn.xlarge"]
    assert len(run["ledger"].entries) == 2 and all(e.ended_at for e in run["ledger"].entries)


def test_a_resumed_run_launches_nothing_for_finished_shards(run: dict[str, Any]) -> None:
    run["orchestrator"].run_source("chemrxiv")
    launched_before = len(run["launches"])
    run["orchestrator"].run_source("chemrxiv")
    assert len(run["launches"]) == launched_before


def test_the_cost_cap_pauses_the_source_and_launches_nothing(run: dict[str, Any]) -> None:
    run["ledger"].cap_usd = 5.0  # below the ledger's flat overhead plus any server
    run["orchestrator"].run_source("chemrxiv")
    assert run["launches"] == []
    assert run["status"].sources["chemrxiv"].stage == "paused"
    assert "cap" in run["status"].sources["chemrxiv"].errors[-1]


def test_every_shard_of_a_source_is_in_the_registry() -> None:
    assert "chemrxiv" in sources.SOURCES
