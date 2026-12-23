"""Where a full run keeps its files in the run bucket, and how a source's articles are split
into shards.

A **shard** is a fixed slice of a source's article list, saved and retried as one unit. The
same code names the keys on the Mac (which writes the frames), the fetch servers (which write
the fetch outputs), the orchestrator (which writes the enriched parts and results) and the
scoring servers (which write the scores), so nobody builds a key by hand. Every key is
`runs/<source>/<stage>/<shard>/<table>.parquet`, and a stage's `DONE` marker is written after
its tables, so a shard with a marker is finished and one without is redone.
"""

from __future__ import annotations

import polars as pl

###############################################################################

RUN_PREFIX = "runs"
DONE_MARKER = "DONE"

# The stages that write per-shard files, in order
FRAME = "frame"
FETCH = "fetch"
ENRICH = "enrich"
SCORE = "score"

# The tables each stage writes (the file names inside a shard's folder)
FETCH_TABLES = ("links", "fetch", "frame", "doi-lookups", "api-responses")
ENRICH_TABLES = ("pairs", "armm-inputs", "api-responses")
SCORE_TABLES = ("armm-scores",)

###############################################################################


def shard_name(index: int) -> str:
    """Return a shard's name: `shard-0007`."""
    return f"shard-{index:04d}"


def split_into_shards(frame: pl.DataFrame, shard_size: int) -> dict[str, pl.DataFrame]:
    """Split a frame into shards of `shard_size` rows (the last one may be shorter)."""
    if shard_size < 1:
        raise ValueError("shard_size must be at least 1")
    return {
        shard_name(index): frame.slice(start, shard_size)
        for index, start in enumerate(range(0, len(frame), shard_size))
    }


def table_key(source: str, stage: str, shard: str, table: str) -> str:
    """Return the bucket key of one table a stage wrote for one shard."""
    return f"{RUN_PREFIX}/{source}/{stage}/{shard}/{table}.parquet"


def done_key(source: str, stage: str, shard: str) -> str:
    """Return the bucket key of the marker that says a shard finished a stage."""
    return f"{RUN_PREFIX}/{source}/{stage}/{shard}/{DONE_MARKER}"


def stage_prefix(source: str, stage: str) -> str:
    """Return the bucket prefix that holds every shard of one stage."""
    return f"{RUN_PREFIX}/{source}/{stage}/"


def finished_shards(keys: list[str], source: str, stage: str) -> set[str]:
    """Return the shards that have a `DONE` marker among the given bucket keys."""
    prefix = stage_prefix(source, stage)
    return {
        key.removeprefix(prefix).split("/")[0]
        for key in keys
        if key.startswith(prefix) and key.endswith(f"/{DONE_MARKER}")
    }


def results_key(source: str, name: str) -> str:
    """Return the bucket key of one of a source's final files (`results.parquet`, ...)."""
    return f"results/{source}/armm-inferred-full/{name}"
