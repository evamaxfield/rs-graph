"""Where a run keeps its files on the Mac, and how its work is split into chunks.

A **chunk** is a fixed slice of a stage's work, written to disk as one set of files the moment
it finishes. It is the unit of restart: after a disconnect, a rerun lists the finished chunks
and
does only the rest. Two rules make that safe:
- Every file is written to `<name>.parquet.tmp` and then renamed, which is atomic on one disk,
  so a file is either complete or missing, never half-written.
- A chunk with several tables writes them in a fixed order, and the **last table is the done
  marker**: a chunk counts as finished only when that file exists. A crash between two tables
  leaves an unfinished chunk, which the rerun simply redoes.

Chunk names come from the frame (`chunk-0007` is always the same slice), so rewriting a chunk is
harmless. `RunFolder.remove_unfinished_files` deletes any `.tmp` files a crash left behind.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from . import api_cache

###############################################################################

# The folder under each source's `outputs/` that a run writes to
FULL_RUN_NAME = "armm-inferred-full"
SAMPLE_RUN_NAME = "armm-inferred-sample"

# The tables a run writes, one folder each (see README.md for what they hold)
FETCH = "fetch"
LINKS = "links"
ARTICLES_WITH_LINKS = "articles-with-links"
PAIRS = "pairs"
API_RESPONSES = "api-responses"
ARMM_INPUTS = "armm-inputs"
ARMM_SCORES = "armm-scores"

# The tables of each chunked stage, in the order they are written; the last one is the marker
FETCH_STAGE_TABLES = (LINKS, ARTICLES_WITH_LINKS, FETCH)
LOOKUP_STAGE_TABLES = (API_RESPONSES, ARMM_INPUTS, PAIRS)
SCORE_STAGE_TABLES = (ARMM_SCORES,)

TEMPORARY_SUFFIX = ".tmp"

###############################################################################


def chunk_name(index: int) -> str:
    """Return a chunk's name: `chunk-0007`."""
    return f"chunk-{index:04d}"


def split_into_chunks(frame: pl.DataFrame, chunk_size: int) -> dict[str, pl.DataFrame]:
    """Split a frame into chunks of `chunk_size` rows (the last may be shorter), by name."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    return {
        chunk_name(index): frame.slice(start, chunk_size)
        for index, start in enumerate(range(0, len(frame), chunk_size))
    }


@dataclass(frozen=True)
class RunFolder:
    """One source's run folder: `.../outputs/<run name>/<table>/<chunk>.parquet`."""

    root: Path

    def path(self, table: str, chunk: str) -> Path:
        """Return where one chunk of one table lives."""
        return self.root / table / f"{chunk}.parquet"

    def finished_chunks(self, tables: tuple[str, ...]) -> set[str]:
        """Return the chunks whose marker (the stage's last table) file exists."""
        marker_folder = self.root / tables[-1]
        if not marker_folder.exists():
            return set()
        return {path.stem for path in marker_folder.glob("*.parquet")}

    def write_chunk(
        self, tables: tuple[str, ...], chunk: str, contents: dict[str, pl.DataFrame]
    ) -> None:
        """Write a chunk's tables in the stage's order, so the marker table lands last."""
        for table in tables:
            self.write_table(table, chunk, contents[table])

    def write_table(self, table: str, chunk: str, frame: pl.DataFrame) -> None:
        """Write one table atomically (to a `.tmp` file, then renamed)."""
        buffer = io.BytesIO()
        frame.write_parquet(buffer)
        api_cache.write_atomic(self.path(table, chunk), buffer.getvalue())

    def read_table(self, table: str) -> pl.DataFrame:
        """Return every finished chunk of a table stacked in chunk order (empty if none)."""
        frames = [pl.read_parquet(p) for p in sorted((self.root / table).glob("*.parquet"))]
        # A chunk with nothing to report (no pairs, say) is a table with no columns; skip it
        frames = [frame for frame in frames if frame.width]
        return pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()

    def remove_unfinished_files(self) -> int:
        """Delete the `.tmp` files a crash left behind; return how many there were."""
        leftovers = list(self.root.rglob(f"*{TEMPORARY_SUFFIX}")) if self.root.exists() else []
        for path in leftovers:
            path.unlink()
        return len(leftovers)
