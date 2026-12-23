"""Hand a finished run's accepted pairs to the ingestion pipeline, like every other source.

`get_dataset` reads one source's `results.parquet` and returns the pairs the ARMM accepts that
RS-Graph does not already hold. The ingestion pipeline registers one entry per source
(`armm-pmc`, `armm-arxiv`, ...) in its source map.
"""

from __future__ import annotations

import polars as pl

from ... import types
from . import enrich, run_layout, sources

###############################################################################


def get_dataset(
    source_name: str,
    run_name: str = run_layout.FULL_RUN_NAME,
    min_confidence: float = enrich.ARMM_THRESHOLD,
    **kwargs: object,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return the new article-repository pairs one source's run found at `min_confidence`.

    Extra keyword arguments (tokens and keys that other sources need) are ignored. The
    confidence cutoff is a parameter because it is chosen from the annotated labels.
    """
    results = sources.SOURCES[source_name].run_folder(run_name).root / "results.parquet"
    accepted = pl.read_parquet(results).filter(
        (pl.col("status") == "scored")
        & (pl.col("armm_label") == "match")
        & (pl.col("armm_confidence") >= min_confidence)
        & ~pl.col("in_rs_graph")
    )
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=f"armm_{source_name}",
            repo_url=row["repo_url"],
            paper_doi=row["primary_doi"],
            paper_extra_data={
                "alternate_doi": row["alternate_doi"],
                "armm_confidence": row["armm_confidence"],
            },
        )
        for row in accepted.iter_rows(named=True)
    ]
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=[])
