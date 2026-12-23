"""The registry of the nine sources, by name, and the one function that reads a chunk of a
source's articles (the work that runs on Coiled workers). Add a new source here.

A source is a module with a `SOURCE` (see `extract.Source`). Registering it here makes it
available to the pipeline command, which looks sources up by name.
"""

from __future__ import annotations

import polars as pl

from . import (
    arxiv,
    biorxiv,
    chemrxiv,
    eartharxiv,
    europepmc,
    extract,
    medrxiv,
    pmc,
    psyarxiv,
    run_layout,
    socarxiv,
)
from .extract import Source

###############################################################################

SOURCES: dict[str, Source] = {
    source.name: source
    for source in (
        pmc.SOURCE,
        arxiv.SOURCE,
        biorxiv.SOURCE,
        medrxiv.SOURCE,
        europepmc.SOURCE,
        psyarxiv.SOURCE,
        socarxiv.SOURCE,
        chemrxiv.SOURCE,
        eartharxiv.SOURCE,
    )
}


def fetch_chunk(source_name: str, chunk: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Read one chunk of a source's articles; return its tables, named as in `run_layout`.

    This is the task the pipeline sends to Coiled workers. It takes the source by name because
    workers import the registry themselves, and it returns dataframes so the Mac can write the
    chunk to disk the moment it arrives.
    """
    links_df, fetch_df, articles_with_links = extract.extract_links(SOURCES[source_name], chunk)
    return {
        run_layout.LINKS: links_df,
        run_layout.ARTICLES_WITH_LINKS: articles_with_links,
        run_layout.FETCH: fetch_df,
    }
