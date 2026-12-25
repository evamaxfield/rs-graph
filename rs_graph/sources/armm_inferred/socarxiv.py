"""SocArXiv: the primary file (PDF or Word) of each preprint from OSF, plus data links.

Like PsyArXiv, SocArXiv is hosted on the Open Science Framework (OSF), so the listing, download
and lookup code is shared in `osf.py`. The primary file is downloaded from OSF's file server
first, falling back to osf.io/download, and each submission's `data_links` field is read as
well. Submission data links are platform metadata and are marked
`link_origin = platform_metadata`. Outputs and run scripts live in research/rs-graph-socarxiv/.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, extract, osf

###############################################################################

SOURCE_NAME = "socarxiv"


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the SocArXiv preprints to read."""
    return osf.list_preprints(SOURCE_NAME, require_accepted=False)


def fetch(row: dict[str, Any]) -> bytes | None:
    """Download the preprint's primary file, from the file server first."""
    data = osf.download_file(row["primary_file_id"], row["preprint_id"])
    return data if data is not None else osf.download_file(row["primary_file_id"])


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the submission data links are added either way."""
    return osf.read_primary_file(data, row.get("data_links") or [], "Submission data link")


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return osf.published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-socarxiv",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=4,
    published_dois=published_dois,
    chunk_size=1000,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
