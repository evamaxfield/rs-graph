"""PsyArXiv: the primary file (PDF or Word) of each preprint, from OSF, plus OSF's data links.

PsyArXiv is hosted on the Open Science Framework (OSF); the listing, download and lookup code is
shared with SocArXiv in `osf.py`. The primary file is downloaded within OSF's rate limit and
read as a PDF or Word file, and each preprint's `data_links` field is read as well. The
published DOI is the `doi` attribute of the OSF preprint record. OSF data links are platform
metadata and are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-psyarxiv/.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, extract, osf

###############################################################################

SOURCE_NAME = "psyarxiv"


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the PsyArXiv preprints to read."""
    return osf.list_preprints(SOURCE_NAME, require_accepted=True)


def fetch(row: dict[str, Any]) -> bytes | None:
    """Download the preprint's primary file."""
    return osf.download_file(row["primary_file_id"])


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the OSF data links are added either way."""
    return osf.read_primary_file(data, row.get("data_links") or [], "OSF data link")


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return osf.published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-psyarxiv",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=12,
    published_dois=published_dois,
    # OSF allows about one download a second, so a chunk is about 17 minutes
    chunk_size=1000,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
