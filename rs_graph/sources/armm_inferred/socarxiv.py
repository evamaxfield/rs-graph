"""SocArXiv: the primary file (PDF or Word) of each preprint from OSF, plus data links.

Submission data links are platform metadata and are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-socarxiv/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline, psyarxiv

###############################################################################

SOURCE_NAME = "socarxiv"
PROVIDER = "socarxiv"
LIMITER = documents.RateLimiter(per_second=1.0)


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the SocArXiv preprints to read."""
    return psyarxiv.list_osf_preprints(
        PROVIDER, documents.RateLimiter(1.0), require_accepted=False
    )


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Download the preprint's primary file, from the file server first."""
    data = documents.download_osf_file(row["primary_file_id"], LIMITER, row["preprint_id"])
    return (
        data
        if data is not None
        else documents.download_osf_file(row["primary_file_id"], LIMITER)
    )


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the submission data links are added either way."""
    paper = (documents.read_pdf_or_docx(data) if data else None) or documents.Paper(text="")
    paper.platform_links = documents.osf_platform_links(
        row.get("data_links") or [], "Submission data link"
    )
    return paper


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return documents.osf_published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-socarxiv",
    article_url="https://osf.io/preprints/socarxiv/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=4,
    published_dois=published_dois,
)
