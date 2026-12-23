"""SocArXiv: the primary file (PDF or Word) of each preprint from OSF, plus data links.

Like PsyArXiv, SocArXiv is hosted on the Open Science Framework (OSF), so this reuses its
preprint listing and OSF helpers. The primary file is downloaded from OSF's file server first,
falling back to osf.io/download, and each submission's `data_links` field is read as well.
Submission data links are platform metadata and are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-socarxiv/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from . import documents, extract, http_fetch, psyarxiv
from .http_fetch import ObjectUrls

###############################################################################

SOURCE_NAME = "socarxiv"
PROVIDER = "socarxiv"
LIMITER = http_fetch.RateLimiter(per_second=1.0)


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the SocArXiv preprints to read."""
    return psyarxiv.list_osf_preprints(
        PROVIDER, http_fetch.RateLimiter(1.0), require_accepted=False
    )


def fetch(row: dict[str, Any], object_urls: ObjectUrls) -> bytes | None:
    """Download the preprint's primary file, from the file server first."""
    data = http_fetch.download_osf_file(row["primary_file_id"], LIMITER, row["preprint_id"])
    if data is not None:
        return data
    return http_fetch.download_osf_file(row["primary_file_id"], LIMITER)


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the submission data links are added either way."""
    paper = (documents.read_pdf_or_docx(data) if data else None) or documents.Paper(text="")
    paper.platform_links = psyarxiv.osf_platform_links(
        row.get("data_links") or [], "Submission data link"
    )
    return paper


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return psyarxiv.osf_published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-socarxiv",
    article_url="https://osf.io/preprints/socarxiv/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=4,
    published_dois=published_dois,
)
