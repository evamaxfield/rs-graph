"""PsyArXiv: the primary file (PDF or Word) of each preprint, from OSF, plus OSF's data links.

OSF data links are platform metadata and are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-psyarxiv/.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

###############################################################################

SOURCE_NAME = "psyarxiv"
PROVIDER = "psyarxiv"
OSF_API = "https://api.osf.io/v2/preprints/"
PAGE_SIZE = 100
LIST_FIELDS = (
    "title,description,doi,data_links,has_data_links,version,is_latest_version,"
    "date_published,date_withdrawn,reviews_state,primary_file"
)
# osf.io/download answered 429 after ~100 requests a minute, so stay under that
LIMITER = documents.RateLimiter(per_second=1 / 0.75)


def list_osf_preprints(
    provider: str, limiter: documents.RateLimiter, require_accepted: bool
) -> pl.DataFrame:
    """List an OSF provider's latest, non-withdrawn preprints that have a primary file."""
    params = {
        "filter[provider]": provider,
        "page[size]": PAGE_SIZE,
        "fields[preprints]": LIST_FIELDS,
    }
    first = documents.osf_get_json(OSF_API, limiter, {**params, "page": 1})
    n_pages = -(-int(first["links"]["meta"]["total"]) // PAGE_SIZE)
    pages = [first] + [
        documents.osf_get_json(OSF_API, limiter, {**params, "page": page})
        for page in range(2, n_pages + 1)
    ]
    rows: dict[str, dict[str, Any]] = {}
    for record in (r for page in pages for r in page.get("data", [])):
        attrs = record.get("attributes", {})
        primary = (
            record.get("relationships", {}).get("primary_file", {}).get("data") or {}
        ).get("id")
        if (
            attrs.get("is_latest_version") is False
            or attrs.get("date_withdrawn")
            or not primary
            or (require_accepted and attrs.get("reviews_state") != "accepted")
        ):
            continue
        guid = record["id"].split("_v")[0]
        preprint_doi = documents.clean_doi(record.get("links", {}).get("preprint_doi"))
        rows[guid] = {
            "article_id": guid,
            "source_doi": re.sub(r"_v\d+$", "", preprint_doi) if preprint_doi else None,
            "preprint_id": record["id"],
            "primary_file_id": primary,
            "data_links": [str(x) for x in attrs.get("data_links") or []],
        }
    return pl.DataFrame(list(rows.values()))


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the PsyArXiv preprints to read."""
    return list_osf_preprints(PROVIDER, documents.RateLimiter(10), require_accepted=True)


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Download the preprint's primary file."""
    return documents.download_osf_file(row["primary_file_id"], LIMITER)


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the OSF data links are added either way."""
    paper = (documents.read_pdf_or_docx(data) if data else None) or documents.Paper(text="")
    paper.platform_links = documents.osf_platform_links(
        row.get("data_links") or [], "OSF data link"
    )
    return paper


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return documents.osf_published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-psyarxiv",
    article_url="https://osf.io/preprints/psyarxiv/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=12,
    published_dois=published_dois,
)
