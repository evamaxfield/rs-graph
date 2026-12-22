"""Europe PMC: full-text XML of preprints only Europe PMC holds (SRC:PPR), from its REST API.

PMCID articles are the pmc source. Outputs and run scripts live in research/rs-graph-europepmc/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

###############################################################################

SOURCE_NAME = "europepmc"
REST_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PREPRINT_QUERY = "SRC:PPR AND HAS_FT:Y"
SEARCH_PAGE_SIZE = 1000


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List every Europe PMC preprint that has full text."""
    rows: list[dict[str, Any]] = []
    cursor = "*"
    while True:
        response = documents.http_get(
            f"{REST_BASE_URL}/search",
            {
                "query": PREPRINT_QUERY,
                "format": "json",
                "pageSize": SEARCH_PAGE_SIZE,
                "resultType": "core",
                "cursorMark": cursor,
            },
        )
        data = response.json() if response is not None else {}
        results = (data.get("resultList") or {}).get("result", [])
        rows.extend(
            {"article_id": r.get("id"), "source_doi": documents.clean_doi(r.get("doi"))}
            for r in results
        )
        next_cursor = data.get("nextCursorMark")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return pl.DataFrame(rows, schema={"article_id": pl.String, "source_doi": pl.String}).unique(
        "article_id", maintain_order=True
    )


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Fetch one preprint's full-text XML."""
    response = documents.http_get(f"{REST_BASE_URL}/{row['article_id']}/fullTextXML")
    return response.content if response is not None and response.content.strip() else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-europepmc",
    article_url="https://europepmc.org/article/PPR/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
)
