"""Europe PMC: full-text XML of preprints only Europe PMC holds (SRC:PPR), from its REST API.

Europe PMC's REST API lists preprints (`SRC:PPR`) with full text and serves each one's JATS XML.
Preprints that have a PMCID are the `pmc` source instead. The published DOI comes from the
"Preprint of" comment-correction link on the preprint record, which names the published
article's record. Outputs and run scripts live in research/rs-graph-europepmc/.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .api_cache import LookupResult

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
        response = http_fetch.get_with_retries(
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


def fetch(row: dict[str, Any]) -> bytes | None:
    """Fetch one preprint's full-text XML."""
    response = http_fetch.get_with_retries(f"{REST_BASE_URL}/{row['article_id']}/fullTextXML")
    return response.content if response is not None and response.content.strip() else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


def _core_record(query: str) -> dict[str, Any]:
    """Return the first "core" record Europe PMC finds for a search query (empty if none)."""
    response = http_fetch.get_with_retries(
        f"{REST_BASE_URL}/search",
        {"query": query, "format": "json", "resultType": "core", "pageSize": 1},
        not_public_statuses=(),
    )
    assert response is not None
    results = (response.json().get("resultList") or {}).get("result", [])
    return results[0] if results else {}


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Follow each preprint's "Preprint of" link to the published record and read its DOI.

    A "Preprint of" comment correction is Europe PMC's record that this preprint was
    published as another article, given as that article's source (such as MED or PMC) and ID.
    """
    folder = cache / "published_doi"

    def lookup_published_doi(row: dict[str, Any]) -> LookupResult:
        ok, preprint = api_cache.cached_api_call(
            "europepmc_preprint",
            row["article_id"],
            folder / "europepmc_preprint",
            lambda: _core_record(f"EXT_ID:{row['article_id']} AND SRC:PPR"),
            responses,
        )
        if not ok:
            return LookupResult(False)
        corrections = (preprint.get("commentCorrectionList") or {}).get("commentCorrection", [])
        targets = [c for c in corrections if c.get("type") == "Preprint of" and c.get("id")]
        if not targets:
            return LookupResult(True)
        key = f"{targets[0].get('source')}:{targets[0].get('id')}"
        ok, published = api_cache.cached_api_call(
            "europepmc_published",
            key,
            folder / "europepmc_published",
            lambda: _core_record(f"EXT_ID:{targets[0]['id']} AND SRC:{targets[0]['source']}"),
            responses,
        )
        return LookupResult(ok, documents.clean_doi(published.get("doi")) if ok else None)

    return api_cache.run_lookups(rows, lookup_published_doi, 8, "Europe PMC published DOIs")


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-europepmc",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
    published_dois=published_dois,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
