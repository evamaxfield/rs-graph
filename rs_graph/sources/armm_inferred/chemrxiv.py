"""ChemRxiv: the abstract of each preprint, from Crossref (the PDFs sit behind Cloudflare).

ChemRxiv's PDFs sit behind Cloudflare, so only abstracts are read: the link counts are a
floor. The list of preprints and the abstracts come
from Crossref's records under the ChemRxiv DOI prefix, and the published DOI is Crossref's
`is-preprint-of` relation. Outputs and run scripts live in
research/rs-graph-chemrxiv/.
"""

from __future__ import annotations

import functools
import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .api_cache import LookupResult

###############################################################################

SOURCE_NAME = "chemrxiv"
CROSSREF_URL = "https://api.crossref.org/prefixes/10.26434/works"
CROSSREF_ROWS = 1000
VERSION_SUFFIX_PATTERN = re.compile(r"(?:\.v|-v|/v)(\d+)$")
JATS_TAG_PATTERN = re.compile(r"<[^>]+>")
# Crossref asks polite clients for well under 50 requests a second
CROSSREF_LIMITER = http_fetch.RateLimiter(per_second=10)


def strip_version_suffix(doi: str) -> str:
    """Return a ChemRxiv DOI without its version, which is written `.v2`, `-v2` or `/v2`."""
    return VERSION_SUFFIX_PATTERN.sub("", doi)


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Page through the Crossref records under the ChemRxiv prefix; keep each latest version."""
    rows: list[dict[str, Any]] = []
    cursor = "*"
    while True:
        response = http_fetch.get_with_retries(
            CROSSREF_URL,
            {"rows": CROSSREF_ROWS, "select": "DOI,abstract", "cursor": cursor},
        )
        assert response is not None
        message = response.json()["message"]
        items = message.get("items") or []
        if not items:
            break
        for item in items:
            doi = item["DOI"].lower()
            match = VERSION_SUFFIX_PATTERN.search(doi)
            abstract = " ".join(JATS_TAG_PATTERN.sub(" ", item.get("abstract") or "").split())
            rows.append(
                {
                    "article_id": doi[: match.start()] if match else doi,
                    "version": int(match.group(1)) if match else 0,
                    "abstract": abstract or None,
                }
            )
        cursor = message["next-cursor"]
        time.sleep(1)
    return (
        pl.DataFrame(rows)
        .sort("article_id", "version")
        .group_by("article_id", maintain_order=True)
        .agg(pl.col("abstract").drop_nulls().last())
        .with_columns(pl.col("article_id").alias("source_doi"))
    )


def fetch(row: dict[str, Any]) -> bytes | None:
    """Return the abstract held in the frame as the document."""
    return row["abstract"].encode() if row.get("abstract") else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the abstract as the paper's text."""
    return documents.Paper(text=data.decode()) if data else None


def _crossref_relation(base_doi: str) -> dict[str, Any]:
    """Return the first Crossref record under this preprint's DOI forms that names a journal.

    Crossref files the relation under one of the preprint's versioned DOIs, and the spelling
    varies, so the bare DOI and nine versioned spellings (v1 to v3 with `.`, `-` or `/`) are
    tried.
    """
    candidates = [
        base_doi,
        *[f"{base_doi}{s}{v}" for s in (".v", "-v", "/v") for v in (1, 2, 3)],
    ]
    record: dict[str, Any] = {}
    for doi in candidates:
        response = http_fetch.get_with_retries(
            f"https://api.crossref.org/works/{doi}", limiter=CROSSREF_LIMITER
        )
        if response is None:
            continue
        message = response.json()["message"]
        record = {"doi": message.get("DOI"), "relation": message.get("relation") or {}}
        if record["relation"].get("is-preprint-of"):
            break
    return record


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Read the `is-preprint-of` relation Crossref records for each preprint."""

    def lookup_published_doi(row: dict[str, Any]) -> LookupResult:
        ok, data = api_cache.cached_api_call(
            "crossref_relation",
            row["source_doi"],
            cache / "published_doi" / "crossref_relation",
            lambda: _crossref_relation(row["source_doi"]),
            responses,
        )
        if not ok:
            return LookupResult(False)
        related = (data.get("relation") or {}).get("is-preprint-of") or []
        return LookupResult(
            True, documents.clean_doi(related[0].get("id")) if related else None
        )

    return api_cache.run_lookups(rows, lookup_published_doi, 4, "Crossref published DOIs")


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-chemrxiv",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=1,
    published_dois=published_dois,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
