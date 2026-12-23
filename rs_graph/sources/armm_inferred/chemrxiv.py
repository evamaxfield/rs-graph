"""ChemRxiv: the abstract of each preprint, from Crossref (the PDFs sit behind Cloudflare).

Rows say `text_scope = abstract`, so counts are a floor. Outputs and run scripts live in
research/rs-graph-chemrxiv/.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

###############################################################################

SOURCE_NAME = "chemrxiv"
CROSSREF_URL = "https://api.crossref.org/prefixes/10.26434/works"
CROSSREF_ROWS = 1000
VERSION_SUFFIX_PATTERN = re.compile(r"(?:\.v|-v|/v)(\d+)$")
JATS_TAG_PATTERN = re.compile(r"<[^>]+>")


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Page through the Crossref records under the ChemRxiv prefix; keep each latest version."""
    rows: list[dict[str, Any]] = []
    cursor = "*"
    while True:
        response = documents.http_get(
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


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Return the abstract held in the frame as the document."""
    return row["abstract"].encode() if row.get("abstract") else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the abstract as the paper's text."""
    return documents.Paper(text=data.decode()) if data else None


def _crossref_relation(base_doi: str) -> dict[str, Any]:
    """Return the first Crossref record under this preprint's DOI forms that names a journal."""
    candidates = [
        base_doi,
        *[f"{base_doi}{s}{v}" for s in (".v", "-v", "/v") for v in (1, 2, 3)],
    ]
    record: dict[str, Any] = {}
    for doi in candidates:
        response = documents.http_get(f"https://api.crossref.org/works/{doi}")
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

    def one(row: dict[str, Any]) -> tuple[bool, str | None]:
        ok, data = documents.cached_lookup(
            "crossref_relation",
            row["source_doi"],
            cache / "published_doi" / "crossref_relation",
            lambda: _crossref_relation(row["source_doi"]),
            responses,
        )
        if not ok:
            return False, None
        related = (data.get("relation") or {}).get("is-preprint-of") or []
        return True, documents.clean_doi(related[0].get("id")) if related else None

    return documents.run_lookups(rows, one, 4, "Crossref published DOIs")


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-chemrxiv",
    article_url="https://doi.org/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    text_scope="abstract",
    workers=1,
    published_dois=published_dois,
)
