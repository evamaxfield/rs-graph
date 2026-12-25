"""PubMed Central: open-access article XML from the public S3 bucket.

Articles come from PMC's `pmc-oa-opendata` bucket (public over plain HTTPS), listed from a saved
inventory of versions. The full-text JATS XML is read for GitHub links. The published DOI of a
preprint record comes from its `related-article` link (a DOI directly, or a PMCID or PubMed ID
resolved through NCBI's ID converter); the link is read from the XML while the paper is read, so
the lookup needs no second download. Outputs and run scripts live in
research/rs-graph-pmc-github/.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .api_cache import LookupResult

###############################################################################

SOURCE_NAME = "pmc"
S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
OPENALEX_PMID_URL = "https://api.openalex.org/works/pmid:{pmid}"
# NCBI asks for at most about three requests a second
IDCONV_LIMITER = http_fetch.RateLimiter(per_second=2.5)


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return the highest version of each PMC ID in the inventory (cache/all_versions.txt)."""
    latest: dict[str, int] = {}
    with open(cache_dir / "all_versions.txt") as f:
        for line in f:
            pmcid, _, version = line.strip().rpartition(".")
            if pmcid and version.isdigit() and int(version) > latest.get(pmcid, -1):
                latest[pmcid] = int(version)
    rows = [
        {"article_id": pmcid, "source_doi": None, "version": f"{pmcid}.{version}"}
        for pmcid, version in sorted(latest.items())
    ]
    return pl.DataFrame(
        rows, schema={"article_id": pl.String, "source_doi": pl.String, "version": pl.String}
    )


def fetch(row: dict[str, Any]) -> bytes | None:
    """Fetch one article's XML from the public bucket."""
    version = row["version"]
    response = http_fetch.get_with_retries(f"{S3_BASE_URL}/{version}/{version}.xml")
    return response.content if response is not None else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


def _convert_id(kind: str, value: str) -> dict[str, Any]:
    """Resolve a PMCID or PubMed ID to a DOI with NCBI's ID converter, then OpenAlex."""
    IDCONV_LIMITER.wait()
    response = http_fetch.get_with_retries(
        IDCONV_URL,
        {"ids": value, "idtype": "pmcid" if kind == "pmc" else "pmid", "format": "json"},
        not_public_statuses=(),
    )
    assert response is not None
    records = response.json().get("records", [])
    converted: dict[str, Any] = {"idconv": records}
    if not any(r.get("doi") for r in records) and kind == "pubmed":
        work = http_fetch.get_with_retries(OPENALEX_PMID_URL.format(pmid=value))
        converted["openalex_doi"] = work.json().get("doi") if work is not None else None
    return converted


def _published_article_refs(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the "published as" links read from the paper's XML when it was fetched.

    Raises ValueError when the fetch failed, so "no link recorded" is never confused with
    "the paper could not be read" (which must not be cached as "no published DOI").
    """
    if row.get("fetch_ok") is False or "published_article_refs" not in row:
        raise ValueError(
            "the paper's XML was not read, so its published-article link is unknown"
        )
    return [(kind, value) for kind, value in json.loads(row["published_article_refs"] or "[]")]


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Follow the published-article link of each PMC preprint record to its DOI."""

    def lookup_published_doi(row: dict[str, Any]) -> LookupResult:
        ok, related = api_cache.cached_api_call(
            "pmc_related_article",
            row["article_id"],
            cache / "published_doi" / "pmc_related_article",
            lambda: {"refs": _published_article_refs(row)},
            responses,
        )
        if not ok:
            return LookupResult(False)
        dois: list[str | None] = []
        for kind, value in related["refs"]:
            if kind == "doi":
                dois.append(documents.clean_doi(value))
                continue
            if kind not in ("pmc", "pubmed"):
                continue
            ok, converted = api_cache.cached_api_call(
                f"pmc_idconv_{kind}",
                value,
                cache / "published_doi" / f"pmc_idconv_{kind}",
                lambda kind=kind, value=value: _convert_id(kind, value),
                responses,
            )
            if not ok:
                return LookupResult(False)
            found = [r.get("doi") for r in converted["idconv"] if r.get("doi")]
            dois.append(documents.clean_doi((found or [converted.get("openalex_doi")])[0]))
        return LookupResult(True, next((d for d in dois if d), None))

    return api_cache.run_lookups(rows, lookup_published_doi, 2, "PMC published DOIs")


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-pmc-github",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
    published_dois=published_dois,
    # About 2,000 articles per chunk: small enough to redo cheaply, large enough to be efficient
    chunk_size=2000,
    reads_from_s3=True,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
