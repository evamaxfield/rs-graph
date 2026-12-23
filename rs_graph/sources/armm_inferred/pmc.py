"""PubMed Central: open-access article XML from the public S3 bucket.

Articles come from PMC's `pmc-oa-opendata` bucket (public over plain HTTPS), listed from a saved
inventory of versions. The full-text JATS XML is read for GitHub links. The published DOI of a
preprint record comes from its `related-article` link (a DOI directly, or a PMCID or PubMed ID
resolved through NCBI's ID converter). Outputs and run scripts live in
research/rs-graph-pmc-github/.
"""

from __future__ import annotations

import gzip
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .api_cache import LookupResult
from .http_fetch import ObjectUrls

###############################################################################

SOURCE_NAME = "pmc"
S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"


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


def fetch(row: dict[str, Any], object_urls: ObjectUrls) -> bytes | None:
    """Fetch one article's XML from the public bucket."""
    version = row["version"]
    response = http_fetch.get_with_retries(f"{S3_BASE_URL}/{version}/{version}.xml")
    return response.content if response is not None else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"


def _xml_for(row: dict[str, Any], cache: Path) -> bytes | None:
    path = cache.parent / "xml" / f"{row['version']}.xml.gz"
    if path.exists():
        return gzip.decompress(path.read_bytes())
    return fetch(row, {})


def _convert_id(kind: str, value: str) -> dict[str, Any]:
    """Resolve a PMCID or PubMed ID to a DOI with NCBI's ID converter, then OpenAlex."""
    session = http_fetch.thread_session()
    response = session.get(
        IDCONV_URL,
        params={"ids": value, "idtype": "pmcid" if kind == "pmc" else "pmid", "format": "json"},
        timeout=http_fetch.HTTP_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    # NCBI asks for at most about three requests a second
    time.sleep(0.4)
    records = response.json().get("records", [])
    out: dict[str, Any] = {"idconv": records}
    if not any(r.get("doi") for r in records) and kind == "pubmed":
        work = session.get(
            f"https://api.openalex.org/works/pmid:{value}",
            timeout=http_fetch.HTTP_TIMEOUT_SECONDS,
        )
        out["openalex_doi"] = work.json().get("doi") if work.status_code == 200 else None
    return out


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Follow the published-article link of each PMC preprint record to its DOI."""

    def lookup_published_doi(row: dict[str, Any]) -> LookupResult:
        xml = _xml_for(row, cache)
        refs = documents.jats_published_article_refs(xml) if xml else []
        api_cache.cached_api_call(
            "pmc_related_article",
            row["article_id"],
            cache / "published_doi" / "pmc_related_article",
            lambda: {"refs": refs},
            responses,
        )
        dois: list[str | None] = []
        for kind, value in refs:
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
    article_url="https://pmc.ncbi.nlm.nih.gov/articles/{article_id}/",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
    published_dois=published_dois,
)
