"""bioRxiv: full-text XML, read from the MECA zips on S3 (requester pays, us-east-1).

Each preprint version is a MECA zip (the package bioRxiv keeps per submission). The zip's
directory and the one article XML are read with ranged GETs, so a whole package is never
downloaded. The published DOI comes from the bioRxiv details API. medRxiv is the same service
with another bucket and API server, so `meca_source` builds both. Outputs and run scripts live
in research/rs-graph-biorxiv/.

A package's key does not hold the preprint's DOI, which is only known once the XML is read. So
`list_articles` gives one row per package with its last-modified time, and the extraction keeps
the newest package per DOI (see `extract.keep_latest_version`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .api_cache import LookupResult

###############################################################################

SOURCE_NAME = "biorxiv"
BUCKET = "biorxiv-src-monthly"
S3_PREFIXES = ("Current_Content/", "Back_Content/")
API_URL = "https://api.biorxiv.org/details"
# Published-DOI lookups in flight at once
LOOKUP_THREADS = 12


def list_meca_objects(bucket: str, prefixes: tuple[str, ...]) -> pl.DataFrame:
    """List every .meca object in a bioRxiv-family bucket (key, size, last modified)."""
    client = http_fetch.s3_client()
    rows: list[dict[str, Any]] = []
    for prefix in prefixes:
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix, RequestPayer="requester"
        )
        for page in pages:
            rows.extend(
                {
                    "meca_key": o["Key"],
                    "meca_bytes": o["Size"],
                    "last_modified": o["LastModified"].replace(tzinfo=None),
                }
                for o in page.get("Contents", [])
                if o["Key"].endswith(".meca")
            )
    return pl.DataFrame(rows).sort("meca_key")


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


def published_dois_for(
    server: str,
) -> Callable[[list[dict[str, Any]], Path, list[dict[str, Any]]], dict[str, str | None]]:
    """Return a lookup of the published DOI the bioRxiv-family API records for each preprint."""

    def lookup(
        rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
    ) -> dict[str, str | None]:
        def get_details(doi: str) -> Any:
            response = http_fetch.get_with_retries(f"{API_URL}/{server}/{doi}")
            assert response is not None
            return response.json()

        def lookup_published_doi(row: dict[str, Any]) -> LookupResult:
            doi = row["source_doi"]
            ok, data = api_cache.cached_api_call(
                f"{server}_api",
                doi,
                cache / "published_doi" / f"{server}_api",
                lambda: get_details(doi),
                responses,
            )
            if not ok:
                return LookupResult(False)
            # The details record lists every version; the last one with a journal DOI wins
            found = [
                r.get("published")
                for r in (data or {}).get("collection") or []
                if r.get("published") not in (None, "", "NA")
            ]
            return LookupResult(True, documents.clean_doi(found[-1]) if found else None)

        # The API answers slowly (often 5-10 s) but handles many requests at once
        return api_cache.run_lookups(
            rows, lookup_published_doi, LOOKUP_THREADS, f"{server} API published DOIs"
        )

    return lookup


def meca_source(name: str, bucket: str) -> extract.Source:
    """Build the source for one bioRxiv-family server (bioRxiv or medRxiv)."""

    def list_articles(cache_dir: Path) -> pl.DataFrame:
        """Return one row per MECA package; the DOI is read from the XML later."""
        return list_meca_objects(bucket, S3_PREFIXES).with_columns(
            pl.col("meca_key").alias("article_id"), pl.lit(None, pl.String).alias("source_doi")
        )

    def fetch(row: dict[str, Any]) -> bytes | None:
        """Read the article XML out of the preprint's MECA zip, fetching only that member."""
        with http_fetch.open_s3_object(
            bucket, row["meca_key"], int(row["meca_bytes"])
        ) as zip_file:
            return documents.read_meca_xml(zip_file)

    return extract.Source(
        name=name,
        data_folder=f"rs-graph-{name}",
        list_articles=list_articles,
        fetch=fetch,
        read=read,
        workers=32,
        published_dois=published_dois_for(name),
        chunk_size=1000,
        reads_from_s3=True,
    )


SOURCE = meca_source(SOURCE_NAME, BUCKET)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
