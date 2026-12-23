"""bioRxiv: full-text XML, read from the MECA zips on S3 (requester pays, us-east-1).

Outputs and run scripts live in research/rs-graph-biorxiv/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

###############################################################################

SOURCE_NAME = "biorxiv"
BUCKET = "biorxiv-src-monthly"
S3_PREFIXES = ("Current_Content/", "Back_Content/")


def list_meca_objects(
    bucket: str, prefixes: tuple[str, ...], reader: documents.Reader
) -> pl.DataFrame:
    """List every .meca object (key, size, last modified), one row per DOI-less package."""
    import boto3

    client = boto3.client("s3", region_name="us-east-1")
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
                    "last_modified": o["LastModified"],
                }
                for o in page.get("Contents", [])
                if o["Key"].endswith(".meca")
            )
    return pl.DataFrame(rows).sort("meca_key")


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return one row per MECA package; the article ID and DOI come from the XML when read."""
    objects = list_meca_objects(BUCKET, S3_PREFIXES, documents.Reader())
    return objects.with_columns(
        pl.col("meca_key").alias("article_id"), pl.lit(None, pl.String).alias("source_doi")
    ).drop("last_modified")


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Read the article XML out of the preprint's MECA zip, fetching only that member."""
    return documents.read_meca_xml(reader, BUCKET, row["meca_key"], int(row["meca_bytes"]))


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


API_URL = "https://api.biorxiv.org/details"


def published_dois_for(server: str) -> Any:
    """Return a lookup of the published DOI the bioRxiv-family API records for each preprint."""

    def lookup(
        rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
    ) -> dict[str, str | None]:
        def get(doi: str) -> Any:
            response = documents.thread_session().get(
                f"{API_URL}/{server}/{doi}", timeout=documents.HTTP_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            return response.json()

        def one(row: dict[str, Any]) -> tuple[bool, str | None]:
            doi = row["source_doi"]
            ok, data = documents.cached_lookup(
                f"{server}_api",
                doi,
                cache / "published_doi" / f"{server}_api",
                lambda: get(doi),
                responses,
            )
            if not ok:
                return False, None
            found = [
                r.get("published")
                for r in (data or {}).get("collection") or []
                if r.get("published") not in (None, "", "NA")
            ]
            return True, documents.clean_doi(found[-1]) if found else None

        return documents.run_lookups(rows, one, 4, f"{server} API published DOIs")

    return lookup


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-biorxiv",
    article_url="https://www.biorxiv.org/content/{source_doi}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=32,
    published_dois=published_dois_for(SOURCE_NAME),
)
