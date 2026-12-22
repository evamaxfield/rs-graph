"""PubMed Central: open-access article XML from the public S3 bucket.

Outputs and run scripts live in research/rs-graph-pmc-github/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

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


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Fetch one article's XML from the public bucket."""
    version = row["version"]
    response = documents.http_get(f"{S3_BASE_URL}/{version}/{version}.xml")
    return response.content if response is not None else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-pmc-github",
    article_url="https://pmc.ncbi.nlm.nih.gov/articles/{article_id}/",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
)
