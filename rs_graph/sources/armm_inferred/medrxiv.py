"""medRxiv: full-text XML, read from the MECA zips on S3 (requester pays, us-east-1).

Outputs and run scripts live in research/rs-graph-medrxiv/.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from . import biorxiv, documents, pipeline

###############################################################################

SOURCE_NAME = "medrxiv"
BUCKET = "medrxiv-src-monthly"


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return one row per MECA package; the article ID and DOI come from the XML when read."""
    objects = biorxiv.list_meca_objects(BUCKET, biorxiv.S3_PREFIXES, documents.Reader())
    return objects.with_columns(
        pl.col("meca_key").alias("article_id"), pl.lit(None, pl.String).alias("source_doi")
    ).drop("last_modified")


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-medrxiv",
    article_url="https://www.medrxiv.org/content/{source_doi}",
    list_articles=list_articles,
    fetch=lambda row, reader: documents.read_meca_xml(
        reader, BUCKET, row["meca_key"], int(row["meca_bytes"])
    ),
    read=biorxiv.read,
    workers=32,
    published_dois=biorxiv.published_dois_for(SOURCE_NAME),
)
