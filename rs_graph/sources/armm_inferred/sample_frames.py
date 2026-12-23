"""The 1,000-article sample frames (the experiment behind the full run), rebuilt from the scan
tables the first runs saved.

the pipeline command with `--sample` calls `SAMPLE_FRAMES[name]()` to get a source's sample
instead of listing every article. Each builder follows the sampling rules of the first runs
(seed 20261222), so the same articles come out every time. PMC's old sample cannot be redrawn,
so its frame is the articles in its saved scored table; SocArXiv and ChemRxiv take every linking
article, as their sets are small. Adding a source to the sample means adding a builder here.
"""

from __future__ import annotations

import json

import polars as pl

from . import biorxiv, eartharxiv, medrxiv, osf
from .extract import DATA_ROOT

###############################################################################

SEED = 20261222
SAMPLE_SIZE = 1000


def _read(path: str) -> pl.DataFrame:
    """Read one parquet file by its path under the data root."""
    return pl.read_parquet(DATA_ROOT / path)


def _sample(eligible: pl.DataFrame) -> pl.DataFrame:
    """Draw the sample from the eligible articles, with the fixed seed."""
    return eligible.sample(n=min(SAMPLE_SIZE, len(eligible)), seed=SEED, shuffle=True)


###############################################################################
# The frames


def frame_pmc() -> pl.DataFrame:
    """PMC's old sample cannot be redrawn, so use the articles in its scored table."""
    articles = _read("rs-graph-pmc-github/outputs/pmc-scanned-articles.parquet")
    scored = _read("rs-graph-pmc-github/outputs/pmc-github-pairs-scored.parquet")
    return articles.filter(pl.col("pmcid").is_in(scored["pmcid"].unique().to_list())).select(
        pl.col("pmcid").alias("article_id"), pl.col("doi").alias("source_doi"), "version"
    )


def frame_arxiv() -> pl.DataFrame:
    papers = _read("rs-graph-arxiv/outputs/arxiv-scanned-papers.parquet")
    hits = _read("rs-graph-arxiv/outputs/arxiv-github-hits.parquet")
    ok = hits.filter(pl.col("parse_status") == "ok")
    eligible = papers.filter(pl.col("arxiv_id").is_in(ok["arxiv_id"].implode())).sort(
        "arxiv_id"
    )
    return _sample(eligible).select(
        pl.col("arxiv_id").alias("article_id"),
        ("10.48550/arxiv." + pl.col("arxiv_id")).str.to_lowercase().alias("source_doi"),
        "tar",
    )


def frame_biorxiv() -> pl.DataFrame:
    articles = _read("rs-graph-biorxiv/outputs/ec2-scan/biorxiv-scanned-mecas.parquet")
    hits = _read("rs-graph-biorxiv/outputs/ec2-scan/biorxiv-github-hits.parquet")
    ok = hits.filter(pl.col("parse_status") == "ok")
    eligible = (
        articles.filter(
            pl.col("fetch_ok")
            & pl.col("doi").is_not_null()
            & pl.col("meca_key").is_in(ok["meca_key"].implode())
        )
        .sort("doi", "article_version", "meca_key")
        .unique(subset=["doi"], keep="last", maintain_order=True)
    )
    return _sample(eligible).select(
        pl.col("doi").alias("article_id"),
        pl.col("doi").alias("source_doi"),
        "meca_key",
        "meca_bytes",
    )


def frame_medrxiv() -> pl.DataFrame:
    articles = _read("rs-graph-medrxiv/outputs/medrxiv-scanned-articles.parquet")
    hits = _read("rs-graph-medrxiv/outputs/medrxiv-github-hits.parquet")
    ok = hits.filter(pl.col("parse_status") == "ok")
    eligible = articles.filter(
        pl.col("fetch_ok")
        & pl.col("doi").is_not_null()
        & pl.col("key").is_in(ok["key"].implode())
    ).sort("key")
    sampled = _sample(eligible)
    # The saved scan has no object sizes, so take them from the bucket listing
    sizes = biorxiv.list_meca_objects(medrxiv.BUCKET, biorxiv.S3_PREFIXES).select(
        pl.col("meca_key").alias("key"), "meca_bytes"
    )
    return sampled.join(sizes, on="key", how="left").select(
        pl.col("doi").alias("article_id"),
        pl.col("doi").alias("source_doi"),
        pl.col("key").alias("meca_key"),
        "meca_bytes",
    )


def frame_europepmc() -> pl.DataFrame:
    articles = _read("rs-graph-europepmc/outputs/scanned-articles-all.parquet")
    hits = _read("rs-graph-europepmc/outputs/github-hits-all.parquet")
    ok = hits.filter(pl.col("parse_status") == "ok")
    eligible = articles.filter(
        pl.col("fetch_ok") & pl.col("ppr_id").is_in(ok["ppr_id"].implode())
    ).sort("ppr_id")
    return _sample(eligible).select(
        pl.col("ppr_id").alias("article_id"), pl.col("doi").alias("source_doi")
    )


def _osf_frame(
    listing: pl.DataFrame, ids: list[str], id_column: str, guid: str
) -> pl.DataFrame:
    """Build an OSF source's frame (PsyArXiv, SocArXiv) from its saved listing."""
    return (
        listing.filter(pl.col(id_column).is_in(ids))
        .unique(id_column, keep="first", maintain_order=True)
        .select(
            pl.col(guid).alias("article_id"),
            pl.col("preprint_doi")
            .str.replace(osf.VERSION_SUFFIX_PATTERN.pattern, "")
            .alias("source_doi"),
            "preprint_id",
            "primary_file_id",
            "data_links",
        )
    )


def frame_psyarxiv() -> pl.DataFrame:
    articles = _read("rs-graph-psyarxiv/outputs/psyarxiv-scanned-articles.parquet")
    hits = _read("rs-graph-psyarxiv/outputs/psyarxiv-github-hits-parsed.parquet")
    ok = hits.filter(pl.col("parse_status") == "ok")
    eligible = articles.filter(pl.col("preprint_id").is_in(ok["preprint_id"].implode())).sort(
        "preprint_id"
    )
    ids = _sample(eligible)["preprint_id"].to_list()
    return _osf_frame(
        _read("rs-graph-psyarxiv/outputs/psyarxiv-metadata.parquet"), ids, "preprint_id", "guid"
    )


def frame_socarxiv() -> pl.DataFrame:
    sampled = _read("rs-graph-socarxiv/outputs/socarxiv-github-pairs-sampled.parquet")
    listing = _read("rs-graph-socarxiv/outputs/socarxiv-listing.parquet")
    return _osf_frame(
        listing, sampled["preprint_id"].unique().to_list(), "preprint_id", "preprint_guid"
    )


def frame_chemrxiv() -> pl.DataFrame:
    hits = _read("rs-graph-chemrxiv/outputs/chemrxiv-github-hits.parquet")
    latest = _read("rs-graph-chemrxiv/outputs/chemrxiv-preprints-latest.parquet")
    linking = hits.filter(pl.col("parse_status") == "ok")["doi"].unique()
    return latest.filter(pl.col("doi").is_in(linking.implode())).select(
        pl.col("base_doi").alias("article_id"),
        pl.col("base_doi").alias("source_doi"),
        "abstract",
    )


def frame_eartharxiv() -> pl.DataFrame:
    scanned = _read("rs-graph-eartharxiv/outputs/eartharxiv-scanned-preprints.parquet")
    linking = scanned.filter(pl.col("n_github_hits") > 0)
    path = DATA_ROOT / "rs-graph-eartharxiv/cache/api_preprints.json"
    records = {int(r["pk"]): r for r in json.loads(path.read_text())}
    # The scan table's DOI replaces the one in the API record
    rows = [
        {**eartharxiv.article_row(records[pk]), "source_doi": doi}
        for pk, doi in zip(linking["preprint_pk"], linking["preprint_doi"], strict=True)
    ]
    return pl.DataFrame(rows)


# How to rebuild each source's sample frame from its saved scan tables
SAMPLE_FRAMES = {
    "pmc": frame_pmc,
    "arxiv": frame_arxiv,
    "biorxiv": frame_biorxiv,
    "medrxiv": frame_medrxiv,
    "europepmc": frame_europepmc,
    "psyarxiv": frame_psyarxiv,
    "socarxiv": frame_socarxiv,
    "chemrxiv": frame_chemrxiv,
    "eartharxiv": frame_eartharxiv,
}
