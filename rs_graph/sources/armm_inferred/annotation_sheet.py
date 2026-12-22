"""The blind annotation sheet: 50 matched pairs per source just below the ARMM threshold.

Pairs come from results rows with `status == "scored"`, `armm_label == "match"` and
confidence in [0.95, 0.9994). The draw takes 17 from [0.95, 0.99), 17 from [0.99, 0.999) and 16
from [0.999, 0.9994), with seed 20261222 over rows sorted by (article_id, repo_identifier). A
short sub-band is taken whole, with no top-up. Rows are then shuffled once, so the sheet holds
no band hint.

Sheet columns, the same in every source's sheet and in the combined sheet:
`example_id, source, primary_doi, alternate_doi, doi_url, article_url, title, year, repo_url,
original_link_url, link_context, label, notes`.
- `example_id` is `<source>-` plus the first 10 hex characters of
  `sha1("<source>|<article_id>|<repo_identifier>")`: unique, deterministic, and the same on
  every rerun and in every sheet, so annotation tools can key several annotators' labels on it.
- `original_link_url` and `link_context` are the pair's first raw link and its context, with
  whitespace collapsed and cut to 300 characters.
- `label` and `notes` are empty.

Key columns: `example_id, source, sub_band, armm_confidence, article_id, repo_identifier`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from . import pipeline

###############################################################################

SEED = pipeline.DEFAULT_SEED
# (name, low, high, rows): each draws `rows` rows from confidence in [low, high)
SUB_BANDS = [
    ("0.95-0.99", 0.95, 0.99, 17),
    ("0.99-0.999", 0.99, 0.999, 17),
    ("0.999-0.9994", 0.999, pipeline.ARMM_THRESHOLD, 16),
]
FORWARD_SOURCES = ("pmc", "arxiv", "biorxiv", "medrxiv", "psyarxiv", "europepmc")
SHEET_CONTEXT_CHARS = 300
SHEET_COLUMNS = [
    "example_id",
    "source",
    "primary_doi",
    "alternate_doi",
    "doi_url",
    "article_url",
    "title",
    "year",
    "repo_url",
    "original_link_url",
    "link_context",
    "label",
    "notes",
]
KEY_COLUMNS = [
    "example_id",
    "source",
    "sub_band",
    "armm_confidence",
    "article_id",
    "repo_identifier",
]


def example_id(source: str, article_id: str, repo_identifier: str) -> str:
    """Return the deterministic ID of one pair."""
    digest = hashlib.sha1(f"{source}|{article_id}|{repo_identifier}".encode()).hexdigest()
    return f"{source}-{digest[:10]}"


def review_dir(data_folder: str) -> Path:
    """Return the review folder of a source's data folder."""
    return pipeline.DATA_ROOT / data_folder / "review"


def write_annotation_sheet(
    results: pl.DataFrame, source: str, out_dir: Path, seed: int = SEED
) -> pl.DataFrame:
    """Write the sheet and its key to `out_dir`; return taken and pool counts per sub-band."""
    sheet_path = out_dir / f"eva-annotation-{source}-armm-inferred-50.csv"
    key_path = out_dir / f"eva-annotation-{source}-armm-inferred-50-key.csv"
    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {sheet_path} or {key_path}")

    matched = results.filter(
        (pl.col("status") == "scored") & (pl.col("armm_label") == "match")
    ).sort("article_id", "repo_identifier")
    drawn: list[pl.DataFrame] = []
    counts: list[dict[str, str | int]] = []
    for band, low, high, n_rows in SUB_BANDS:
        pool = matched.filter(pl.col("armm_confidence").is_between(low, high, "left"))
        taken = pool.sample(n=min(n_rows, pool.height), seed=seed)
        drawn.append(taken.with_columns(pl.lit(band).alias("sub_band")))
        counts.append(
            {"source": source, "band": band, "taken": taken.height, "pool": pool.height}
        )

    pairs = (
        pl.concat(drawn)
        .sample(fraction=1.0, seed=seed, shuffle=True)
        .with_columns(
            pl.struct("source", "article_id", "repo_identifier")
            .map_elements(
                lambda p: example_id(p["source"], p["article_id"], p["repo_identifier"]),
                return_dtype=pl.String,
            )
            .alias("example_id")
        )
    )
    sheet = pairs.select(
        "example_id",
        "source",
        "primary_doi",
        "alternate_doi",
        ("https://doi.org/" + pl.col("primary_doi")).alias("doi_url"),
        "article_url",
        "title",
        pl.col("publication_year").cast(pl.String).alias("year"),
        "repo_url",
        pl.col("raw_urls").list.first().alias("original_link_url"),
        pl.col("contexts")
        .list.first()
        .str.replace_all(r"\s+", " ")
        .str.slice(0, SHEET_CONTEXT_CHARS)
        .alias("link_context"),
        pl.lit("").alias("label"),
        pl.lit("").alias("notes"),
    )
    assert sheet.columns == SHEET_COLUMNS and sheet["example_id"].is_unique().all()
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.write_csv(sheet_path)
    pairs.select(
        "example_id",
        "source",
        "sub_band",
        "armm_confidence",
        "article_id",
        "repo_identifier",
    ).write_csv(key_path)
    return pl.DataFrame(counts)
