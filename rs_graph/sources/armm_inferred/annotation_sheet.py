"""The blind annotation sheet: matched pairs just below the ARMM threshold, by link location."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .utils import ARMM_THRESHOLD

###############################################################################

ANNOTATION_SEED = 20261222
# (name, low, high, rows): each location draws 40 rows from confidence in [low, high)
SUB_BANDS = [
    ("0.95-0.99", 0.95, 0.99, 14),
    ("0.99-0.999", 0.99, 0.999, 13),
    ("0.999-0.9994", 0.999, ARMM_THRESHOLD, 13),
]
# Best location first; a pair takes the best location any of its links has
AVAILABILITY = "availability"
REFERENCE_LIST = "reference_list"
LINK_LOCATIONS = (AVAILABILITY, "body", REFERENCE_LIST)
# Every section name a source gives to an availability statement or data-links field
AVAILABILITY_SECTIONS = (
    "availability_statement",
    "code_availability",
    "data_availability",
    "osf_data_links_field",
    "submission_data_links",
)
SHEET_CONTEXT_CHARS = 300
PAIR_COLUMNS = [
    "article_id",
    "primary_doi",
    "alternate_doi",
    "article_url",
    "openalex_title",
    "publication_date",
    "repo_identifier",
    "repo_url",
    "sections",
    "armm_confidence",
]

###############################################################################


def _best_link_per_pair(hits: pl.DataFrame) -> pl.DataFrame:
    """Return each pair's first link in its best location: link_location, url and context."""
    # Body is every section that is neither an availability statement nor the reference list
    location = (
        pl.when(pl.col("section").is_in(AVAILABILITY_SECTIONS))
        .then(pl.lit(AVAILABILITY))
        .when(pl.col("section") == REFERENCE_LIST)
        .then(pl.lit(REFERENCE_LIST))
        .otherwise(pl.lit("body"))
    )
    return (
        hits.filter(pl.col("parse_status") == "ok")
        .with_columns(
            location.alias("link_location"),
            location.replace_strict(LINK_LOCATIONS, range(len(LINK_LOCATIONS))).alias("rank"),
        )
        .sort("rank", maintain_order=True)
        .unique(["article_id", "repo_identifier"], keep="first", maintain_order=True)
        .select("article_id", "repo_identifier", "link_location", "url", "context")
    )


def _draw_pairs(pairs: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Draw each location's sub-bands (short ones whole); return the draw and its counts."""
    drawn: list[pl.DataFrame] = []
    counts: list[dict[str, str | int]] = []
    for location in LINK_LOCATIONS:
        in_location = pairs.filter(pl.col("link_location") == location)
        for band, low, high, n_rows in SUB_BANDS:
            pool = in_location.filter(pl.col("armm_confidence").is_between(low, high, "left"))
            taken = pool.sample(n=min(n_rows, pool.height), seed=seed)
            drawn.append(taken.with_columns(pl.lit(band).alias("band")))
            counts.append(
                {
                    "link_location": location,
                    "band": band,
                    "taken": taken.height,
                    "pool": pool.height,
                }
            )
    return pl.concat(drawn), pl.DataFrame(counts)


def write_annotation_sheet(
    pairs: pl.DataFrame,
    hits: pl.DataFrame,
    source: str,
    review_dir: Path,
    seed: int = ANNOTATION_SEED,
) -> pl.DataFrame:
    """Write the sheet and its key to `review_dir`; return taken and pool counts per sub-band.

    `pairs` has one row per matched pair: article_id, primary_doi, alternate_doi, article_url,
    openalex_title, publication_date, repo_identifier, repo_url, sections and armm_confidence.
    `hits` has one row per link: article_id, repo_identifier, section, url, context and
    parse_status. A pair's location, link and context all come from its hits.
    """
    sheet_path = review_dir / f"eva-annotation-{source}-link-locations.csv"
    key_path = review_dir / f"eva-annotation-{source}-link-locations-key.csv"
    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {sheet_path} or {key_path}")

    # Sort first so the same seed always draws the same rows
    pairs = (
        pairs.select(PAIR_COLUMNS)
        .sort("article_id", "repo_identifier")
        .join(_best_link_per_pair(hits), on=["article_id", "repo_identifier"])
    )
    drawn, counts = _draw_pairs(pairs, seed)

    # One shuffle hides the band and the location order; ids are numbered after it
    drawn = (
        drawn.sample(fraction=1.0, seed=seed, shuffle=True)
        .with_row_index("row", offset=1)
        .with_columns(
            (pl.lit(f"{source}-") + pl.col("row").cast(pl.String).str.zfill(3)).alias("pair_id")
        )
    )
    sheet = drawn.select(
        "pair_id",
        "link_location",
        "primary_doi",
        "alternate_doi",
        ("https://doi.org/" + pl.col("primary_doi")).alias("doi_url"),
        "article_url",
        pl.col("openalex_title").alias("title"),
        pl.col("publication_date").cast(pl.String).str.slice(0, 4).alias("year"),
        "repo_url",
        pl.col("url").alias("original_link_url"),
        pl.col("sections").list.join("; ").alias("link_sections"),
        pl.col("context")
        .str.replace_all(r"\s+", " ")
        .str.slice(0, SHEET_CONTEXT_CHARS)
        .alias("link_context"),
        pl.lit("").alias("label"),
        pl.lit("").alias("notes"),
    )
    review_dir.mkdir(parents=True, exist_ok=True)
    sheet.write_csv(sheet_path)
    drawn.select(
        "pair_id",
        "link_location",
        "band",
        pl.col("armm_confidence").alias("confidence"),
        "article_id",
        "repo_identifier",
    ).write_csv(key_path)
    return counts
