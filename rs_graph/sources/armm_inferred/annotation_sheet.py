"""The blind annotation sheet: matched pairs just below the ARMM threshold, by link location."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .utils import ARMM_THRESHOLD

###############################################################################

ANNOTATION_SEED = 20261222
ROWS_PER_SUB_BAND = {"0.95-0.99": 14, "0.99-0.999": 13, "0.999-0.9994": 13}  # 40 per location
SUB_BAND_EDGES = {
    "0.95-0.99": (0.95, 0.99),
    "0.99-0.999": (0.99, 0.999),
    "0.999-0.9994": (0.999, ARMM_THRESHOLD),
}
LINK_LOCATIONS = ("availability", "body", "reference_list")
REFERENCE_LIST_SECTION = "reference_list"

###############################################################################


def _pair_location() -> pl.Expr:
    """Location of a pair: availability beats body, and body beats reference list."""
    has_non_reference_link = (
        pl.col("sections").list.eval(pl.element() != REFERENCE_LIST_SECTION).list.any()
    )
    return (
        pl.when(pl.col("in_availability_statement"))
        .then(pl.lit("availability"))
        .when(has_non_reference_link)
        .then(pl.lit("body"))
        .otherwise(pl.lit("reference_list"))
    )


def _first_link_per_location(
    hits: pl.DataFrame, availability_sections: tuple[str, ...]
) -> pl.DataFrame:
    """Return the first URL and context of each pair's links in each location."""
    location = (
        pl.when(pl.col("section").is_in(list(availability_sections)))
        .then(pl.lit("availability"))
        .when(pl.col("section") == REFERENCE_LIST_SECTION)
        .then(pl.lit("reference_list"))
        .otherwise(pl.lit("body"))
    )
    return (
        hits.filter(pl.col("parse_status") == "ok")
        .with_columns(location.alias("link_location"))
        .group_by("article_id", "repo_identifier", "link_location", maintain_order=True)
        .agg(
            pl.col("url").first().alias("hit_url"),
            pl.col("context").first().alias("hit_context"),
        )
    )


def _draw_pairs(pairs: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Draw each location's sub-bands (short ones whole); return the draw and its counts."""
    drawn: list[pl.DataFrame] = []
    counts: list[dict[str, str | int]] = []
    for location in LINK_LOCATIONS:
        in_location = pairs.filter(pl.col("link_location") == location)
        for band, (low, high) in SUB_BAND_EDGES.items():
            pool = in_location.filter(pl.col("armm_confidence").is_between(low, high, "left"))
            taken = pool.sample(n=min(ROWS_PER_SUB_BAND[band], pool.height), seed=seed)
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
    hits: pl.DataFrame | None,
    source: str,
    review_dir: Path,
    availability_sections: tuple[str, ...],
    seed: int = ANNOTATION_SEED,
) -> pl.DataFrame:
    """Write the sheet and its key to `review_dir`; return taken and pool counts per sub-band.

    `pairs` has one row per matched pair: article_id, primary_doi, alternate_doi, article_url,
    openalex_title, publication_date, repo_identifier, repo_url, url, sections, contexts,
    in_availability_statement and armm_confidence. `hits` (or None) has one row per link:
    article_id, repo_identifier, section, url, context and parse_status.
    """
    sheet_path = review_dir / f"eva-annotation-{source}-link-locations.csv"
    key_path = review_dir / f"eva-annotation-{source}-link-locations-key.csv"
    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {sheet_path} or {key_path}")

    # Sort first so the same seed always draws the same rows
    pairs = pairs.sort("article_id", "repo_identifier").with_columns(
        _pair_location().alias("link_location")
    )
    drawn, counts = _draw_pairs(pairs, seed)

    # Show the first link in the pair's location; fall back to the pair's own first link
    if hits is not None:
        first_links = _first_link_per_location(hits, availability_sections)
        drawn = drawn.join(
            first_links, on=["article_id", "repo_identifier", "link_location"], how="left"
        )
    else:
        no_link = pl.lit(None, pl.String)
        drawn = drawn.with_columns(no_link.alias("hit_url"), no_link.alias("hit_context"))
    # One shuffle hides the band and the location order; ids are numbered after it
    drawn = (
        drawn.sample(fraction=1.0, seed=seed, shuffle=True)
        .with_row_index("row", offset=1)
        .with_columns(
            (pl.lit(f"{source}-") + pl.col("row").cast(pl.String).str.zfill(3)).alias("pair_id")
        )
    )
    context = pl.coalesce("hit_context", pl.col("contexts").list.first())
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
        pl.coalesce("hit_url", "url").alias("original_link_url"),
        pl.col("sections").list.join("; ").alias("link_sections"),
        context.str.replace_all(r"\s+", " ").str.slice(0, 300).alias("link_context"),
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
