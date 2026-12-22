#!/usr/bin/env python

"""Band sampling and CSV writing for Eva's blind annotation sheets."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .new_source_utils import ARMM_THRESHOLD

###############################################################################

SHEET_COLUMNS = [
    "pair_id",
    "primary_doi",
    "alternate_doi",
    "doi_url",
    "article_url",
    "title",
    "year",
    "repo_url",
    "original_link_url",
    "link_sections",
    "link_context",
    "label",
    "notes",
]
KEY_COLUMNS = ["pair_id", "confidence", "band"]
SHEET_SIZE = 40
BAND_SIZE = 20


@dataclass(frozen=True)
class Band:
    """One confidence band: `low <= confidence < high`, or no upper bound when high is None."""

    label: str
    low: float
    high: float | None
    size: int


@dataclass(frozen=True)
class SheetSpec:
    """How one sheet is drawn from the matched pairs."""

    stem: str
    bands: tuple[Band, ...]
    pool: pl.Expr | None
    sort_by: tuple[str, ...] | None
    shuffle_draw: bool
    mix: bool


GENERAL_BAND = Band(">=0.9994", ARMM_THRESHOLD, None, SHEET_SIZE)
NEAR_MISS_BANDS = (
    Band("0.999-0.9994", 0.999, ARMM_THRESHOLD, BAND_SIZE),
    Band("0.99-0.999", 0.99, 0.999, BAND_SIZE),
)
AVAILABILITY_POOL = pl.col("in_availability_statement")
# Sections of the shared JATS classifier that count as paper body for sheet 3
JATS_BODY_SECTIONS = (
    "abstract",
    "footnote",
    "introduction",
    "methods",
    "results_discussion",
    "body_other",
)

###############################################################################


def body_link_pool(body_sections: Iterable[str]) -> pl.Expr:
    """Return a filter for pairs with a body-section link and no availability-statement link."""
    return pl.col("sections").list.eval(pl.element().is_in(list(body_sections))).list.any() & (
        ~pl.col("in_availability_statement")
    )


def attach_body_hits(
    pairs: pl.DataFrame,
    hits: pl.DataFrame | None,
    key_columns: tuple[str, ...],
    body_sections: Iterable[str],
) -> pl.DataFrame:
    """Swap each pair's url and contexts for those of its body-section hits, when known."""
    if hits is None:
        return pairs
    keys = [*key_columns, "repo_identifier"]
    body = (
        hits.filter(
            pl.col("section").is_in(list(body_sections)) & (pl.col("parse_status") == "ok")
        )
        .group_by(keys, maintain_order=True)
        .agg(
            pl.col("url").first().alias("_body_url"),
            pl.col("context").alias("_body_contexts"),
        )
    )
    joined = pairs.join(body, on=keys, how="left")
    return joined.with_columns(
        pl.coalesce("_body_url", "url").alias("url"),
        pl.coalesce("_body_contexts", "contexts").alias("contexts"),
    ).drop("_body_url", "_body_contexts")


def draw_sheet(
    matched: pl.DataFrame,
    spec: SheetSpec,
    seed: int,
    confidence: str = "armm_confidence",
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Return the drawn pairs with a `band` column, and the taken and pool size per band."""
    pool = matched if spec.pool is None else matched.filter(spec.pool)
    conf = pl.col(confidence)
    frames: list[pl.DataFrame] = []
    counts: dict[str, int] = {}
    for band in spec.bands:
        in_band = pool.filter(conf >= band.low)
        if band.high is not None:
            in_band = in_band.filter(conf < band.high)
        if spec.sort_by:
            in_band = in_band.sort(*spec.sort_by)
        taken = in_band.sample(
            n=min(band.size, in_band.height), seed=seed, shuffle=spec.shuffle_draw
        )
        frames.append(taken.with_columns(pl.lit(band.label).alias("band")))
        counts[band.label] = taken.height
        counts[f"{band.label}_pool"] = in_band.height
    sheet = pl.concat(frames)
    if spec.mix:
        sheet = sheet.sample(fraction=1.0, seed=seed, shuffle=True)
    return sheet, counts


def write_sheet(
    sheet: pl.DataFrame, key: pl.DataFrame, out_dir: Path, source_name: str, stem: str
) -> None:
    """Write `eva-annotation-<source>-<stem>.csv` and its `-key.csv`, creating the folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.write_csv(out_dir / f"eva-annotation-{source_name}-{stem}.csv")
    key.write_csv(out_dir / f"eva-annotation-{source_name}-{stem}-key.csv")
