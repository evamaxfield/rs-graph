"""Combine the per-source annotation sheets into the one sheet that gets annotated.

Run `python -m rs_graph.sources.armm_inferred.combine_annotation_sheets` from rs-graph/.
It reads
each forward source's sheet and key, checks that the columns match `annotation_sheet` and that
`example_id` is unique, shuffles the rows once (seed 20261222) and writes the sheet and key to
research/rs-graph-armm-inferred-annotation/. The `source` column records where each example came
from. It refuses to overwrite.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from . import annotation_sheet, pipeline
from .pipeline import DATA_ROOT

###############################################################################

OUT_DIR = DATA_ROOT / "rs-graph-armm-inferred-annotation"
SHEET_NAME = "eva-annotation-armm-inferred-combined.csv"
KEY_NAME = "eva-annotation-armm-inferred-combined-key.csv"


def combine(out_dir: Path = OUT_DIR, seed: int = pipeline.DEFAULT_SEED) -> pl.DataFrame:
    """Write the combined sheet and key; return the combined sheet."""
    sheet_path, key_path = out_dir / SHEET_NAME, out_dir / KEY_NAME
    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {sheet_path} or {key_path}")

    sheets: list[pl.DataFrame] = []
    keys: list[pl.DataFrame] = []
    for source in annotation_sheet.FORWARD_SOURCES:
        folder = annotation_sheet.review_dir(f"rs-graph-{source}")
        if source == "pmc":
            folder = annotation_sheet.review_dir("rs-graph-pmc-github")
        stem = f"eva-annotation-{source}-armm-inferred-50"
        sheet = pl.read_csv(folder / f"{stem}.csv", infer_schema=False)
        key = pl.read_csv(folder / f"{stem}-key.csv", infer_schema=False).with_columns(
            pl.col("armm_confidence").cast(pl.Float64)
        )
        assert sheet.columns == annotation_sheet.SHEET_COLUMNS, source
        assert key.columns == annotation_sheet.KEY_COLUMNS, source
        sheets.append(sheet)
        keys.append(key)

    sheet_all, key_all = pl.concat(sheets), pl.concat(keys)
    assert sheet_all["example_id"].is_unique().all(), "example_id is not unique"
    order = sheet_all.select("example_id").sample(fraction=1.0, seed=seed, shuffle=True)
    sheet_all = order.join(sheet_all, on="example_id", how="left")
    key_all = order.join(key_all, on="example_id", how="left")
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_all.write_csv(sheet_path)
    key_all.write_csv(key_path)
    print(f"Combined {len(sheet_all)} examples from {sheet_all['source'].n_unique()} sources")
    return sheet_all


if __name__ == "__main__":
    combine()
