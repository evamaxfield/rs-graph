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


def combine_v2(out_dir: Path = OUT_DIR) -> int:
    """Write the combined `-v2` sheet and key; return how many rows differ from the first one.

    Each per-source `-v2` sheet keeps its rows in the old sheet's order, so a replaced pair
    takes the place of the pair it replaces in the combined order. Nothing is overwritten.
    """
    sheet_path = out_dir / SHEET_NAME.replace(".csv", "-v2.csv")
    key_path = out_dir / KEY_NAME.replace(".csv", "-v2.csv")
    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {sheet_path} or {key_path}")
    old_sheet = pl.read_csv(out_dir / SHEET_NAME, infer_schema=False)
    old_key = pl.read_csv(out_dir / KEY_NAME, infer_schema=False)
    new_sheets: dict[str, dict[str, str]] = {}
    new_keys: dict[str, dict[str, str]] = {}
    for source in annotation_sheet.FORWARD_SOURCES:
        folder = annotation_sheet.review_dir(
            "rs-graph-pmc-github" if source == "pmc" else f"rs-graph-{source}"
        )
        stem = f"eva-annotation-{source}-armm-inferred-50"
        olds = pl.read_csv(folder / f"{stem}.csv", infer_schema=False)["example_id"].to_list()
        news = pl.read_csv(folder / f"{stem}-v2.csv", infer_schema=False).to_dicts()
        new_keys_rows = pl.read_csv(
            folder / f"{stem}-v2-key.csv", infer_schema=False
        ).to_dicts()
        for old_id, row, key in zip(olds, news, new_keys_rows, strict=True):
            new_sheets[old_id], new_keys[old_id] = row, key
    ids = old_sheet["example_id"].to_list()
    sheet = pl.DataFrame([new_sheets[i] for i in ids], infer_schema_length=None)
    key = pl.DataFrame([new_keys[i] for i in ids], infer_schema_length=None)
    assert (
        sheet.columns == annotation_sheet.SHEET_COLUMNS
        and sheet["example_id"].is_unique().all()
    )
    sheet.write_csv(sheet_path)
    key.write_csv(key_path)
    assert old_key.height == key.height
    return int((sheet["example_id"] != old_sheet["example_id"]).sum())


if __name__ == "__main__":
    combine()
