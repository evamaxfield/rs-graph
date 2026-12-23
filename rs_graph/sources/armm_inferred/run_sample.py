"""Command line for the 1,000-article sample reruns (the experiment behind the full run):
frame, enrich and finish. The full run uses `full_run.py` instead.

Run from rs-graph/ with `python -m rs_graph.sources.armm_inferred.run_sample <command>`:
- `frame`: rebuild each source's sample from its saved scan tables (the sampling rules of the
  first runs, seed 20261222) and write `<source>-frame.parquet`.
- `enrich`: DOIs, the RS-Graph check, OpenAlex, GitHub and the ARMM input texts, from the
  fetch tables a run saved.
- `finish`: merge the scores, write results, the 50-row sheets, the combined sheet and the
  summary.
- `check-rebuild`: rerun `enrich` from the saved caches into a scratch folder and compare with
  the saved tables, to prove a code change did not change the sample's results.
Each source's files are in `../rs-graph-<source>/outputs/armm-inferred/`.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import polars as pl
from dotenv import dotenv_values

from . import (
    annotation_sheet,
    biorxiv,
    combine_annotation_sheets,
    eartharxiv,
    enrich,
    medrxiv,
    osf,
    sources,
)
from .chemrxiv import strip_version_suffix as strip_chemrxiv_version
from .extract import DATA_ROOT

###############################################################################

SEED = enrich.DEFAULT_SEED
SAMPLE_SIZE = 1000
# Counts the frames must reproduce (the saved sample stats), where the source has one
EXPECTED_FRAME_SIZE = {
    "arxiv": 1000,
    "biorxiv": 1000,
    "medrxiv": 1000,
    "europepmc": 1000,
    "psyarxiv": 1000,
    "socarxiv": 494,
    "chemrxiv": 336,
    "eartharxiv": 1965,
}
# Each source's old scored table: (path, article-id column)
OLD_SCORED = {
    "pmc": ("rs-graph-pmc-github/outputs/pmc-github-pairs-scored.parquet", "pmcid"),
    "arxiv": ("rs-graph-arxiv/outputs/arxiv-github-pairs-scored-new.parquet", "arxiv_id"),
    "biorxiv": ("rs-graph-biorxiv/outputs/biorxiv-github-pairs-scored.parquet", "doi"),
    "medrxiv": ("rs-graph-medrxiv/outputs/medrxiv-github-pairs-scored.parquet", "doi"),
    "europepmc": ("rs-graph-europepmc/outputs/sample-pairs-scored.parquet", "ppr_id"),
    "psyarxiv": (
        "rs-graph-psyarxiv/outputs/psyarxiv-github-pairs-scored.parquet",
        "preprint_id",
    ),
    "socarxiv": (
        "rs-graph-socarxiv/outputs/socarxiv-github-pairs-scored.parquet",
        "preprint_id",
    ),
    "chemrxiv": ("rs-graph-chemrxiv/outputs/chemrxiv-github-pairs-scored.parquet", "doi"),
    "eartharxiv": (
        "rs-graph-eartharxiv/outputs/eartharxiv-github-pairs-scored.parquet",
        "preprint_pk",
    ),
}


def _read(path: str) -> pl.DataFrame:
    """Read one parquet file by its path under the data root."""
    return pl.read_parquet(DATA_ROOT / path)


def _sample(eligible: pl.DataFrame) -> pl.DataFrame:
    """Draw the sample from the eligible articles, with the fixed seed."""
    return eligible.sample(n=min(SAMPLE_SIZE, len(eligible)), seed=SEED, shuffle=True)


def _old_ids(name: str) -> set[str]:
    """Return the article IDs in the source's old scored table."""
    path, column = OLD_SCORED[name]
    return {str(v) for v in _read(path)[column].unique().to_list()}


###############################################################################
# The frames


def frame_pmc() -> pl.DataFrame:
    """PMC's old sample cannot be redrawn, so use the articles in its scored table."""
    articles = _read("rs-graph-pmc-github/outputs/pmc-scanned-articles.parquet")
    return articles.filter(pl.col("pmcid").is_in(sorted(_old_ids("pmc")))).select(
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
FRAMES = {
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


def make_frames(names: list[str]) -> None:
    """Write each source's frame and report whether it matches the saved sample."""
    for name in names:
        source = sources.SOURCES[name]
        frame = FRAMES[name]().with_columns(pl.col("article_id").cast(pl.String))
        old = _old_ids(name)
        # Old IDs differ in form for three sources, so compare after mapping them
        mapped = {
            "psyarxiv": {osf.strip_version(i) for i in old},
            "socarxiv": {osf.strip_version(i) for i in old},
            "chemrxiv": {strip_chemrxiv_version(i) for i in old},
        }.get(name, old)
        missing = len(mapped - set(frame["article_id"].to_list()))
        no_doi = int(frame["source_doi"].is_null().sum())
        expected = EXPECTED_FRAME_SIZE.get(name)
        print(
            f"{name}: frame {len(frame)} (expected {expected}); no source DOI {no_doi}; "
            f"old scored articles missing from frame {missing} of {len(mapped)}"
        )
        source.outputs_dir().mkdir(parents=True, exist_ok=True)
        path = source.path("frame")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        frame.write_parquet(path)
        enrich.update_summary(
            source,
            frame_articles=len(frame),
            frame_expected=expected,
            frame_no_source_doi=no_doi,
            old_scored_articles_missing=missing,
        )


###############################################################################
# Finish: scores, sheets, summary


def doi_agreement(name: str, results: pl.DataFrame) -> dict[str, Any]:
    """Compare Semantic Scholar's primary DOI with the old per-source published DOI."""
    path, column = OLD_SCORED[name]
    old = _read(path)
    if "primary_doi" in old.columns:
        old_primary = pl.col("primary_doi")
    else:
        base = pl.col("doi") if "doi" in old.columns else pl.col("preprint_doi")
        published = "published_doi" if "published_doi" in old.columns else None
        old_primary = (
            pl.when(pl.col(published).is_not_null() & (pl.col(published) != base))
            .then(pl.col(published))
            .otherwise(base)
            if published
            else base
        )
    key = pl.col(column).cast(pl.String)
    if name in ("psyarxiv", "socarxiv"):
        key = key.str.replace(r"_v\d+$", "")
    elif name == "chemrxiv":
        key = key.str.replace(r"(?:\.v|-v|/v)\d+$", "")
    old_articles = (
        old.select(key.alias("article_id"), old_primary.str.to_lowercase().alias("old_primary"))
        .drop_nulls()
        .unique("article_id")
    )
    new_articles = results.select(
        "article_id", "source_doi", "primary_doi", "alternate_doi"
    ).unique("article_id")
    both = old_articles.join(new_articles, on="article_id")
    new_resolved = pl.col("alternate_doi").is_not_null()
    old_resolved = pl.col("old_primary") != pl.col("source_doi")
    return {
        "articles_compared": len(both),
        "same_primary_doi": int((both["old_primary"] == both["primary_doi"]).sum()),
        "old_had_published_doi": int(both.filter(old_resolved).height),
        "old_published_and_semantic_scholar_same": int(
            both.filter(old_resolved & (pl.col("old_primary") == pl.col("primary_doi"))).height
        ),
        "old_published_semantic_scholar_missed": int(
            both.filter(old_resolved & ~new_resolved).height
        ),
        "old_published_semantic_scholar_differs": int(
            both.filter(
                old_resolved & new_resolved & (pl.col("old_primary") != pl.col("primary_doi"))
            ).height
        ),
        "semantic_scholar_only_resolved": int(both.filter(~old_resolved & new_resolved).height),
    }


def pair_rates(results: pl.DataFrame, n_articles: int) -> dict[str, Any]:
    """Return new pairs per sampled article that are match, not in RS-Graph, by cutoff."""
    matched = results.filter((pl.col("status") == "scored") & (pl.col("armm_label") == "match"))
    out: dict[str, Any] = {"sampled_articles": n_articles}
    for cutoff in (0.9994, 0.99, 0.95):
        n = int(matched.filter(pl.col("armm_confidence") >= cutoff).height)
        out[f"pairs_ge_{cutoff}"] = n
        out[f"pairs_per_article_ge_{cutoff}"] = n / n_articles if n_articles else None
    return out


def write_results_and_sheets(names: list[str], sheets: bool = True) -> None:
    """Write results, agreement and rates per source, then the sheets and the combined sheet."""
    for name in names:
        source = sources.SOURCES[name]
        results = enrich.merge_armm_scores(source)
        frame = pl.read_parquet(source.path("frame"))
        stats: dict[str, Any] = {
            "status_counts": dict(results["status"].value_counts().iter_rows())
        }
        stats["semantic_scholar_doi_agreement"] = doi_agreement(name, results)
        stats["rates"] = pair_rates(results, len(frame))
        enrich.update_summary(source, **stats)
        print(name, json.dumps(stats["rates"]))
        if sheets and name in annotation_sheet.FORWARD_SOURCES:
            counts = annotation_sheet.write_annotation_sheet(
                results, name, annotation_sheet.review_dir(source.data_folder)
            )
            print(counts)
    if sheets and all(n in names for n in annotation_sheet.FORWARD_SOURCES):
        combine_annotation_sheets.combine()


def check_rebuild(names: list[str], semantic_scholar_api_key: str | None) -> None:
    """Rerun `enrich` from the saved caches and compare it with the saved round-3 tables.

    Run with no network: every lookup must come from the cache, so a missing cache file shows
    up as a failed pair instead of a live call. For each source this prints:
    - how many pairs differ in the DOI columns and the RS-Graph flag, against the round-3
      published-DOI table (`enriched-published-doi`), which they must match;
    - a count of (saved status, rebuilt status) pairs, since the saved published-DOI table kept
      scores from the first round and the rebuilt one scores every pair once;
    - how many ARMM input texts differ from the saved `armm-inputs` table.
    """
    for name in names:
        source = sources.SOURCES[name]
        settings = enrich.EnrichSettings(semantic_scholar_api_key=semantic_scholar_api_key)
        result = enrich.enrich_tables(
            source,
            pl.read_parquet(source.path("frame")),
            pl.read_parquet(source.path("links")),
            pl.read_parquet(source.path("fetch")),
            settings,
        )
        keys = ["article_id", "repo_identifier"]
        saved = pl.read_parquet(source.path("enriched-published-doi"))
        compared = ["primary_doi", "alternate_doi", "doi_source", "in_rs_graph"]
        both = saved.select(*keys, *compared, pl.col("status").alias("saved_status")).join(
            result.pairs.select(*keys, *compared, pl.col("status").alias("new_status")),
            on=keys,
            how="full",
            suffix="_new",
            coalesce=True,
        )
        print(f"{name}: {len(saved)} saved pairs, {len(result.pairs)} rebuilt")
        for column in compared:
            differing = both.filter(
                pl.col(column).is_null()
                != pl.col(f"{column}_new").is_null()
                | (pl.col(column) != pl.col(f"{column}_new"))
            )
            print(f"  {column}: {len(differing)} differ")
        print(
            both.group_by("saved_status", "new_status")
            .len()
            .sort("saved_status", "new_status")
            .to_pandas()
            .to_string(index=False)
        )
        saved_texts = pl.read_parquet(source.path("armm-inputs"))
        texts = saved_texts.join(result.armm_inputs, on="pair_id", how="inner", suffix="_new")
        print(
            f"  ARMM texts: {len(texts)} pairs in both, "
            f"{int((texts['text'] != texts['text_new']).sum())} differ; "
            f"{len(saved_texts) - len(texts)} saved texts not rebuilt"
        )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["frame", "enrich", "finish", "check-rebuild"])
    parser.add_argument("--source", nargs="+", default=list(sources.SOURCES))
    parser.add_argument("--github-tokens", default=".github-tokens.yml")
    parser.add_argument("--open-alex-tokens", default=".open-alex-tokens.yml")
    args = parser.parse_args()
    # The Semantic Scholar key lives in .env, which is read once here
    semantic_scholar_api_key = dotenv_values(".env").get("SEMANTIC_SCHOLAR_API_KEY")

    if args.command == "frame":
        make_frames(args.source)
    elif args.command == "enrich":
        for name in args.source:
            enrich.enrich(
                sources.SOURCES[name],
                enrich.EnrichSettings(
                    github_tokens_file=args.github_tokens,
                    open_alex_tokens_file=args.open_alex_tokens,
                    semantic_scholar_api_key=semantic_scholar_api_key,
                ),
            )
    elif args.command == "finish":
        write_results_and_sheets(args.source)
    else:
        check_rebuild(args.source, semantic_scholar_api_key)


if __name__ == "__main__":
    main()
