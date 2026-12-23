"""Command line for the 1,000-article sample reruns: frame, remote-fetch, enrich, remote-score,
write-results, teardown.

Run from rs-graph/ with `python -m rs_graph.sources.armm_inferred.run_sample <command>`:
- `frame`: rebuild each source's sample from its saved scan tables (old sampling rules, seed
  20261222) and write `<source>-frame.parquet`.
- `remote-fetch`: launch one EC2 instance that fetches and reads every paper, and bring back the
  links and fetch tables.
- `enrich`: Semantic Scholar, the RS-Graph check, OpenAlex, GitHub and the ARMM input texts.
- `remote-score`: launch one EC2 instance that scores the input texts; bring back the scores.
- `finish`: merge scores, write results, the 50-row sheets, the combined sheet and the summary.
- `teardown`: terminate any instance and delete the run bucket.
Run state (bucket name, instance IDs) lives in `run-state.json` beside the first source's files.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import polars as pl
from dotenv import dotenv_values

from . import (
    annotation_sheet,
    api_cache,
    aws,
    combine_annotation_sheets,
    eartharxiv,
    enrich,
    instance,
    psyarxiv,
    sources,
)
from .chemrxiv import strip_version_suffix as strip_chemrxiv_version
from .extract import DATA_ROOT

###############################################################################

SEED = enrich.DEFAULT_SEED
SAMPLE_SIZE = 1000
STATE_PATH = DATA_ROOT / "rs-graph-armm-inferred-annotation" / "run-state.json"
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
    # The saved scan has no object sizes, so ask S3 for each sampled package's size
    client = aws.s3_client()
    sizes = [
        client.head_object(Bucket="medrxiv-src-monthly", Key=key, RequestPayer="requester")[
            "ContentLength"
        ]
        for key in sampled["key"].to_list()
    ]
    return sampled.with_columns(pl.Series("meca_bytes", sizes, dtype=pl.Int64)).select(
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
            .str.replace(psyarxiv.OSF_VERSION_SUFFIX_PATTERN.pattern, "")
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
            "psyarxiv": {psyarxiv.strip_osf_version(i) for i in old},
            "socarxiv": {psyarxiv.strip_osf_version(i) for i in old},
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
# AWS runs


def _state() -> dict[str, Any]:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def run_on_instance(
    mode: str,
    label: str,
    names: list[str],
    uploads: dict[str, Path],
    requester_pays_objects: list[tuple[str, str]],
    result_names: list[str],
    weights: dict[str, str] | None = None,
) -> str:
    """Upload, launch one instance, wait for it to finish, and return the run bucket's name.

    `uploads` maps an S3 key to the local file to put there (the instance code is added here),
    `requester_pays_objects` are (bucket, key) pairs the instance reads from public
    requester-pays buckets, and `result_names` are the files the instance uploads back to
    `out/<name>.parquet`. Run state (instance ID, launch time, hours) is saved under `label`.
    """
    state = _state()
    bucket = state.get("bucket") or aws.create_bucket()
    state["bucket"] = bucket
    _save_state(state)
    s3 = aws.s3_client()
    aws.upload_code(bucket, _repo_root())
    for key, local_path in uploads.items():
        s3.upload_file(str(local_path), bucket, key)
    object_keys = {"code": "code/code.tar", **{key: key for key in uploads}}
    urls_url = aws.make_urls_file(
        bucket,
        object_keys,
        requester_pays_objects,
        result_names,
        weights,
        key=f"control/urls-{label}.json",
    )
    log_key = f"out/{label}-log.txt"
    launch_script = aws.bootstrap_script(
        mode,
        names,
        bucket,
        aws.presign(bucket, object_keys["code"]),
        urls_url,
        aws.presign(bucket, log_key, "put_object"),
    )
    instance_id = aws.launch(launch_script, f"rsg-newsources-{mode}")
    state[f"{label}_instance"] = instance_id
    state[f"{label}_launched"] = api_cache.utc_timestamp()
    _save_state(state)
    print(f"Launched {mode} instance {instance_id}")
    state[f"{label}_hours"] = aws.wait_for_termination(instance_id, bucket, log_key)
    _save_state(state)
    return bucket


def remote_fetch(names: list[str], label: str = "fetch") -> None:
    """Launch the fetch instance, wait for it, and download the links and fetch tables."""
    uploads: dict[str, Path] = {}
    requester_pays_objects: list[tuple[str, str]] = []
    for name in names:
        source = sources.SOURCES[name]
        uploads[f"frames/{name}.parquet"] = source.path("frame")
        # Sources that read S3 objects directly need a presigned URL for each object they read
        frame = pl.read_parquet(source.path("frame"))
        if name == "arxiv":
            requester_pays_objects += [("arxiv", t) for t in frame["tar"].unique().to_list()]
        elif name in ("biorxiv", "medrxiv"):
            meca_bucket = f"{name}-src-monthly"
            requester_pays_objects += [(meca_bucket, k) for k in frame["meca_key"].to_list()]
    bucket = run_on_instance(
        "fetch",
        label,
        names,
        uploads,
        requester_pays_objects,
        [f"{n}-{table_name}" for n in names for table_name in ("links", "fetch")],
    )
    for name in names:
        source = sources.SOURCES[name]
        for table_name in ("links", "fetch"):
            aws.download_from_bucket(
                bucket, f"out/{name}-{table_name}.parquet", source.path(table_name)
            )
    print("Fetch tables downloaded")


def remote_score(names: list[str]) -> None:
    """Launch the scoring instance, wait for it, and download the scores."""
    uploads = {
        f"inputs/{name}.parquet": sources.SOURCES[name].path("armm-inputs") for name in names
    }
    # The ARMM weights come from the local Hugging Face cache; the instance runs offline
    weights_dir = DATA_ROOT / "rs-graph-pmc-github/cache/hf" / instance.ARMM_SNAPSHOT_DIR
    weights: dict[str, str] = {}
    s3 = aws.s3_client()
    bucket_name = _state()["bucket"]
    for subfolder in ("snapshots", "refs"):
        for path in sorted((weights_dir / subfolder).rglob("*")):
            if path.is_file():
                relative_path = path.relative_to(weights_dir).as_posix()
                s3.upload_file(str(path.resolve()), bucket_name, f"weights/{relative_path}")
                weights[relative_path] = f"weights/{relative_path}"
    bucket = run_on_instance(
        "score",
        "score",
        names,
        uploads,
        [],
        [f"{n}-armm-scores" for n in names],
        weights,
    )
    for name in names:
        aws.download_from_bucket(
            bucket, f"out/{name}-armm-scores.parquet", sources.SOURCES[name].path("armm-scores")
        )
    print("Scores downloaded")


def teardown() -> None:
    """Terminate both instances and delete the bucket; print what was confirmed."""
    state = _state()
    for key in [k for k in state if k.endswith("_instance")]:
        if state.get(key):
            print(key, state[key], aws.terminate(state[key]))
    if state.get("bucket"):
        print("bucket objects deleted:", aws.delete_bucket(state["bucket"]))
        state["bucket_deleted"] = api_cache.utc_timestamp()
        _save_state(state)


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


def summarize_published_doi_followup(names: list[str]) -> None:
    """Write results with the per-source DOIs and a summary of what the lookups changed."""
    for name in names:
        source = sources.SOURCES[name]
        suffix = enrich.PUBLISHED_DOI_SUFFIX
        results = enrich.merge_armm_scores(source, f"enriched-{suffix}", f"results-{suffix}")
        old = pl.read_parquet(source.path("results"))
        pairs = results.select(
            "article_id",
            "source_doi",
            "primary_doi",
            "alternate_doi",
            "doi_source",
            "published_doi",
            "semantic_scholar_doi",
        ).unique("article_id")
        looked_up = pairs.filter(pl.col("published_doi").is_not_null())
        both = looked_up.filter(pl.col("semantic_scholar_doi").is_not_null())
        keys = ["article_id", "repo_identifier"]
        merged = old.select(*keys, pl.col("status").alias("old_status")).join(
            results.select(*keys, "status"), on=keys, how="left"
        )
        stats = {
            "articles": len(pairs),
            "source_lookup_found_published_doi": len(looked_up),
            "semantic_scholar_found_other_doi": int(
                pairs.filter(pl.col("semantic_scholar_doi") != pl.col("source_doi")).height
            ),
            "both_found": len(both),
            "both_agree": int(
                both.filter(pl.col("published_doi") == pl.col("semantic_scholar_doi")).height
            ),
            "doi_source_counts": dict(pairs["doi_source"].value_counts().iter_rows()),
            "newly_dropped_scored_pairs": int(
                merged.filter(
                    (pl.col("old_status") == "scored")
                    & (pl.col("status") == "already_in_rs_graph")
                ).height
            ),
            "released_from_rs_graph_unscored": int(
                (results["status"] == "not_scored_after_doi_change").sum()
            ),
            "rates": pair_rates(results, len(pl.read_parquet(source.path("frame")))),
            "status_counts": dict(results["status"].value_counts().iter_rows()),
        }
        path = source.outputs_dir() / f"{name}-summary-{suffix}.json"
        path.write_text(json.dumps(stats, indent=1))
        print(name, json.dumps(stats))


def apply_published(names: list[str], semantic_scholar_api_key: str | None) -> None:
    """Run each source's published-DOI lookups and redo the RS-Graph check."""
    for name in names:
        enrich.apply_published_dois(sources.SOURCES[name], semantic_scholar_api_key)


def sheets_published() -> None:
    """Write `-v2` sheets that swap out pairs now found in RS-Graph, then the combined one."""
    for name in annotation_sheet.FORWARD_SOURCES:
        source = sources.SOURCES[name]
        results = pl.read_parquet(source.path(f"results-{enrich.PUBLISHED_DOI_SUFFIX}"))
        counts = annotation_sheet.redraw_sheet(
            results, name, annotation_sheet.review_dir(source.data_folder)
        )
        print(name, counts)
    print("combined rows changed:", combine_annotation_sheets.combine_v2())


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "frame",
            "remote-fetch",
            "enrich",
            "remote-score",
            "finish",
            "teardown",
            "published-doi",
            "finish-published",
            "sheets-published",
        ],
    )
    parser.add_argument("--source", nargs="+", default=list(sources.SOURCES))
    parser.add_argument("--label", default="fetch")
    parser.add_argument("--github-tokens", default=".github-tokens.yml")
    parser.add_argument("--open-alex-tokens", default=".open-alex-tokens.yml")
    args = parser.parse_args()
    random.seed(SEED)
    # The Semantic Scholar key lives in .env, which is read once here
    semantic_scholar_api_key = dotenv_values(".env").get("SEMANTIC_SCHOLAR_API_KEY")

    if args.command == "frame":
        make_frames(args.source)
    elif args.command == "remote-fetch":
        remote_fetch(args.source, args.label)
    elif args.command == "enrich":
        for name in args.source:
            enrich.enrich(
                sources.SOURCES[name],
                args.github_tokens,
                args.open_alex_tokens,
                semantic_scholar_api_key,
            )
    elif args.command == "remote-score":
        remote_score(args.source)
    elif args.command == "finish":
        write_results_and_sheets(args.source)
    elif args.command == "published-doi":
        apply_published(args.source, semantic_scholar_api_key)
    elif args.command == "finish-published":
        summarize_published_doi_followup(args.source)
    elif args.command == "sheets-published":
        sheets_published()
    else:
        teardown()


if __name__ == "__main__":
    main()
