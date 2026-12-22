#!/usr/bin/env python

"""bioRxiv: GitHub links in full-text JATS XML, read from the MECA zips on S3.

Steps: list the bucket, scan a random sample of preprints for GitHub links by section, group
links into (DOI, repository) pairs, drop pairs RS-Graph already has (by preprint or published
DOI), enrich through OpenAlex and GitHub, score with the ARMM, and write Eva's annotation sheet.
Outputs and run scripts live in research/rs-graph-biorxiv/.
"""

from __future__ import annotations

import gzip
import io
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import requests
from tqdm import tqdm

from ... import types
from . import annotation_sheet, jats, utils

###############################################################################

# Stays "biorxiv-github": it labels rows in the RS-Graph database and the saved files
SOURCE_NAME = "biorxiv-github"
SERVER = "biorxiv"
BUCKET = "biorxiv-src-monthly"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = utils.DEFAULT_SEED
DEFAULT_SCAN_SIZE = 8000
FETCH_WORKERS = 32
RANGE_BLOCK_BYTES = 256 * 1024
BIORXIV_API = "https://api.biorxiv.org/details"
API_WORKERS = 4
API_TIMEOUT_SECONDS = 30

ARTICLES_SCHEMA: dict[str, Any] = {
    "meca_key": pl.String,
    "meca_bytes": pl.Int64,
    "folder": pl.String,
    "doi": pl.String,
    "article_version": pl.String,
    "pub_year": pl.Int64,
    "subject": pl.String,
    "has_body": pl.Boolean,
    "n_body_paragraphs": pl.Int64,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
    "fetch_ok": pl.Boolean,
}
HITS_SCHEMA: dict[str, Any] = {"meca_key": pl.String, **jats.HITS_SCHEMA}

###############################################################################
# Steps 1-2: bucket listing and scan frame


def load_listing(listing_file: str) -> list[tuple[str, int]]:
    """Read `aws s3 ls --recursive` output and return (key, bytes) for every MECA."""
    out: list[tuple[str, int]] = []
    with open(listing_file) as f:
        for line in f:
            parts = line.split(maxsplit=3)
            if len(parts) == 4 and parts[3].strip().endswith(".meca"):
                out.append((parts[3].strip(), int(parts[2])))
    print(f"MECA packages in listing: {len(out)}")
    return sorted(out)


def scan_frame(
    mecas: list[tuple[str, int]], scan_size: int, seed: int
) -> list[tuple[str, int]]:
    """Randomly choose which MECA packages to scan."""
    return random.Random(seed).sample(mecas, min(scan_size, len(mecas)))


###############################################################################
# Step 3: range-read the JATS XML out of each MECA zip


def _jats_member(zf: zipfile.ZipFile) -> zipfile.ZipInfo | None:
    xmls = [
        info
        for info in zf.infolist()
        if info.filename.startswith("content/")
        and info.filename.endswith(".xml")
        and info.filename.count("/") == 1
    ]
    return max(xmls, key=lambda info: info.file_size) if xmls else None


def fetch_jats(key: str, size: int, cache_dir: Path) -> bytes | None:
    """Fetch and cache one MECA's JATS XML (gzip), reading only the bytes it needs."""
    xml_dir = cache_dir / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    xml_path = xml_dir / f"{utils.safe_name(key)}.xml.gz"
    if xml_path.exists():
        return gzip.decompress(xml_path.read_bytes())

    raw = io.BufferedReader(utils.S3RangeFile(BUCKET, key, size), buffer_size=RANGE_BLOCK_BYTES)
    try:
        with zipfile.ZipFile(raw) as zf:
            member = _jats_member(zf)
            if member is None:
                return None
            xml = zf.read(member)
    except zipfile.BadZipFile:
        return None
    utils.write_atomic(xml_path, gzip.compress(xml))
    return xml


###############################################################################
# Step 4: scan


def _first_text(root: Any, tag: str, **attrs: str) -> str | None:
    for el in root.iter():
        if jats.tag_name(el) == tag and all(el.get(k) == v for k, v in attrs.items()):
            text = " ".join("".join(el.itertext()).split())
            if text:
                return text
    return None


def _article_fields(root: Any) -> dict[str, Any]:
    year: int | None = None
    for el in root.iter():
        if jats.tag_name(el) == "pub-date":
            value = jats.child_text(el, "year")
            if value.isdigit():
                year = int(value)
                break
    body = next((el for el in root.iter() if jats.tag_name(el) == "body"), None)
    n_paragraphs = (
        sum(1 for el in body.iter() if jats.tag_name(el) == "p") if body is not None else 0
    )
    return {
        "doi": utils.clean_doi(_first_text(root, "article-id", **{"pub-id-type": "doi"})),
        "article_version": _first_text(root, "article-version"),
        "pub_year": year,
        "subject": _first_text(root, "subj-group", **{"subj-group-type": "hwp-journal-coll"}),
        "has_body": body is not None,
        "n_body_paragraphs": n_paragraphs,
    }


def _scan_one(
    key: str, size: int, cache_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    article: dict[str, Any] = {
        "meca_key": key,
        "meca_bytes": size,
        "folder": key.rsplit("/", 1)[0],
        "doi": None,
        "article_version": None,
        "pub_year": None,
        "subject": None,
        "has_body": None,
        "n_body_paragraphs": None,
        "n_github_hits": 0,
        "n_parsed_repos": 0,
        "fetch_ok": False,
    }
    try:
        xml = fetch_jats(key, size, cache_dir)
    except Exception:
        xml = None
    root = jats.parse_xml(xml) if xml is not None else None
    if root is None:
        return article, []

    article.update(_article_fields(root), fetch_ok=True)
    hits = [
        {"meca_key": key, "doi": article["doi"], **parsed}
        for parsed in utils.parse_links(jats.extract_github_links(root))
    ]
    article["n_github_hits"] = len(hits)
    article["n_parsed_repos"] = len(
        {h["repo_identifier"] for h in hits if h["parse_status"] == "ok"}
    )
    return article, hits


def scan(
    listing_file: str,
    cache_dir: Path,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan a random set of MECA packages; return one table of articles and one of hits."""
    frame = scan_frame(load_listing(listing_file), scan_size, seed)
    print(f"MECA packages to scan: {len(frame)}")

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as executor:
        results = list(
            tqdm(
                executor.map(lambda ks: _scan_one(ks[0], ks[1], cache_dir), frame),
                total=len(frame),
                desc="Scanning bioRxiv MECAs",
            )
        )
    articles_df = pl.DataFrame([a for a, _ in results], schema=ARTICLES_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)

    print(f"Scanned: {len(articles_df)}; fetched ok: {articles_df['fetch_ok'].sum()}")
    print(f"With a body: {articles_df['has_body'].sum()}")
    print(f"With any GitHub hit: {(articles_df['n_github_hits'] > 0).sum()}")
    print(f"With a parsed GitHub repo: {(articles_df['n_parsed_repos'] > 0).sum()}")
    print(f"GitHub hits: {len(hits_df)}")
    return articles_df, hits_df


###############################################################################
# Step 5: published DOIs from the bioRxiv API


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=4)
def _api_details(doi: str) -> list[dict[str, Any]]:
    response = requests.get(f"{BIORXIV_API}/{SERVER}/{doi}", timeout=API_TIMEOUT_SECONDS)
    response.raise_for_status()
    collection = response.json().get("collection") or []
    return collection if isinstance(collection, list) else []


def fetch_published_dois(dois: list[str], cache_dir: Path | None) -> dict[str, str | None]:
    """Return each preprint DOI's published journal DOI, or None if not published (yet)."""

    def _one(doi: str) -> str | None:
        path = cache_dir / "api" / f"{utils.safe_name(doi)}.pkl" if cache_dir else None
        records = utils.run_cached(path, lambda: _api_details(doi))
        published = [
            r.get("published") for r in records if r.get("published") not in (None, "", "NA")
        ]
        return utils.clean_doi(published[-1]) if published else None

    with ThreadPoolExecutor(max_workers=API_WORKERS) as executor:
        results = list(
            tqdm(executor.map(_one, dois), total=len(dois), desc="bioRxiv API published DOIs")
        )
    return dict(zip(dois, results, strict=True))


###############################################################################
# Step 6: sample, build pairs, drop pairs already in RS-Graph


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample preprints with a parsed repo and return one row per new (doi, repo) pair."""
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    # One MECA per preprint: the highest version scanned
    eligible = (
        articles_df.filter(
            pl.col("fetch_ok")
            & pl.col("doi").is_not_null()
            & pl.col("meca_key").is_in(ok_hits["meca_key"].implode())
        )
        .sort("doi", "article_version", "meca_key")
        .unique(subset=["doi"], keep="last", maintain_order=True)
    )
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    print(f"Eligible preprints: {len(eligible)}; sampled: {len(sampled)}")

    pairs = (
        ok_hits.drop("doi")
        .join(sampled.select("meca_key", "doi"), on="meca_key")
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("meca_key").first(),
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("section").unique().sort().alias("sections"),
            pl.len().alias("n_mentions"),
            pl.col("context").alias("contexts"),
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")

    published = fetch_published_dois(sorted(set(pairs["doi"].to_list())), cache_dir)
    pairs = pairs.with_columns(
        pl.col("doi")
        .replace_strict(published, default=None, return_dtype=pl.String)
        .alias("published_doi")
    )

    pairs = utils.add_primary_and_alternate_dois(pairs)
    kept = utils.drop_pairs_already_in_rs_graph(pairs)

    stats = {
        "scanned_mecas": len(articles_df),
        "eligible_preprints": len(eligible),
        "sampled_preprints": len(sampled),
        "candidate_pairs": len(pairs),
        "pairs_with_published_doi": int(pairs["published_doi"].is_not_null().sum()),
        "dropped_existing": len(pairs) - len(kept),
    }
    return kept, stats


###############################################################################
# Step 7: enrich and build ARMM input text (author-developer matching skipped)


def prepare_pairs(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, int], list[types.ErrorResult]]:
    """Sample, dedup and enrich pairs; return them with the ARMM input text, ready to score."""
    pairs, stats = sample_articles(articles_df, hits_df, sample_size, seed, cache_dir)
    enrichment = utils.enrich_pairs(
        pairs, SOURCE_NAME, github_tokens_file, open_alex_tokens_file, cache_dir
    )
    # The text goes to EC2 (or a GPU) for scoring, where the enrichment objects are not needed
    texts = {key: utils.armm_input_text(p) for key, p in enrichment.armm_inputs.items()}
    table = utils.add_column_by_pair(enrichment.table, "armm_text", texts, pl.String)
    stats["enriched_pairs"] = len(texts)
    return table, stats, enrichment.errors


###############################################################################
# Step 8: score and attach


def attach_scores(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Add the ARMM columns from (doi, repo_identifier, label, score) rows scored elsewhere."""
    by_pair = {
        (row["doi"], row["repo_identifier"]): (row["label"], row["score"])
        for row in scores.to_dicts()
    }
    return utils.add_armm_columns(table, by_pair)


def run_sample(
    listing_file: str,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[types.ErrorResult]]:
    """Run every step in one process; the sample run split them between EC2 and the Mac."""
    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    articles_df, hits_df = scan(listing_file, cache_path, scan_size, seed)
    table, sample_stats, errors = prepare_pairs(
        articles_df,
        hits_df,
        sample_size,
        seed,
        github_tokens_file,
        open_alex_tokens_file,
        cache_path,
    )
    if stats is not None:
        stats.update(sample_stats)
    ready = table.filter(pl.col("armm_text").is_not_null())
    texts = {(row["doi"], row["repo_identifier"]): row["armm_text"] for row in ready.to_dicts()}
    return utils.add_armm_columns(table, utils.score_armm(texts)), articles_df, hits_df, errors


###############################################################################
# Step 9: the annotation sheet


def make_annotation_sheet(
    scored_path: str = "../rs-graph-biorxiv/outputs/biorxiv-github-pairs-scored.parquet",
    hits_path: str = "../rs-graph-biorxiv/outputs/ec2-scan/biorxiv-github-hits.parquet",
    review_dir: str = "../rs-graph-biorxiv/review",
) -> pl.DataFrame:
    """Write Eva's link-location sheet for matched pairs; return taken and pool counts."""
    matched = pl.read_parquet(scored_path).filter(
        pl.col("enrichment_ok") & (pl.col("armm_label") == "match")
    )
    pairs = utils.drop_pairs_already_in_rs_graph(
        utils.add_primary_and_alternate_dois(matched)
    ).with_columns(
        pl.col("meca_key").alias("article_id"),
        ("https://www.biorxiv.org/content/" + pl.col("doi")).alias("article_url"),
    )
    hits = pl.read_parquet(hits_path).rename({"meca_key": "article_id"})
    return annotation_sheet.write_annotation_sheet(pairs, hits, "biorxiv", Path(review_dir))


###############################################################################
# Step 10: the dataset


def get_dataset(
    listing_file: str = "cache/bucket-listing.txt",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return pairs at >= 0.9994; the published DOI is primary, the preprint DOI alternate."""
    scored, _, _, errors = run_sample(
        listing_file=listing_file,
        sample_size=sample_size,
        scan_size=scan_size,
        seed=seed,
        github_tokens_file=github_tokens_file,
        open_alex_tokens_file=open_alex_tokens_file,
        cache_dir=cache_dir,
    )
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["primary_doi"],
            paper_extra_data={
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "published_doi": row["published_doi"],
                "preprint_doi": row["doi"],
                "alternate_doi": row["alternate_doi"],
                "meca_key": row["meca_key"],
            },
        )
        for row in scored.filter(pl.col("pass_09994")).to_dicts()
    ]
    print(f"Total matched at >= {utils.ARMM_THRESHOLD}: {len(pairs)}")
    print(f"Total errored: {len(errors)}")
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=errors)
