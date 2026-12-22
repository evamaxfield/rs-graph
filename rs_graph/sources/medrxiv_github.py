#!/usr/bin/env python

"""GitHub links in medRxiv full-text JATS XML (S3 MECA archives), scored with the ARMM."""

from __future__ import annotations

import gzip
import io
import json
import random
import re
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from pathlib import Path
from typing import Any

import backoff
import boto3
import polars as pl
import requests
from botocore.config import Config
from sci_soft_models import binary_article_repo_em
from tqdm import tqdm

from .. import types
from . import pwc_unofficial
from .pmc_github import (
    ARMM_THRESHOLD,
    AVAILABILITY_SECTIONS,
    _clean_doi,
    _extract_from_root,
    _parse_xml,
    _xml_doi_and_year,
    parse_links,
)

###############################################################################

SOURCE_NAME = "medrxiv-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
BUCKET = "medrxiv-src-monthly"
S3_REGION = "us-east-1"
S3_PREFIXES = ("Current_Content/", "Back_Content/")
API_URL = "https://api.biorxiv.org/details/medrxiv/2019-01-01/2026-12-31"
API_PAGE_SIZE = 100
API_DOI_URL = "https://api.biorxiv.org/details/medrxiv"
API_DOI_WORKERS = 4
API_PAUSE_SECONDS = 0.2
API_TIMEOUT_SECONDS = 60
SCAN_WORKERS = 64
S3_POOL_CONNECTIONS = 10
BUFFER_SIZE = 1 << 16
XML_MEMBER_PATTERN = re.compile(r"^content/[^/]+\.xml$")
DIGIT_XML_MEMBER_PATTERN = re.compile(r"^content/\d+\.xml$")

PairKey = tuple[str, str]

OBJECTS_SCHEMA: dict[str, Any] = {
    "key": pl.String,
    "size": pl.Int64,
    "last_modified": pl.Datetime("us"),
}
ARTICLES_SCHEMA: dict[str, Any] = {
    "key": pl.String,
    "last_modified": pl.Datetime("us"),
    "doi": pl.String,
    "pub_year": pl.Int64,
    "xml_bytes": pl.Int64,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
    "fetch_ok": pl.Boolean,
    "error": pl.String,
}
HITS_SCHEMA: dict[str, Any] = {
    "key": pl.String,
    "doi": pl.String,
    "url": pl.String,
    "section": pl.String,
    "element_tag": pl.String,
    "context": pl.String,
    "parse_status": pl.String,
    "repo_owner": pl.String,
    "repo_name": pl.String,
    "repo_identifier": pl.String,
}
METADATA_SCHEMA: dict[str, Any] = {
    "doi": pl.String,
    "latest_version": pl.Int64,
    "first_posted_date": pl.Date,
    "latest_date": pl.Date,
    "category": pl.String,
    "published_doi": pl.String,
}

###############################################################################
# Step 1: list the bucket

_thread_local = threading.local()


def _s3_client() -> Any:
    if not hasattr(_thread_local, "s3"):
        config = Config(
            max_pool_connections=S3_POOL_CONNECTIONS,
            retries={"max_attempts": 10, "mode": "adaptive"},
        )
        _thread_local.s3 = boto3.client("s3", region_name=S3_REGION, config=config)
    return _thread_local.s3


def list_meca_objects(cache_dir: Path) -> pl.DataFrame:
    """List every .meca object (key, size, last_modified), cached as parquet."""
    cache_path = Path(cache_dir) / "meca_objects.parquet"
    if cache_path.exists():
        return pl.read_parquet(cache_path)

    rows: list[dict[str, Any]] = []
    paginator = _s3_client().get_paginator("list_objects_v2")
    for prefix in S3_PREFIXES:
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, RequestPayer="requester"):
            rows.extend(
                {
                    "key": obj["Key"],
                    "size": obj["Size"],
                    "last_modified": obj["LastModified"].astimezone(UTC).replace(tzinfo=None),
                }
                for obj in page.get("Contents", [])
                if obj["Key"].endswith(".meca")
            )
    objects = pl.DataFrame(rows, schema=OBJECTS_SCHEMA).sort("key")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    objects.write_parquet(cache_path)
    print(f"MECA objects: {len(objects)}; total GB: {objects['size'].sum() / 1e9:.1f}")
    return objects


###############################################################################
# Step 2: read only the XML member of a MECA zip with ranged GETs


class _S3RangeFile(io.RawIOBase):
    """Seekable read-only view of an S3 object, fetched with ranged GETs."""

    def __init__(self, key: str, size: int) -> None:
        self._key = key
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        if self._pos >= self._size:
            return 0
        end = min(self._pos + len(buffer), self._size) - 1
        response = _s3_client().get_object(
            Bucket=BUCKET,
            Key=self._key,
            Range=f"bytes={self._pos}-{end}",
            RequestPayer="requester",
        )
        data = response["Body"].read()
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


def read_meca_xml(key: str, size: int) -> bytes | None:
    """Read the article JATS XML out of one MECA zip; None if it has no article XML."""
    raw = io.BufferedReader(_S3RangeFile(key, size), buffer_size=BUFFER_SIZE)
    with zipfile.ZipFile(raw) as zf:
        names = [n for n in zf.namelist() if XML_MEMBER_PATTERN.match(n)]
        digit_names = [n for n in names if DIGIT_XML_MEMBER_PATTERN.match(n)]
        chosen = digit_names or names
        return zf.read(chosen[0]) if chosen else None


###############################################################################
# Step 3: scan


def _xml_path(key: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / "xml" / f"{key.replace('/', '__')}.xml.gz"


def _cached_xml(key: str, size: int, cache_dir: Path) -> bytes | None:
    path = _xml_path(key, cache_dir)
    if path.exists():
        return gzip.decompress(path.read_bytes())
    xml = read_meca_xml(key, size)
    if xml is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_bytes(gzip.compress(xml))
        tmp_path.replace(path)
    return xml


def _scan_one(
    row: dict[str, Any], cache_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    article: dict[str, Any] = {
        "key": row["key"],
        "last_modified": row["last_modified"],
        "doi": None,
        "pub_year": None,
        "xml_bytes": None,
        "n_github_hits": 0,
        "n_parsed_repos": 0,
        "fetch_ok": False,
        "error": None,
    }
    try:
        xml = _cached_xml(row["key"], row["size"], cache_dir)
        if xml is None:
            article["error"] = "no article xml in meca"
            return article, []
        article["xml_bytes"] = len(xml)
        root = _parse_xml(xml)
        if root is None:
            article["error"] = "xml parse failed"
            return article, []
        xml_doi, article["pub_year"] = _xml_doi_and_year(root)
        article["doi"] = _clean_doi(xml_doi)
        hits = [
            {"key": row["key"], "doi": article["doi"], **parsed}
            for parsed in parse_links(_extract_from_root(root))
        ]
        article["fetch_ok"] = True
        article["n_github_hits"] = len(hits)
        article["n_parsed_repos"] = len(
            {h["repo_identifier"] for h in hits if h["parse_status"] == "ok"}
        )
        return article, hits
    except Exception as e:
        article["fetch_ok"] = False
        article["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}"
        return article, []


def scan(
    objects_df: pl.DataFrame,
    cache_dir: Path,
    workers: int = SCAN_WORKERS,
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan MECA XML for GitHub links; return one table of articles and one of link hits."""
    rows = objects_df.sort("key").to_dicts()
    if limit is not None:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    print(f"MECA files to scan: {len(rows)}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            tqdm(
                executor.map(lambda r: _scan_one(r, Path(cache_dir)), rows),
                total=len(rows),
                desc="Scanning medRxiv MECAs",
                mininterval=30,
            )
        )
    articles_df = pl.DataFrame([a for a, _ in results], schema=ARTICLES_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)
    return articles_df, hits_df


def dedupe_versions(
    articles_df: pl.DataFrame, hits_df: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep one MECA per DOI (latest last_modified); articles without a DOI are kept."""
    with_doi = (
        articles_df.filter(pl.col("doi").is_not_null())
        .sort("last_modified", "key")
        .group_by("doi", maintain_order=True)
        .last()
    )
    kept = pl.concat(
        [with_doi.select(articles_df.columns), articles_df.filter(pl.col("doi").is_null())]
    )
    kept_hits = hits_df.filter(pl.col("key").is_in(kept["key"].implode()))
    return kept, kept_hits


###############################################################################
# Step 4: medRxiv API metadata


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=8)
def _get_page(cursor: int) -> dict[str, Any]:
    response = requests.get(f"{API_URL}/{cursor}", timeout=API_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=8)
def _get_doi_records(doi: str, cache_dir: Path) -> list[dict[str, Any]]:
    path = Path(cache_dir) / "api_doi" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', doi)}.json"
    if path.exists():
        return json.loads(path.read_text())
    response = requests.get(f"{API_DOI_URL}/{doi}", timeout=API_TIMEOUT_SECONDS)
    response.raise_for_status()
    records = response.json().get("collection", [])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records))
    return records


def fetch_medrxiv_metadata(cache_dir: Path, dois: list[str] | None = None) -> pl.DataFrame:
    """One row per DOI from the latest version in the medRxiv API; pages cached as JSON.

    With `dois`, query only those DOIs (the full listing pages hold 30 records at ~3 s each).
    """
    cache_path = Path(cache_dir) / "medrxiv_api_details.parquet"
    if dois is None and cache_path.exists():
        return pl.read_parquet(cache_path)

    records: list[dict[str, Any]] = []
    if dois is not None:
        with ThreadPoolExecutor(max_workers=API_DOI_WORKERS) as executor:
            for doi_records in tqdm(
                executor.map(lambda d: _get_doi_records(d, cache_dir), dois),
                total=len(dois),
                desc="medRxiv API by DOI",
                mininterval=30,
            ):
                records.extend(doi_records)
    api_dir = Path(cache_dir) / "api"
    api_dir.mkdir(parents=True, exist_ok=True)
    cursor = 0
    total = None
    while dois is None and (total is None or cursor < total):
        page_path = api_dir / f"page_{cursor:07d}.json"
        if page_path.exists():
            page = json.loads(page_path.read_text())
        else:
            page = _get_page(cursor)
            page_path.write_text(json.dumps(page))
            time.sleep(API_PAUSE_SECONDS)
        total = int(page["messages"][0]["total"])
        collection = page.get("collection", [])
        if not collection:
            break
        records.extend(collection)
        cursor += len(collection)
        if len(records) % (API_PAGE_SIZE * 100) < len(collection):
            print(f"API records fetched: {len(records)} / {total}")

    raw = pl.DataFrame(
        [
            {
                "doi": r.get("doi"),
                "version": r.get("version"),
                "date": r.get("date"),
                "category": r.get("category"),
                "published": r.get("published"),
            }
            for r in records
        ],
        schema=dict.fromkeys(("doi", "version", "date", "category", "published"), pl.String),
    ).with_columns(
        pl.col("doi").str.to_lowercase(),
        pl.col("version").cast(pl.Int64, strict=False),
        pl.col("date").str.to_date(strict=False),
    )
    metadata = (
        raw.sort("doi", "version")
        .group_by("doi", maintain_order=True)
        .agg(
            pl.col("version").last().alias("latest_version"),
            pl.col("date").min().alias("first_posted_date"),
            pl.col("date").last().alias("latest_date"),
            pl.col("category").last(),
            pl.col("published").last().alias("published_doi"),
        )
        .with_columns(
            pl.when(pl.col("published_doi").is_in(["NA", ""]))
            .then(None)
            .otherwise(pl.col("published_doi").str.to_lowercase())
            .alias("published_doi")
        )
        .select(list(METADATA_SCHEMA))
    )
    if dois is None:
        metadata.write_parquet(cache_path)
    print(f"medRxiv API records: {len(records)}; unique DOIs: {len(metadata)}")
    return metadata


###############################################################################
# Step 5: sample and build pairs


def _existing_pairs(rs_graph_full_dir: str) -> pl.DataFrame:
    full_dir = Path(rs_graph_full_dir)
    documents = pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"]).rename(
        {"id": "document_id"}
    )
    repositories = pl.read_parquet(
        full_dir / "repository.parquet", columns=["id", "owner", "name"]
    ).rename({"id": "repository_id"})
    links = pl.read_parquet(
        full_dir / "document_repository_link.parquet", columns=["document_id", "repository_id"]
    )
    return (
        links.join(documents, on="document_id")
        .join(repositories, on="repository_id")
        .select(
            pl.col("doi").str.to_lowercase(),
            (pl.col("owner") + "/" + pl.col("name"))
            .str.to_lowercase()
            .alias("repo_identifier"),
        )
        .unique()
    )


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    metadata_df: pl.DataFrame | None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample articles with a parsed repo and return one row per new (doi, repo) pair."""
    full_dir = rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    eligible = articles_df.filter(
        pl.col("fetch_ok")
        & pl.col("doi").is_not_null()
        & pl.col("key").is_in(ok_hits["key"].implode())
    ).sort("key")
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    print(f"Eligible articles: {len(eligible)}; sampled: {len(sampled)}")
    if metadata_df is None:
        metadata_df = fetch_medrxiv_metadata(
            Path(cache_dir or "cache"), sorted(sampled["doi"].unique().to_list())
        )

    pairs = (
        ok_hits.drop("doi")
        .join(sampled.select("key", "doi"), on="key")
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("key").first(),
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("section").unique().sort().alias("sections"),
            pl.len().alias("n_mentions"),
            pl.col("context").alias("contexts"),
            pl.col("section")
            .is_in(list(AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
        .join(
            metadata_df.select("doi", "published_doi", "category", "first_posted_date"),
            on="doi",
            how="left",
        )
    )
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")

    kept = pwc_unofficial.drop_existing_rs_graph_pairs(pairs, full_dir)
    existing = _existing_pairs(full_dir)
    kept_published = kept.join(
        existing.rename({"doi": "published_doi"}),
        on=["published_doi", "repo_identifier"],
        how="anti",
    ).with_columns(
        pl.col("published_doi")
        .is_in(existing["doi"].implode())
        .fill_null(False)
        .alias("published_doi_in_rs_graph")
    )
    stats = {
        "eligible_articles": len(eligible),
        "sampled_articles": len(sampled),
        "candidate_pairs": len(pairs),
        "dropped_existing_preprint_doi": len(pairs) - len(kept),
        "dropped_existing_published_doi": len(kept) - len(kept_published),
    }
    return kept_published, stats


###############################################################################
# Step 6: enrich and score


def enrich(
    pairs_df: pl.DataFrame,
    github_tokens_file: str,
    open_alex_tokens_file: str,
    cache_dir: Path,
) -> tuple[
    pl.DataFrame,
    dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    list[types.ErrorResult],
]:
    """Fetch OpenAlex and GitHub data per pair and build ARMM inputs."""
    cache_path = Path(cache_dir)
    pair_rows = pairs_df.to_dicts()

    articles = pwc_unofficial._fetch_articles(
        sorted({row["doi"] for row in pair_rows}), open_alex_tokens_file, cache_path
    )
    retry_dois = sorted(
        {
            row["published_doi"]
            for row in pair_rows
            if row["published_doi"] and isinstance(articles[row["doi"]], types.ErrorResult)
        }
    )
    published_articles = (
        pwc_unofficial._fetch_articles(retry_dois, open_alex_tokens_file, cache_path)
        if retry_dois
        else {}
    )
    repos = pwc_unofficial._fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in pair_rows}),
        github_tokens_file,
        cache_path,
    )

    errors: dict[PairKey, types.ErrorResult] = {}
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair] = {}
    enriched: dict[PairKey, dict[str, Any]] = {}
    doi_used: dict[PairKey, str] = {}
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        article_result = articles[row["doi"]]
        doi_used[key] = "preprint"
        if isinstance(article_result, types.ErrorResult) and row["published_doi"]:
            retry = published_articles.get(row["published_doi"])
            if retry is not None and not isinstance(retry, types.ErrorResult):
                article_result = retry
                doi_used[key] = "published"
        repo_result = repos[row["repo_identifier"]]
        if isinstance(article_result, types.ErrorResult):
            errors[key] = article_result
        elif isinstance(repo_result, types.ErrorResult):
            errors[key] = repo_result
        else:
            try:
                armm_inputs[key] = pwc_unofficial._build_armm_input(article_result, repo_result)
                fields = pwc_unofficial._enriched_fields(
                    {"arxiv_id": ""}, article_result, repo_result
                )
                fields.pop("readme_mentions_arxiv_id", None)
                enriched[key] = fields
            except Exception as e:
                errors[key] = types.ErrorResult(
                    source=SOURCE_NAME,
                    step="build-model-inputs",
                    identifier=f"{key[0]} {key[1]}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
    print(f"Enriched ok: {len(enriched)}; enrichment errors: {len(errors)}")

    rows: list[dict[str, Any]] = []
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        error = errors.get(key)
        rows.append(
            {
                **row,
                "enrichment_ok": key in enriched,
                "error_step": error.step if error else None,
                "openalex_doi_used": doi_used[key],
                **enriched.get(key, {}),
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None), armm_inputs, list(errors.values())


def score(
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    use_coiled: bool = False,
) -> dict[PairKey, dict[str, Any]]:
    """Score pairs with the ARMM; key -> label, confidence, model_name, model_version."""
    if not armm_inputs:
        return {}
    return pwc_unofficial.score_pairs(armm_inputs, {}, use_coiled)["armm"]


###############################################################################
# DOIs and annotation sheets

ANNOTATION_SEED = 20261222
ANNOTATION_ROWS = 40
ANNOTATION_BAND_ROWS = 20
ANNOTATION_BANDS = (
    ("0.999-0.9994", 0.999, ARMM_THRESHOLD),
    ("0.99-0.999", 0.99, 0.999),
)
ANNOTATION_COLUMNS = [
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


def primary_and_alternate_doi(
    preprint_doi: str, published_doi: str | None
) -> tuple[str, str | None]:
    """Return (primary, alternate): the published DOI leads when there is one."""
    if published_doi:
        return published_doi, preprint_doi
    return preprint_doi, None


def _annotation_rows(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    rows = []
    for i, row in enumerate(df.to_dicts(), start=1):
        primary, alternate = primary_and_alternate_doi(row["doi"], row["published_doi"])
        date = row["publication_date"] if alternate else row["first_posted_date"]
        rows.append(
            {
                "pair_id": f"{prefix}{i:03d}",
                "primary_doi": primary,
                "alternate_doi": alternate or "",
                "doi_url": f"https://doi.org/{primary}",
                "article_url": f"https://www.medrxiv.org/content/{row['doi']}",
                "title": row["openalex_title"] or "",
                "year": str((date or row["first_posted_date"]).year),
                "repo_url": row["repo_url"],
                "original_link_url": row["url"],
                "link_sections": "; ".join(row["sections"]),
                "link_context": " | ".join(row["contexts"]),
                "label": "",
                "notes": "",
                "confidence": row["armm_confidence"],
                "band": row["band"],
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def make_annotation_sheets(
    scored_df: pl.DataFrame, review_dir: Path, seed: int = ANNOTATION_SEED
) -> dict[str, int]:
    """Write two blind 40-row sheets (passing pairs; availability pairs below 0.9994) and keys.

    Labels: own code / used or cited / unclear. Returns the row count per band.
    """
    review_dir.mkdir(parents=True, exist_ok=True)
    confidence = pl.col("armm_confidence")
    matched = scored_df.filter(
        (pl.col("armm_label") == "match") & confidence.is_not_null()
    ).sort("doi", "repo_identifier")

    passing = matched.filter(confidence >= ARMM_THRESHOLD)
    sheet1 = passing.sample(min(ANNOTATION_ROWS, len(passing)), seed=seed).with_columns(
        pl.lit(">=0.9994").alias("band")
    )
    counts = {">=0.9994": len(sheet1)}

    availability = matched.filter(pl.col("in_availability_statement"))
    band_frames = []
    for band, low, high in ANNOTATION_BANDS:
        in_band = availability.filter((confidence >= low) & (confidence < high))
        taken = in_band.sample(min(ANNOTATION_BAND_ROWS, len(in_band)), seed=seed)
        band_frames.append(taken.with_columns(pl.lit(band).alias("band")))
        counts[band] = len(taken)
    sheet2 = pl.concat(band_frames).sample(fraction=1.0, shuffle=True, seed=seed)

    for name, frame, prefix in (
        ("sheet1-general-40", sheet1, "mx-g"),
        ("sheet2-availability-40", sheet2, "mx-a"),
    ):
        rows = _annotation_rows(frame, prefix)
        rows.select(ANNOTATION_COLUMNS).write_csv(
            review_dir / f"eva-annotation-medrxiv-{name}.csv"
        )
        rows.select("pair_id", "confidence", "band").write_csv(
            review_dir / f"eva-annotation-medrxiv-{name}-key.csv"
        )
    return counts


###############################################################################


def get_dataset(
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    use_coiled: bool = False,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
    cache_dir: str | None = None,
    scan_limit: int | None = None,
    workers: int = SCAN_WORKERS,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every sampled pair the ARMM matches at confidence >= 0.9994."""
    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    objects = list_meca_objects(cache_path)
    articles, hits = scan(objects, cache_path, workers, scan_limit, seed)
    articles, hits = dedupe_versions(articles, hits)
    pairs, _ = sample_articles(
        articles, hits, None, sample_size, seed, rs_graph_full_dir, cache_path
    )
    enriched, armm_inputs, errors = enrich(
        pairs, github_tokens_file, open_alex_tokens_file, cache_path
    )
    scores = score(armm_inputs, use_coiled)

    results = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=dois[0],
            paper_extra_data={
                "primary_doi": dois[0],
                "alternate_doi": dois[1],
                "medrxiv_preprint_doi": row["doi"],
                "armm_confidence": scores[key]["confidence"],
                "armm_model_name": scores[key]["model_name"],
                "armm_model_version": scores[key]["model_version"],
                "medrxiv_published_doi": row["published_doi"],
                "meca_key": row["key"],
            },
        )
        for row in enriched.to_dicts()
        if (key := (row["doi"], row["repo_identifier"])) in scores
        and scores[key]["label"] == "match"
        and scores[key]["confidence"] >= ARMM_THRESHOLD
        and (dois := primary_and_alternate_doi(row["doi"], row["published_doi"]))
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(results)}")
    print(f"Total errored: {len(errors)}")

    return types.SuccessAndErroredResultsLists(
        successful_results=results, errored_results=errors
    )
