#!/usr/bin/env python

"""GitHub links in bioRxiv preprint JATS XML (MECA packages on S3), scored with the ARMM."""

from __future__ import annotations

import gzip
import io
import random
import threading
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import requests
from tqdm import tqdm

from .. import types
from . import pmc_github, pwc_unofficial

###############################################################################

SOURCE_NAME = "biorxiv-github"
SERVER = "biorxiv"
BUCKET = "biorxiv-src-monthly"
BUCKET_REGION = "us-east-1"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_SCAN_SIZE = 8000
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
FETCH_WORKERS = 32
RANGE_BLOCK_BYTES = 256 * 1024
BIORXIV_API = "https://api.biorxiv.org/details"
API_WORKERS = 4
API_TIMEOUT_SECONDS = 30

PairKey = tuple[str, str]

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
HITS_SCHEMA: dict[str, Any] = {
    "meca_key": pl.String,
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


_thread_local = threading.local()


def _s3_client() -> Any:
    if not hasattr(_thread_local, "s3"):
        import boto3

        _thread_local.s3 = boto3.client("s3", region_name=BUCKET_REGION)
    return _thread_local.s3


class S3RangeFile(io.RawIOBase):
    """A seekable read-only file over one requester-pays S3 object."""

    def __init__(self, key: str, size: int, bucket: str = BUCKET) -> None:
        self.key, self.size, self.bucket, self.pos = key, size, bucket, 0
        self.n_requests = 0

    def seekable(self) -> bool:
        """Report that seeking is supported."""
        return True

    def readable(self) -> bool:
        """Report that reading is supported."""
        return True

    def tell(self) -> int:
        """Return the current offset."""
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move to an offset, as io does."""
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer: Any) -> int:
        """Fill the buffer with one ranged read."""
        n = len(buffer)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        data = self._get(self.pos, end)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)

    @backoff.on_exception(backoff.expo, Exception, max_tries=4)
    def _get(self, start: int, end: int) -> bytes:
        self.n_requests += 1
        response = _s3_client().get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={start}-{end}",
            RequestPayer="requester",
        )
        return response["Body"].read()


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
    xml_path = xml_dir / f"{pwc_unofficial._safe_name(key)}.xml.gz"
    if xml_path.exists():
        return gzip.decompress(xml_path.read_bytes())

    raw = io.BufferedReader(S3RangeFile(key, size), buffer_size=RANGE_BLOCK_BYTES)
    try:
        with zipfile.ZipFile(raw) as zf:
            member = _jats_member(zf)
            if member is None:
                return None
            xml = zf.read(member)
    except zipfile.BadZipFile:
        return None
    tmp_path = xml_path.with_suffix(".tmp")
    tmp_path.write_bytes(gzip.compress(xml))
    tmp_path.replace(xml_path)
    return xml


###############################################################################
# Step 4: scan


def _first_text(root: Any, tag: str, **attrs: str) -> str | None:
    for el in root.iter():
        if pmc_github._local(el) == tag and all(el.get(k) == v for k, v in attrs.items()):
            text = " ".join("".join(el.itertext()).split())
            if text:
                return text
    return None


def _article_fields(root: Any) -> dict[str, Any]:
    year: int | None = None
    for el in root.iter():
        if pmc_github._local(el) == "pub-date":
            value = pmc_github._child_text(el, "year")
            if value.isdigit():
                year = int(value)
                break
    body = next((el for el in root.iter() if pmc_github._local(el) == "body"), None)
    n_paragraphs = (
        sum(1 for el in body.iter() if pmc_github._local(el) == "p") if body is not None else 0
    )
    return {
        "doi": pmc_github._clean_doi(_first_text(root, "article-id", **{"pub-id-type": "doi"})),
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
    root = pmc_github._parse_xml(xml) if xml is not None else None
    if root is None:
        return article, []

    article.update(_article_fields(root), fetch_ok=True)
    hits = [
        {"meca_key": key, "doi": article["doi"], **parsed}
        for parsed in pmc_github.parse_links(pmc_github._extract_from_root(root))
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
        path = (
            cache_dir / "api" / f"{pwc_unofficial._safe_name(doi)}.pkl" if cache_dir else None
        )
        records = pwc_unofficial._run_cached(path, lambda: _api_details(doi))
        published = [
            r.get("published") for r in records if r.get("published") not in (None, "", "NA")
        ]
        return pmc_github._clean_doi(published[-1]) if published else None

    with ThreadPoolExecutor(max_workers=API_WORKERS) as executor:
        results = list(
            tqdm(executor.map(_one, dois), total=len(dois), desc="bioRxiv API published DOIs")
        )
    return dict(zip(dois, results, strict=True))


###############################################################################
# Step 6: sample, build pairs, drop pairs already in RS-Graph


def _existing_pairs(full_dir: Path) -> pl.DataFrame:
    documents = pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"])
    repositories = pl.read_parquet(
        full_dir / "repository.parquet", columns=["id", "owner", "name"]
    )
    links = pl.read_parquet(
        full_dir / "document_repository_link.parquet", columns=["document_id", "repository_id"]
    )
    return (
        links.join(
            documents.select(
                pl.col("id").alias("document_id"), pl.col("doi").str.to_lowercase()
            ),
            on="document_id",
        )
        .join(
            repositories.select(
                pl.col("id").alias("repository_id"),
                (pl.col("owner") + "/" + pl.col("name"))
                .str.to_lowercase()
                .alias("repo_identifier"),
            ),
            on="repository_id",
        )
        .select("doi", "repo_identifier")
        .unique()
    )


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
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
            pl.col("section")
            .is_in(list(pmc_github.AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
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

    full_dir = Path(rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR)
    existing = _existing_pairs(full_dir)
    existing_published = existing.rename({"doi": "published_doi"}).with_columns(
        pl.lit(True).alias("published_pair_in_rs_graph")
    )
    pairs = pairs.join(
        existing_published, on=["published_doi", "repo_identifier"], how="left"
    ).with_columns(pl.col("published_pair_in_rs_graph").fill_null(False))
    kept = pairs.join(existing, on=["doi", "repo_identifier"], how="anti")
    dropped_preprint = len(pairs) - len(kept)
    dropped_published = int(kept["published_pair_in_rs_graph"].sum())
    kept = kept.filter(~pl.col("published_pair_in_rs_graph"))
    print(
        f"Dropped as already in RS-Graph: {dropped_preprint} by preprint DOI, "
        f"{dropped_published} by published DOI; remaining: {len(kept)}"
    )

    stats = {
        "scanned_mecas": len(articles_df),
        "eligible_preprints": len(eligible),
        "sampled_preprints": len(sampled),
        "candidate_pairs": len(pairs),
        "pairs_with_published_doi": int(pairs["published_doi"].is_not_null().sum()),
        "dropped_existing_preprint_doi": dropped_preprint,
        "dropped_existing_published_doi": dropped_published,
    }
    return kept, stats


###############################################################################
# Step 7: enrich and build ARMM input text (author-developer matching skipped)

ARMM_MODEL = "evamxb/binary-article-repo-em-clf-optimized"


def prepare_pairs(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, int], list[types.ErrorResult]]:
    """Sample, dedup and enrich pairs; return them with the ARMM input text, ready to score."""
    from sci_soft_models.binary_article_repo_em import main as armm_main

    pairs, stats = sample_articles(
        articles_df, hits_df, sample_size, seed, rs_graph_full_dir, cache_dir
    )
    pair_rows = pairs.to_dicts()
    articles = pwc_unofficial._fetch_articles(
        sorted({row["doi"] for row in pair_rows}), open_alex_tokens_file, cache_dir
    )
    repos = pwc_unofficial._fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in pair_rows}),
        github_tokens_file,
        cache_dir,
    )

    errors: dict[PairKey, types.ErrorResult] = {}
    rows: list[dict[str, Any]] = []
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        article_result = articles[row["doi"]]
        repo_result = repos[row["repo_identifier"]]
        fields: dict[str, Any] = {}
        text: str | None = None
        if isinstance(article_result, types.ErrorResult):
            errors[key] = article_result
        elif isinstance(repo_result, types.ErrorResult):
            errors[key] = repo_result
        else:
            try:
                armm_input = pwc_unofficial._build_armm_input(article_result, repo_result)
                text = armm_main._prepare_input(
                    article_details=armm_input.article_details,
                    repository_details=armm_input.repository_details,
                    model_choice="optimized",
                )
                fields = pwc_unofficial._enriched_fields(
                    {"arxiv_id": ""}, article_result, repo_result
                )
                fields.pop("readme_mentions_arxiv_id", None)
            except Exception as e:
                errors[key] = types.ErrorResult(
                    source=SOURCE_NAME,
                    step="build-model-inputs",
                    identifier=f"{key[0]} {key[1]}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
        error = errors.get(key)
        rows.append(
            {
                **row,
                "enrichment_ok": text is not None,
                "error_step": error.step if error else None,
                **fields,
                "armm_text": text,
            }
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    stats["enriched_pairs"] = int(table["enrichment_ok"].sum())
    print(f"Enriched ok: {stats['enriched_pairs']}; enrichment errors: {len(errors)}")
    return table, stats, list(errors.values())


###############################################################################
# Step 8: score and attach


def score_texts(texts: list[str], batch_size: int = 64) -> list[dict[str, Any]]:
    """Score ARMM input texts with the same pipeline call sci_soft_models makes."""
    from transformers import pipeline

    clf = pipeline("text-classification", model=ARMM_MODEL, trust_remote_code=True)
    out: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="ARMM batches"):
        out.extend(clf(texts[start : start + batch_size]))
    return out


def attach_scores(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Join (doi, repo_identifier, label, score) rows onto the prepared pairs."""
    from sci_soft_models.binary_article_repo_em import get_model_details

    details = get_model_details("optimized")
    joined = table.join(
        scores.select("doi", "repo_identifier", "label", "score"),
        on=["doi", "repo_identifier"],
        how="left",
    )
    # sci_soft_models reports a confidence only for "match" predictions
    return (
        joined.with_columns(
            pl.col("label").alias("armm_label"),
            pl.when(pl.col("label") == "match").then(pl.col("score")).alias("armm_confidence"),
            pl.lit(details.name).alias("armm_model_name"),
            pl.lit(details.version).alias("armm_model_version"),
        )
        .with_columns(
            ((pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD))
            .fill_null(False)
            .alias("pass_09994")
        )
        .drop("label", "score")
    )


def run_sample(
    listing_file: str,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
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
        rs_graph_full_dir,
        cache_path,
    )
    if stats is not None:
        stats.update(sample_stats)
    ready = table.filter(pl.col("armm_text").is_not_null())
    results = score_texts(ready["armm_text"].to_list())
    scores = ready.select("doi", "repo_identifier").with_columns(
        pl.Series("label", [r["label"] for r in results]),
        pl.Series("score", [float(r["score"]) for r in results]),
    )
    return attach_scores(table, scores), articles_df, hits_df, errors


###############################################################################
# Annotation sheets for Eva (blind: confidences go to separate key files)

ANNOTATION_SEED = 20261222
ANNOTATION_ROWS = 40
AVAILABILITY_BANDS = (("0.999-0.9994", 0.999, ARMM_THRESHOLD), ("0.99-0.999", 0.99, 0.999))
ANNOTATION_LABELS = "own code | used or cited | unclear"


def _annotation_rows(pairs: pl.DataFrame, prefix: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    has_published = pl.col("published_doi").is_not_null()
    rows = pairs.with_row_index("i", offset=1).with_columns(
        (pl.lit(f"{prefix}-") + pl.col("i").cast(pl.String).str.zfill(3)).alias("pair_id"),
        pl.when(has_published)
        .then(pl.col("published_doi"))
        .otherwise(pl.col("doi"))
        .alias("primary_doi"),
        pl.when(has_published).then(pl.col("doi")).otherwise(pl.lit("")).alias("alternate_doi"),
    )
    sheet = rows.select(
        "pair_id",
        "primary_doi",
        "alternate_doi",
        ("https://doi.org/" + pl.col("primary_doi")).alias("doi_url"),
        ("https://www.biorxiv.org/content/" + pl.col("doi")).alias("article_url"),
        pl.col("openalex_title").alias("title"),
        pl.col("publication_date").cast(pl.String).str.slice(0, 4).alias("year"),
        "repo_url",
        pl.col("url").alias("original_link_url"),
        pl.col("sections").list.join("; ").alias("link_sections"),
        pl.col("contexts")
        .list.unique(maintain_order=True)
        .list.join(" ... ")
        .alias("link_context"),
        pl.lit("").alias("label"),
        pl.lit("").alias("notes"),
    )
    key = rows.select("pair_id", pl.col("armm_confidence").alias("confidence"), "band")
    return sheet, key


def make_annotation_sheets(
    scored_path: str = "../rs-graph-biorxiv/outputs/biorxiv-github-pairs-scored.parquet",
    review_dir: str = "../rs-graph-biorxiv/review",
    n_rows: int = ANNOTATION_ROWS,
    seed: int = ANNOTATION_SEED,
) -> dict[str, int]:
    """Write two blind 40-row sheets plus keys: general >= 0.9994 and availability below it.

    Labels: own code | used or cited | unclear. github.io links count; repo_url is the
    reconstructed github.com form. A band with too few pairs is taken whole, never topped up.
    """
    scored = pl.read_parquet(scored_path).filter(pl.col("armm_label") == "match")
    conf = pl.col("armm_confidence")
    out = Path(review_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    general = scored.filter(conf >= ARMM_THRESHOLD)
    general = general.sample(n=min(n_rows, len(general)), seed=seed, shuffle=True)
    counts[">=0.9994"] = len(general)
    sheet1, key1 = _annotation_rows(
        general.with_columns(pl.lit(">=0.9994").alias("band")), "bx-g"
    )

    per_band = n_rows // len(AVAILABILITY_BANDS)
    picks = []
    for band, low, high in AVAILABILITY_BANDS:
        pool = scored.filter(
            pl.col("in_availability_statement") & (conf >= low) & (conf < high)
        )
        take = pool.sample(n=min(per_band, len(pool)), seed=seed, shuffle=True)
        counts[band] = len(take)
        picks.append(take.with_columns(pl.lit(band).alias("band")))
    # Shuffle so the bands are mixed in the sheet
    availability = pl.concat(picks).sample(fraction=1.0, seed=seed, shuffle=True)
    sheet2, key2 = _annotation_rows(availability, "bx-a")

    stem = f"eva-annotation-{SERVER}"
    sheet1.write_csv(out / f"{stem}-sheet1-general-{n_rows}.csv")
    key1.write_csv(out / f"{stem}-sheet1-general-{n_rows}-key.csv")
    sheet2.write_csv(out / f"{stem}-sheet2-availability-{n_rows}.csv")
    key2.write_csv(out / f"{stem}-sheet2-availability-{n_rows}-key.csv")
    print(f"Annotation rows by band: {counts}")
    return counts


###############################################################################


def get_dataset(
    listing_file: str = "cache/bucket-listing.txt",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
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
        rs_graph_full_dir=rs_graph_full_dir,
        cache_dir=cache_dir,
    )
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["published_doi"] or row["doi"],
            paper_extra_data={
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "published_doi": row["published_doi"],
                "preprint_doi": row["doi"],
                "alternate_doi": row["doi"] if row["published_doi"] else None,
                "meca_key": row["meca_key"],
            },
        )
        for row in scored.filter(
            (pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD)
        ).to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(pairs)}")
    print(f"Total errored: {len(errors)}")
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=errors)
