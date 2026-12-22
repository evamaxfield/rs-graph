"""PubMed Central: GitHub links in open-access article XML from the public S3 bucket.

Steps: list the inventory, scan a random sample of articles for GitHub links by section, group
links into (DOI, repository) pairs, drop pairs RS-Graph already has, enrich through OpenAlex and
GitHub, score with the ARMM, and write Eva's annotation sheet.
Outputs and run scripts live in research/rs-graph-pmc-github/.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import requests
from tqdm import tqdm

from ... import types
from . import annotation_sheet, jats, utils

###############################################################################

# Stays "pmc-github": it labels rows in the RS-Graph database and the saved files
SOURCE_NAME = "pmc-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = utils.DEFAULT_SEED
DEFAULT_SCAN_SIZE = 30000
DEFAULT_CACHE_DIR = "cache"
S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
FETCH_WORKERS = 16
IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
IDCONV_BATCH_SIZE = 100

PairKey = utils.PairKey
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

ARTICLES_SCHEMA: dict[str, Any] = {
    "pmcid": pl.String,
    "version": pl.String,
    "doi": pl.String,
    "pub_year": pl.Int64,
    "json_is_pmc_openaccess": pl.Boolean,
    "json_is_manuscript": pl.Boolean,
    "json_is_historical_ocr": pl.Boolean,
    "json_license_code": pl.String,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
    "fetch_ok": pl.Boolean,
}
HITS_SCHEMA: dict[str, Any] = {"pmcid": pl.String, **jats.HITS_SCHEMA}

###############################################################################
# Step 1: inventory and which articles to scan


def load_inventory(inventory_versions_file: str) -> list[str]:
    """Return the highest version of each PMC ID listed in the inventory file."""
    latest: dict[str, int] = {}
    with open(inventory_versions_file) as f:
        for line in f:
            pmcid, _, version = line.strip().rpartition(".")
            if pmcid and version.isdigit() and int(version) > latest.get(pmcid, -1):
                latest[pmcid] = int(version)
    print(f"Inventory PMC IDs (latest version each): {len(latest)}")
    return sorted(f"{pmcid}.{version}" for pmcid, version in latest.items())


def scan_frame(versions: list[str], scan_size: int, seed: int) -> list[str]:
    """Randomly choose which article versions to scan."""
    return random.Random(seed).sample(versions, min(scan_size, len(versions)))


###############################################################################
# Step 2: cached fetch from the public bucket


def fetch_xml(version: str, cache_dir: Path) -> bytes | None:
    """Fetch and cache one article's XML (gzip) and JSON record; return the XML bytes."""
    xml_dir = cache_dir / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    xml_path = xml_dir / f"{version}.xml.gz"
    json_path = xml_dir / f"{version}.json"

    if not json_path.exists():
        record = utils.http_get(f"{S3_BASE_URL}/{version}/{version}.json")
        if record is not None:
            json_path.write_bytes(record.content)

    if xml_path.exists():
        return gzip.decompress(xml_path.read_bytes())
    response = utils.http_get(f"{S3_BASE_URL}/{version}/{version}.xml")
    if response is None:
        return None
    utils.write_atomic(xml_path, gzip.compress(response.content))
    return response.content


def _read_json_record(version: str, cache_dir: Path) -> dict[str, Any]:
    """Return the article's cached JSON record, or {} if it is missing or malformed."""
    path = cache_dir / "xml" / f"{version}.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


###############################################################################
# Step 3: find GitHub links in each article


def _scan_article(version: str, cache_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return one article's summary row and its GitHub link hits."""
    pmcid = version.rpartition(".")[0]
    try:
        xml = fetch_xml(version, cache_dir)
    except requests.RequestException:
        xml = None
    info = _read_json_record(version, cache_dir)
    article: dict[str, Any] = {
        "pmcid": pmcid,
        "version": version,
        "doi": utils.clean_doi(info.get("doi")),
        "pub_year": None,
        "json_is_pmc_openaccess": info.get("is_pmc_openaccess"),
        "json_is_manuscript": info.get("is_manuscript"),
        "json_is_historical_ocr": info.get("is_historical_ocr"),
        "json_license_code": info.get("license_code"),
        "n_github_hits": 0,
        "n_parsed_repos": 0,
        "fetch_ok": xml is not None,
    }
    citation = info.get("citation")
    if isinstance(citation, str) and (year_match := YEAR_PATTERN.search(citation)):
        article["pub_year"] = int(year_match.group(0))
    if xml is None:
        return article, []

    # Parse only articles that mention GitHub, or that still need a DOI from their XML
    root = jats.parse_xml(xml) if b"github" in xml.lower() or not article["doi"] else None
    hits: list[dict[str, Any]] = []
    if root is not None:
        xml_doi, xml_year = jats.doi_and_year(root)
        article["doi"] = article["doi"] or utils.clean_doi(xml_doi)
        article["pub_year"] = article["pub_year"] or xml_year
        hits = [
            {"pmcid": pmcid, "doi": article["doi"], **parsed}
            for parsed in utils.parse_links(jats.extract_github_links(root))
        ]
    article["n_github_hits"] = len(hits)
    article["n_parsed_repos"] = len(
        {h["repo_identifier"] for h in hits if h["parse_status"] == "ok"}
    )
    return article, hits


def scan(
    inventory_versions_file: str,
    cache_dir: Path,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan a random set of PMC articles; return one table of articles and one of link hits."""
    versions = scan_frame(load_inventory(inventory_versions_file), scan_size, seed)
    print(f"Articles to scan: {len(versions)}")

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as executor:
        results = list(
            tqdm(
                executor.map(lambda v: _scan_article(v, cache_dir), versions),
                total=len(versions),
                desc="Scanning PMC articles",
            )
        )
    articles_df = pl.DataFrame([a for a, _ in results], schema=ARTICLES_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)

    print(f"Articles scanned: {len(articles_df)}; fetched ok: {articles_df['fetch_ok'].sum()}")
    print(f"Articles with any GitHub hit: {(articles_df['n_github_hits'] > 0).sum()}")
    print(f"Articles with a parsed GitHub repo: {(articles_df['n_parsed_repos'] > 0).sum()}")
    print(f"GitHub hits: {len(hits_df)}")
    return articles_df, hits_df


###############################################################################
# Step 4: sample articles and group links into (DOI, repository) pairs


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample articles with a parsed repo and return one row per (doi, repo) pair."""
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    eligible = articles_df.filter(
        pl.col("fetch_ok") & pl.col("pmcid").is_in(ok_hits["pmcid"].implode())
    ).sort("pmcid")
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    print(f"Eligible articles: {len(eligible)}; sampled: {len(sampled)}")

    with_doi = sampled.filter(pl.col("doi").is_not_null())
    no_doi = len(sampled) - len(with_doi)
    print(f"Sampled articles without a DOI (dropped): {no_doi}")

    pairs = (
        ok_hits.drop("doi")
        .join(with_doi.select("pmcid", "doi"), on="pmcid")
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("pmcid").first(),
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

    stats = {
        "eligible_articles": len(eligible),
        "sampled_articles": len(sampled),
        "articles_no_doi": no_doi,
        "candidate_pairs": len(pairs),
    }
    return pairs, stats


###############################################################################
# Primary and alternate DOIs: PMC preprint records point to the published article


def _published_article_refs(root: jats.Element) -> list[tuple[str, str]]:
    """Return (id type, id) for each published-article link in a PMC preprint record."""
    refs: list[tuple[str, str]] = []
    for el in root.iter():
        if jats.tag_name(el) != "related-article":
            continue
        if el.get("related-article-type") != "published-article":
            continue
        href = next((v for k, v in el.attrib.items() if jats.is_href(k)), None)
        if href:
            refs.append(((el.get("ext-link-type") or "").lower(), href.strip()))
    return refs


def _cached_xml(pmcid: str, cache_dir: Path) -> bytes | None:
    paths = sorted((cache_dir / "xml").glob(f"{pmcid}.*.xml.gz"))
    return gzip.decompress(paths[-1].read_bytes()) if paths else None


def _idconv(pmcids: list[str]) -> dict[str, str | None]:
    """Map PMCIDs to DOIs with NCBI's ID converter."""
    found: dict[str, str | None] = dict.fromkeys(pmcids)
    for start in range(0, len(pmcids), IDCONV_BATCH_SIZE):
        batch = pmcids[start : start + IDCONV_BATCH_SIZE]
        response = utils.http_get(
            IDCONV_URL, params={"ids": ",".join(batch), "idtype": "pmcid", "format": "json"}
        )
        assert response is not None
        for record in response.json().get("records", []):
            if str(record.get("requested-id")) in found:
                found[str(record.get("requested-id"))] = utils.clean_doi(record.get("doi"))
        # Stay under NCBI's three requests a second without an API key
        time.sleep(0.4)
    return found


def _openalex_pmid_dois(pmids: list[str], open_alex_tokens_file: str) -> dict[str, str | None]:
    """Map PMIDs to DOIs with OpenAlex (PMIDs outside PMC are unknown to the converter)."""
    import pyalex

    from ...bin import pipeline_utils

    pyalex.config.api_key = pipeline_utils._load_open_alex_tokens(open_alex_tokens_file)[0]
    found: dict[str, str | None] = {}
    for pmid in pmids:
        try:
            work = pyalex.Works()[f"pmid:{pmid}"]
        except Exception:
            found[pmid] = None
            continue
        found[pmid] = utils.clean_doi(work.get("doi"))
    return found


def _resolve_published_ids(
    refs: list[tuple[str, str]],
    cache_dir: Path,
    open_alex_tokens_file: str,
) -> dict[str, str | None]:
    """Resolve PMCIDs and PMIDs to DOIs, cached on disk."""
    cache_path = cache_dir / "published-dois.json"
    cache: dict[str, str | None] = (
        json.loads(cache_path.read_text()) if cache_path.exists() else {}
    )
    pmcids = sorted({r for k, r in refs if k == "pmc" and r not in cache})
    pmids = sorted({r for k, r in refs if k == "pubmed" and r not in cache})
    if pmcids:
        cache.update(_idconv(pmcids))
    if pmids:
        cache.update(_openalex_pmid_dois(pmids, open_alex_tokens_file))
    cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def add_primary_and_alternate_dois(
    pairs: pl.DataFrame,
    cache_dir: Path | None = None,
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
) -> pl.DataFrame:
    """Add primary_doi (published DOI for PMC preprint records) and alternate_doi (PMC DOI)."""
    cache_path = cache_dir or Path(DEFAULT_CACHE_DIR)
    refs: dict[str, list[tuple[str, str]]] = {}
    for pmcid in pairs["pmcid"].unique().to_list():
        xml = _cached_xml(pmcid, cache_path)
        root = jats.parse_xml(xml) if xml and b"published-article" in xml else None
        refs[pmcid] = _published_article_refs(root) if root is not None else []

    all_refs = [ref for rs in refs.values() for ref in rs if ref[0] != "doi"]
    converted = (
        _resolve_published_ids(all_refs, cache_path, open_alex_tokens_file) if all_refs else {}
    )

    published: dict[str, str | None] = {}
    for pmcid, rs in refs.items():
        dois = [
            utils.clean_doi(ref) if kind == "doi" else converted.get(ref) for kind, ref in rs
        ]
        published[pmcid] = next((d for d in dois if d), None)

    with_published = pairs.with_columns(
        pl.col("pmcid")
        .replace_strict(published, default=None, return_dtype=pl.String)
        .alias("published_doi")
    )
    return utils.add_primary_and_alternate_dois(with_published)


###############################################################################
# Step 5: enrich through OpenAlex and GitHub


def run_sample(
    inventory_versions_file: str,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    use_coiled: bool = False,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
    coiled_region: str = "us-west-2",
    stats: dict[str, int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[types.ErrorResult]]:
    """Run scan, sample, dedup, enrich and score; return pairs, articles, hits and errors."""
    cache_path = Path(cache_dir) if cache_dir else Path(DEFAULT_CACHE_DIR)
    articles_df, hits_df = scan(inventory_versions_file, cache_path, scan_size, seed)
    pairs, sample_stats = sample_articles(articles_df, hits_df, sample_size, seed)
    pairs = add_primary_and_alternate_dois(pairs, cache_path, open_alex_tokens_file)
    new_pairs = utils.drop_pairs_already_in_rs_graph(pairs)
    if stats is not None:
        stats.update(sample_stats, dropped_existing=len(pairs) - len(new_pairs))

    enrichment = utils.enrich_pairs(
        new_pairs,
        SOURCE_NAME,
        github_tokens_file,
        open_alex_tokens_file,
        cache_path,
        with_adamm=True,
    )
    scored = enrichment.table
    if enrichment.armm_inputs:
        armm_scores, adamm_scores = score(
            enrichment.armm_inputs, enrichment.adamm_inputs, use_coiled, coiled_region
        )
        scored = add_adamm_columns(utils.add_armm_columns(scored, armm_scores), adamm_scores)
    return scored, articles_df, hits_df, enrichment.errors


###############################################################################
# Step 6: score with the ARMM and ADAMM


def _score_locally(
    armm_texts: dict[PairKey, str],
    adamm_inputs: dict[PairKey, Any],
) -> tuple[dict[PairKey, tuple[str, float]], dict[PairKey, dict[str, Any]]]:
    return utils.score_armm(armm_texts), utils.score_adamm(adamm_inputs)


def score(
    armm_inputs: dict[PairKey, Any],
    adamm_inputs: dict[PairKey, Any],
    use_coiled: bool,
    coiled_region: str,
) -> tuple[dict[PairKey, tuple[str, float]], dict[PairKey, dict[str, Any]]]:
    """Score every pair with the ARMM and ADAMM, in this process or on one Coiled GPU worker."""
    armm_texts = {key: utils.armm_input_text(pair) for key, pair in armm_inputs.items()}
    if not use_coiled:
        return _score_locally(armm_texts, adamm_inputs)

    import coiled

    environ = {"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else None
    remote_score = coiled.function(
        vm_type="g4dn.xlarge",
        n_workers=1,
        spot_policy="spot_with_fallback",
        idle_timeout="30 minutes",
        keepalive="2m",
        region=coiled_region,
        environ=environ,
        name="armm-inferred-scoring",
    )(_score_locally)
    try:
        return remote_score(armm_texts, adamm_inputs)
    finally:
        # Stop the cluster now instead of waiting for the idle timeout
        remote_score.cluster.close()


def add_adamm_columns(
    scored: pl.DataFrame, adamm_scores: dict[PairKey, dict[str, Any]]
) -> pl.DataFrame:
    """Add each pair's best author-developer match confidence and whether it passes 0.97."""
    best = {key: score["max_confidence"] for key, score in adamm_scores.items()}
    return utils.add_column_by_pair(
        scored, "adamm_max_confidence", best, pl.Float64
    ).with_columns(
        (pl.col("adamm_max_confidence") >= utils.ADAMM_MATCH_THRESHOLD)
        .fill_null(False)
        .alias("adamm_any_match_097")
    )


###############################################################################
# Step 7: the annotation sheet


def make_annotation_sheet(
    scored_path: str = "../rs-graph-pmc-github/outputs/pmc-github-pairs-scored.parquet",
    hits_path: str = "../rs-graph-pmc-github/outputs/pmc-github-hits.parquet",
    review_dir: str = "../rs-graph-pmc-github/review",
    cache_dir: str = f"../rs-graph-pmc-github/{DEFAULT_CACHE_DIR}",
) -> pl.DataFrame:
    """Write Eva's link-location sheet for matched pairs; return taken and pool counts."""
    matched = pl.read_parquet(scored_path).filter(
        pl.col("enrichment_ok") & (pl.col("armm_label") == "match")
    )
    pairs = utils.drop_pairs_already_in_rs_graph(
        add_primary_and_alternate_dois(matched, Path(cache_dir))
    ).with_columns(
        pl.col("pmcid").alias("article_id"),
        ("https://pmc.ncbi.nlm.nih.gov/articles/" + pl.col("pmcid") + "/").alias("article_url"),
    )
    hits = pl.read_parquet(hits_path).rename({"pmcid": "article_id"})
    return annotation_sheet.write_annotation_sheet(pairs, hits, "pmc", Path(review_dir))


###############################################################################
# Step 8: the dataset


def get_dataset(
    inventory_versions_file: str = "cache/all_versions.txt",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    use_coiled: bool = False,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every sampled pair the ARMM matches at confidence >= 0.9994."""
    scored, _, _, errors = run_sample(
        inventory_versions_file=inventory_versions_file,
        sample_size=sample_size,
        scan_size=scan_size,
        seed=seed,
        use_coiled=use_coiled,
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
                "alternate_doi": row["alternate_doi"],
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "pmcid": row["pmcid"],
            },
        )
        for row in scored.filter(pl.col("pass_09994")).to_dicts()
    ]
    print(f"Total matched at >= {utils.ARMM_THRESHOLD}: {len(pairs)}")
    print(f"Total errored: {len(errors)}")

    return types.SuccessAndErroredResultsLists(
        successful_results=pairs,
        errored_results=errors,
    )
