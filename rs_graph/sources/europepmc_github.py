#!/usr/bin/env python

"""GitHub links in Europe PMC full-text preprint XML, scored with the ARMM to find article code.

Europe PMC's PMCID articles are the PMC bucket the pmc_github module already scans; its
downloadable full text adds almost nothing there, so this source covers the preprints Europe
PMC holds as JATS XML (SRC:PPR AND HAS_FT:Y), fetched one by one from the REST API.
"""

from __future__ import annotations

import gzip
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import requests
from sci_soft_models import binary_article_repo_em
from tqdm import tqdm

from .. import types
from . import pmc_github, pwc_unofficial

###############################################################################

SOURCE_NAME = "europepmc-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
ARMM_BATCH_SIZE = 64
REST_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PREPRINT_QUERY = "SRC:PPR AND HAS_FT:Y"
GITHUB_QUERY = f"{PREPRINT_QUERY} AND github*"
SEARCH_PAGE_SIZE = 1000
FETCH_WORKERS = 16
FETCH_TIMEOUT_SECONDS = 60
USER_AGENT = "rs-graph-research-sample/0.1"

PairKey = tuple[str, str]

PREPRINTS_SCHEMA: dict[str, Any] = {
    "ppr_id": pl.String,
    "doi": pl.String,
    "publisher": pl.String,
    "pub_year": pl.String,
    "license": pl.String,
    "first_publication_date": pl.String,
    "published_version_ids": pl.List(pl.String),
}
ARTICLES_SCHEMA: dict[str, Any] = {
    "ppr_id": pl.String,
    "doi": pl.String,
    "publisher": pl.String,
    "pub_year": pl.String,
    "has_published_version": pl.Boolean,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
    "xml_bytes": pl.Int64,
    "fetch_ok": pl.Boolean,
}
HITS_SCHEMA: dict[str, Any] = {
    "ppr_id": pl.String,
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
# Step 1: list every full-text preprint

_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        _thread_local.session = session
    return _thread_local.session


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=3)
def _get(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
    response = _session().get(url, params=params, timeout=FETCH_TIMEOUT_SECONDS)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response


def _search(query: str, cursor: str, result_type: str = "core") -> dict[str, Any]:
    response = _get(
        f"{REST_BASE_URL}/search",
        {
            "query": query,
            "format": "json",
            "pageSize": SEARCH_PAGE_SIZE,
            "resultType": result_type,
            "cursorMark": cursor,
        },
    )
    return response.json() if response is not None else {}


def _published_version_ids(result: dict[str, Any]) -> list[str]:
    corrections = (result.get("commentCorrectionList") or {}).get("commentCorrection", [])
    return [
        f"{c.get('source')}:{c.get('id')}"
        for c in corrections
        if c.get("type") == "Preprint of" and c.get("id")
    ]


def list_fulltext_preprints(cache_path: Path) -> pl.DataFrame:
    """Return one row per Europe PMC preprint with full text, cached as parquet."""
    if cache_path.exists():
        return pl.read_parquet(cache_path)
    rows: list[dict[str, Any]] = []
    cursor = "*"
    with tqdm(desc="Listing full-text preprints") as progress:
        while True:
            data = _search(PREPRINT_QUERY, cursor)
            results = (data.get("resultList") or {}).get("result", [])
            for res in results:
                rows.append(
                    {
                        "ppr_id": res.get("id"),
                        "doi": pmc_github._clean_doi(res.get("doi")),
                        "publisher": (res.get("bookOrReportDetails") or {}).get("publisher"),
                        "pub_year": res.get("pubYear"),
                        "license": res.get("license"),
                        "first_publication_date": res.get("firstPublicationDate"),
                        "published_version_ids": _published_version_ids(res),
                    }
                )
            progress.update(len(results))
            next_cursor = data.get("nextCursorMark")
            if not results or not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
    df = pl.DataFrame(rows, schema=PREPRINTS_SCHEMA).unique("ppr_id", keep="first")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_path)
    print(f"Full-text preprints listed: {len(df)}")
    return df


###############################################################################
# Step 2: cached full-text fetch


def fetch_fulltext_xml(ppr_id: str, cache_dir: Path) -> bytes | None:
    """Fetch and cache one preprint's JATS XML (gzip); return the XML bytes."""
    xml_dir = cache_dir / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    xml_path = xml_dir / f"{ppr_id}.xml.gz"
    missing_path = xml_dir / f"{ppr_id}.missing"
    if xml_path.exists():
        return gzip.decompress(xml_path.read_bytes())
    if missing_path.exists():
        return None
    response = _get(f"{REST_BASE_URL}/{ppr_id}/fullTextXML")
    if response is None or not response.content.strip():
        missing_path.touch()
        return None
    tmp_path = xml_path.with_suffix(".tmp")
    tmp_path.write_bytes(gzip.compress(response.content))
    tmp_path.replace(xml_path)
    return response.content


###############################################################################
# Step 3: scan for GitHub links (extraction and sections from pmc_github)


def _scan_one(row: dict[str, Any], cache_dir: Path) -> tuple[dict[str, Any], list[dict]]:
    ppr_id = row["ppr_id"]
    try:
        xml = fetch_fulltext_xml(ppr_id, cache_dir)
    except requests.RequestException:
        xml = None
    article: dict[str, Any] = {
        "ppr_id": ppr_id,
        "doi": row["doi"],
        "publisher": row["publisher"],
        "pub_year": row["pub_year"],
        "has_published_version": bool(row["published_version_ids"]),
        "n_github_hits": 0,
        "n_parsed_repos": 0,
        "xml_bytes": len(xml) if xml is not None else None,
        "fetch_ok": xml is not None,
    }
    if xml is None or (b"github" not in xml.lower() and article["doi"]):
        return article, []

    root = pmc_github._parse_xml(xml)
    if root is None:
        return article, []
    if not article["doi"]:
        article["doi"] = pmc_github._clean_doi(pmc_github._xml_doi_and_year(root)[0])
    hits = [
        {"ppr_id": ppr_id, "doi": article["doi"], **parsed}
        for parsed in pmc_github.parse_links(pmc_github._extract_from_root(root))
    ]
    article["n_github_hits"] = len(hits)
    article["n_parsed_repos"] = len(
        {h["repo_identifier"] for h in hits if h["parse_status"] == "ok"}
    )
    return article, hits


def search_ids(query: str = GITHUB_QUERY) -> list[str]:
    """Return the IDs of every record matching a Europe PMC full-text search query."""
    ids: list[str] = []
    cursor = "*"
    while True:
        data = _search(query, cursor, result_type="idlist")
        results = (data.get("resultList") or {}).get("result", [])
        ids.extend(r["id"] for r in results if r.get("id"))
        next_cursor = data.get("nextCursorMark")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    print(f"Search hits for {query!r}: {len(ids)}")
    return sorted(set(ids))


def stratified_frame(
    preprints: pl.DataFrame,
    candidate_ids: list[str],
    n_candidates: int,
    n_others: int,
    seed: int = DEFAULT_SEED,
) -> pl.DataFrame:
    """Pick a random set of search candidates and of non-candidates, to scan both.

    Fetching is slow (about one preprint a second), so the sample comes from preprints the
    full-text search says mention GitHub, and a random set of the rest measures what the
    search misses.
    """
    flagged = preprints.sort("ppr_id").with_columns(
        pl.col("ppr_id").is_in(candidate_ids).alias("search_candidate")
    )
    candidates = flagged.filter(pl.col("search_candidate"))
    others = flagged.filter(~pl.col("search_candidate"))
    return pl.concat(
        [
            candidates.sample(n=min(n_candidates, len(candidates)), seed=seed, shuffle=True),
            others.sample(n=min(n_others, len(others)), seed=seed, shuffle=True),
        ]
    )


def scan(
    preprints: pl.DataFrame,
    cache_dir: Path,
    scan_size: int | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan full-text preprints (all, or a seeded random subset); return articles and hits."""
    frame = preprints.sort("ppr_id")
    if scan_size is not None and scan_size < len(frame):
        frame = frame.sample(n=scan_size, seed=seed, shuffle=True)
    rows = frame.to_dicts()
    print(f"Preprints to scan: {len(rows)}")

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as executor:
        results = list(
            tqdm(
                executor.map(lambda r: _scan_one(r, cache_dir), rows),
                total=len(rows),
                desc="Scanning Europe PMC preprints",
            )
        )
    print(f"Scan wall clock: {time.perf_counter() - start:.0f}s")
    articles_df = pl.DataFrame([a for a, _ in results], schema=ARTICLES_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)

    print(f"Scanned: {len(articles_df)}; fetched ok: {articles_df['fetch_ok'].sum()}")
    print(f"With any GitHub hit: {(articles_df['n_github_hits'] > 0).sum()}")
    print(f"With a parsed GitHub repo: {(articles_df['n_parsed_repos'] > 0).sum()}")
    print(f"GitHub hits: {len(hits_df)}")
    return articles_df, hits_df


###############################################################################
# Step 4: sample and build pairs


def build_pairs(articles_df: pl.DataFrame, hits_df: pl.DataFrame) -> pl.DataFrame:
    """Return one row per (doi, repo) pair over the given articles."""
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    with_doi = articles_df.filter(pl.col("doi").is_not_null())
    return (
        ok_hits.drop("doi")
        .join(
            with_doi.select("ppr_id", "doi", "publisher", "has_published_version"), on="ppr_id"
        )
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("ppr_id").first(),
            pl.col("publisher").first(),
            pl.col("has_published_version").first(),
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


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample articles with a parsed repo and return one row per new (doi, repo) pair."""
    ok_ids = hits_df.filter(pl.col("parse_status") == "ok")["ppr_id"].unique()
    eligible = articles_df.filter(
        pl.col("fetch_ok") & pl.col("ppr_id").is_in(ok_ids.implode())
    ).sort("ppr_id")
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    no_doi = int(sampled["doi"].is_null().sum())
    print(f"Eligible articles: {len(eligible)}; sampled: {len(sampled)}; no DOI: {no_doi}")

    pairs = build_pairs(sampled, hits_df)
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")
    kept = pwc_unofficial.drop_existing_rs_graph_pairs(
        pairs, rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
    )
    stats = {
        "eligible_articles": len(eligible),
        "sampled_articles": len(sampled),
        "articles_no_doi": no_doi,
        "candidate_pairs": len(pairs),
        "dropped_existing": len(pairs) - len(kept),
    }
    return kept, stats


def published_versions(version_ids: list[str]) -> pl.DataFrame:
    """Look up the DOI and PMCID of each published version ("SOURCE:ID") via REST search."""
    rows: list[dict[str, Any]] = []
    for start in range(0, len(version_ids), 50):
        batch = version_ids[start : start + 50]
        query = " OR ".join(
            f"(SRC:{v.split(':')[0]} AND EXT_ID:{v.split(':')[1]})" for v in batch
        )
        response = _get(
            f"{REST_BASE_URL}/search",
            {"query": query, "format": "json", "pageSize": 1000, "resultType": "lite"},
        )
        results = (
            (response.json().get("resultList") or {}).get("result", []) if response else []
        )
        for res in results:
            rows.append(
                {
                    "published_version_id": f"{res.get('source')}:{res.get('id')}",
                    "published_doi": pmc_github._clean_doi(res.get("doi")),
                    "published_pmcid": res.get("pmcid"),
                }
            )
    schema = {
        "published_version_id": pl.String,
        "published_doi": pl.String,
        "published_pmcid": pl.String,
    }
    return pl.DataFrame(rows, schema=schema).unique("published_version_id")


def add_primary_doi(pairs: pl.DataFrame, preprints: pl.DataFrame) -> pl.DataFrame:
    """Add primary_doi (published DOI when known, else preprint DOI) and alternate_doi."""
    if "published_doi" not in pairs.columns:
        pairs = pairs.join(
            preprints.select("ppr_id", "published_version_ids"), on="ppr_id", how="left"
        ).with_columns(
            pl.col("published_version_ids").list.first().alias("published_version_id")
        )
        ids = sorted({v for v in pairs["published_version_id"].to_list() if v})
        pairs = pairs.drop("published_version_ids").join(
            published_versions(ids), on="published_version_id", how="left"
        )
    has_published = pl.col("published_doi").is_not_null()
    return pairs.with_columns(
        pl.coalesce("published_doi", "doi").alias("primary_doi"),
        pl.when(has_published).then(pl.col("doi")).alias("alternate_doi"),
    )


###############################################################################
# Step 5: enrich and score (ARMM only; no author-developer matching)


def score_armm(
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    hf_cache_dir: str | None = None,
) -> dict[PairKey, dict[str, Any]]:
    """Score pairs with the ARMM in batches; pairs the model does not return are no-match."""
    model = binary_article_repo_em.load_binary_article_repository_em_model(
        model_choice="optimized", cache_dir=hf_cache_dir
    )
    keys = list(armm_inputs.keys())
    matched: dict[PairKey, dict[str, Any]] = {}
    for start in tqdm(range(0, len(keys), ARMM_BATCH_SIZE), desc="ARMM batches"):
        batch_keys = keys[start : start + ARMM_BATCH_SIZE]
        id_to_key = {id(armm_inputs[k].article_details): k for k in batch_keys}
        results = binary_article_repo_em.match_articles_and_repositories(
            inference_ready_article_repository_pairs=[armm_inputs[k] for k in batch_keys],
            model_choice="optimized",
            loaded_binary_article_repo_em_model=model,
            skip_pairs_with_missing_or_short_readme=False,
        )
        for result in results:
            matched[id_to_key[id(result.article_details)]] = {
                "label": "match",
                "confidence": result.confidence,
                "model_name": result.model_name,
                "model_version": result.model_version,
            }
    details = binary_article_repo_em.get_model_details("optimized")
    return {
        key: matched.get(
            key,
            {
                "label": "no-match",
                "confidence": None,
                "model_name": details.name,
                "model_version": details.version,
            },
        )
        for key in keys
    }


def enrich_pairs(
    pairs: pl.DataFrame,
    github_tokens_file: str,
    open_alex_tokens_file: str,
    cache_dir: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    dict[PairKey, dict[str, Any]],
    dict[PairKey, types.ErrorResult],
]:
    """Fetch OpenAlex and GitHub data and build ARMM inputs for every pair."""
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
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair] = {}
    enriched: dict[PairKey, dict[str, Any]] = {}
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        article_result = articles[row["doi"]]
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
    return pair_rows, armm_inputs, enriched, errors


def assemble(
    pair_rows: list[dict[str, Any]],
    enriched: dict[PairKey, dict[str, Any]],
    errors: dict[PairKey, types.ErrorResult],
    scores: dict[PairKey, dict[str, Any]],
) -> pl.DataFrame:
    """Join pairs, enrichment fields and ARMM scores into one table."""
    rows: list[dict[str, Any]] = []
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        error = errors.get(key)
        armm = scores.get(key)
        confidence = armm["confidence"] if armm else None
        rows.append(
            {
                **row,
                "enrichment_ok": key in enriched,
                "error_step": error.step if error else None,
                **enriched.get(key, {}),
                "armm_label": armm["label"] if armm else None,
                "armm_confidence": confidence,
                "armm_model_name": armm["model_name"] if armm else None,
                "armm_model_version": armm["model_version"] if armm else None,
                "pass_09994": confidence is not None and confidence >= ARMM_THRESHOLD,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


###############################################################################


def get_dataset(
    preprints_cache_path: str = "cache/europepmc-fulltext-preprints.parquet",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int | None = None,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
    cache_dir: str | None = None,
    hf_cache_dir: str | None = None,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every sampled pair the ARMM matches at confidence >= 0.9994."""
    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    preprints = list_fulltext_preprints(Path(preprints_cache_path))
    articles_df, hits_df = scan(preprints, cache_path, scan_size, seed)
    pairs, _ = sample_articles(articles_df, hits_df, sample_size, seed, rs_graph_full_dir)
    pair_rows, armm_inputs, enriched, errors = enrich_pairs(
        pairs, github_tokens_file, open_alex_tokens_file, cache_path
    )
    scores = score_armm(armm_inputs, hf_cache_dir) if armm_inputs else {}
    scored = add_primary_doi(assemble(pair_rows, enriched, errors, scores), preprints)
    scored = pwc_unofficial.drop_existing_rs_graph_pairs(
        scored.with_columns(pl.col("primary_doi").alias("doi")),
        rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR,
    )

    successes = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["primary_doi"],
            paper_extra_data={
                "alternate_doi": row["alternate_doi"],
                "preprint_doi": row["alternate_doi"] or row["primary_doi"],
                "published_doi": row["published_doi"],
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "europepmc_ppr_id": row["ppr_id"],
            },
        )
        for row in scored.filter(
            (pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD)
        ).to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(successes)}")
    return types.SuccessAndErroredResultsLists(
        successful_results=successes,
        errored_results=list(errors.values()),
    )


###############################################################################
# Annotation sheets for Eva (blind: no confidence column; the key file holds it)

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
SHEET_ROWS = 40
AVAILABILITY_BANDS: list[tuple[str, float, float, int]] = [
    ("0.999-0.9994", 0.999, ARMM_THRESHOLD, 20),
    ("0.99-0.999", 0.99, 0.999, 20),
]


def _sheet_rows(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    return df.with_columns(
        pl.format(
            "{}-{}", pl.lit(prefix), pl.int_range(1, pl.len() + 1).cast(pl.String).str.zfill(3)
        ).alias("pair_id"),
        ("https://doi.org/" + pl.col("primary_doi")).alias("doi_url"),
        ("https://europepmc.org/article/PPR/" + pl.col("ppr_id")).alias("article_url"),
        pl.col("openalex_title").alias("title"),
        pl.col("publication_date").dt.year().alias("year"),
        pl.col("url").alias("original_link_url"),
        pl.col("sections").list.join("; ").alias("link_sections"),
        pl.col("contexts").list.join(" | ").str.slice(0, 600).alias("link_context"),
        pl.lit("").alias("label"),
        pl.lit("").alias("notes"),
    )


def make_annotation_sheets(
    scored: pl.DataFrame,
    preprints: pl.DataFrame,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, int]:
    """Write Eva's two 40-row blind sheets and their key files from already-scored pairs.

    Sheet 1: 40 random pairs at >= 0.9994, any section, github.com and github.io links.
    Sheet 2: availability-statement pairs, 20 at 0.999-0.9994 and 20 at 0.99-0.999; a short
    band is taken whole, never filled from another band. Labels: own code / used or cited /
    unclear.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conf = pl.col("armm_confidence")
    pool = (
        add_primary_doi(scored, preprints)
        .filter((pl.col("armm_label") == "match") & conf.is_not_null())
        .filter(~pl.col("published_pair_in_rs_graph").fill_null(False))
        .sort("doi", "repo_identifier")
    )

    general = pool.filter(conf >= ARMM_THRESHOLD)
    sheet1 = general.sample(
        n=min(SHEET_ROWS, len(general)), seed=seed, shuffle=True
    ).with_columns(pl.lit(">=0.9994").alias("band"))
    counts = {"sheet1_>=0.9994": len(sheet1), "sheet1_pool": len(general)}

    availability = pool.filter(pl.col("in_availability_statement"))
    parts = []
    for band, low, high, n in AVAILABILITY_BANDS:
        in_band = availability.filter((conf >= low) & (conf < high))
        parts.append(
            in_band.sample(n=min(n, len(in_band)), seed=seed).with_columns(
                pl.lit(band).alias("band")
            )
        )
        counts[f"sheet2_{band}"] = len(parts[-1])
        counts[f"sheet2_{band}_pool"] = len(in_band)
    sheet2 = pl.concat(parts).sample(fraction=1.0, seed=seed, shuffle=True)

    name = SOURCE_NAME.removesuffix("-github")
    for sheet, prefix, stem in [
        (sheet1, f"{name}-g", f"eva-annotation-{name}-sheet1-general-40"),
        (sheet2, f"{name}-a", f"eva-annotation-{name}-sheet2-availability-40"),
    ]:
        rows = _sheet_rows(sheet, prefix)
        rows.select(SHEET_COLUMNS).write_csv(out / f"{stem}.csv")
        rows.select("pair_id", pl.col("armm_confidence").alias("confidence"), "band").write_csv(
            out / f"{stem}-key.csv"
        )
    print(counts)
    return counts
