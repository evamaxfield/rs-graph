"""Europe PMC: GitHub links in full-text preprint XML from the REST API.

PMCID articles are the pmc source; this covers preprints only Europe PMC holds (SRC:PPR).
Steps: list the full-text preprints, scan them for GitHub links by section, group links into
(DOI, repository) pairs, drop pairs RS-Graph already has (by preprint or published DOI),
enrich through OpenAlex and GitHub, score with the ARMM, and write Eva's annotation sheet.
Outputs and run scripts live in research/rs-graph-europepmc/.
"""

from __future__ import annotations

import gzip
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

# Stays "europepmc-github": it labels rows in the RS-Graph database and the saved files
SOURCE_NAME = "europepmc-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = utils.DEFAULT_SEED
REST_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PREPRINT_QUERY = "SRC:PPR AND HAS_FT:Y"
GITHUB_QUERY = f"{PREPRINT_QUERY} AND github*"
SEARCH_PAGE_SIZE = 1000
FETCH_WORKERS = 16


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
HITS_SCHEMA: dict[str, Any] = {"ppr_id": pl.String, **jats.HITS_SCHEMA}

###############################################################################
# Step 1: list every full-text preprint


def _search(query: str, cursor: str, result_type: str = "core") -> dict[str, Any]:
    response = utils.http_get(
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
                        "doi": utils.clean_doi(res.get("doi")),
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
    response = utils.http_get(f"{REST_BASE_URL}/{ppr_id}/fullTextXML")
    if response is None or not response.content.strip():
        missing_path.touch()
        return None
    utils.write_atomic(xml_path, gzip.compress(response.content))
    return response.content


###############################################################################
# Step 3: scan for GitHub links


def _scan_preprint(row: dict[str, Any], cache_dir: Path) -> tuple[dict[str, Any], list[dict]]:
    """Return one preprint's summary row and its GitHub link hits."""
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

    root = jats.parse_xml(xml)
    if root is None:
        return article, []
    if not article["doi"]:
        article["doi"] = utils.clean_doi(jats.doi_and_year(root)[0])
    hits = [
        {"ppr_id": ppr_id, "doi": article["doi"], **parsed}
        for parsed in utils.parse_links(jats.extract_github_links(root))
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
                executor.map(lambda r: _scan_preprint(r, cache_dir), rows),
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
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample articles with a parsed repo and return one row per (doi, repo) pair."""
    ok_ids = hits_df.filter(pl.col("parse_status") == "ok")["ppr_id"].unique()
    eligible = articles_df.filter(
        pl.col("fetch_ok") & pl.col("ppr_id").is_in(ok_ids.implode())
    ).sort("ppr_id")
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    no_doi = int(sampled["doi"].is_null().sum())
    print(f"Eligible articles: {len(eligible)}; sampled: {len(sampled)}; no DOI: {no_doi}")

    pairs = build_pairs(sampled, hits_df)
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")
    stats = {
        "eligible_articles": len(eligible),
        "sampled_articles": len(sampled),
        "articles_no_doi": no_doi,
        "candidate_pairs": len(pairs),
    }
    return pairs, stats


def published_versions(version_ids: list[str]) -> pl.DataFrame:
    """Look up the DOI and PMCID of each published version ("SOURCE:ID") via REST search."""
    rows: list[dict[str, Any]] = []
    for start in range(0, len(version_ids), 50):
        batch = version_ids[start : start + 50]
        query = " OR ".join(
            f"(SRC:{v.split(':')[0]} AND EXT_ID:{v.split(':')[1]})" for v in batch
        )
        response = utils.http_get(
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
                    "published_doi": utils.clean_doi(res.get("doi")),
                    "published_pmcid": res.get("pmcid"),
                }
            )
    schema = {
        "published_version_id": pl.String,
        "published_doi": pl.String,
        "published_pmcid": pl.String,
    }
    return pl.DataFrame(rows, schema=schema).unique("published_version_id")


def add_primary_and_alternate_dois(
    pairs: pl.DataFrame, preprints: pl.DataFrame
) -> pl.DataFrame:
    """Look up each preprint's published version, then add primary_doi and alternate_doi."""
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
    return utils.add_primary_and_alternate_dois(pairs)


###############################################################################
# Step 5: enrich through OpenAlex and GitHub, then score with the ARMM


def run_sample(
    preprints: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int | None = None,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
) -> tuple[pl.DataFrame, list[types.ErrorResult]]:
    """Scan, sample, dedup, enrich and score; return the scored pairs and the errors."""
    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    articles_df, hits_df = scan(preprints, cache_path, scan_size, seed)
    pairs, _ = sample_articles(articles_df, hits_df, sample_size, seed)
    new_pairs = utils.drop_pairs_already_in_rs_graph(
        add_primary_and_alternate_dois(pairs, preprints)
    )
    enrichment = utils.enrich_pairs(
        new_pairs, SOURCE_NAME, github_tokens_file, open_alex_tokens_file, cache_path
    )
    texts = {key: utils.armm_input_text(p) for key, p in enrichment.armm_inputs.items()}
    return utils.add_armm_columns(enrichment.table, utils.score_armm(texts)), enrichment.errors


###############################################################################
# Step 6: the annotation sheet


def make_annotation_sheet(
    scored_path: str = "../rs-graph-europepmc/outputs/sample-pairs-scored.parquet",
    hits_path: str = "../rs-graph-europepmc/outputs/github-hits-all.parquet",
    review_dir: str = "../rs-graph-europepmc/review",
) -> pl.DataFrame:
    """Write Eva's link-location sheet for matched pairs; return taken and pool counts."""
    matched = pl.read_parquet(scored_path).filter(
        pl.col("enrichment_ok") & (pl.col("armm_label") == "match")
    )
    pairs = utils.drop_pairs_already_in_rs_graph(
        utils.add_primary_and_alternate_dois(matched)
    ).with_columns(
        pl.col("ppr_id").alias("article_id"),
        ("https://europepmc.org/article/PPR/" + pl.col("ppr_id")).alias("article_url"),
    )
    hits = pl.read_parquet(hits_path).rename({"ppr_id": "article_id"})
    return annotation_sheet.write_annotation_sheet(pairs, hits, "europepmc", Path(review_dir))


###############################################################################
# Step 7: the dataset


def get_dataset(
    preprints_cache_path: str = "cache/europepmc-fulltext-preprints.parquet",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int | None = None,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | None = None,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every sampled pair the ARMM matches at confidence >= 0.9994."""
    scored, errors = run_sample(
        list_fulltext_preprints(Path(preprints_cache_path)),
        sample_size,
        scan_size,
        seed,
        github_tokens_file,
        open_alex_tokens_file,
        cache_dir,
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
        for row in scored.filter(pl.col("pass_09994")).to_dicts()
    ]
    print(f"Total matched at >= {utils.ARMM_THRESHOLD}: {len(successes)}")
    return types.SuccessAndErroredResultsLists(
        successful_results=successes, errored_results=errors
    )
