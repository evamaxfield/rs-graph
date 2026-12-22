#!/usr/bin/env python

"""GitHub links in ChemRxiv preprints, prepared for ARMM scoring to find article code."""

from __future__ import annotations

import io
import json
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import requests

from . import pmc_github, pwc_unofficial

###############################################################################

SOURCE_NAME = "chemrxiv-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
CHEMRXIV_DOI_PREFIX = "10.26434"
OPENALEX_CHEMRXIV_SOURCE = "S4393918830"
CROSSREF_WORKS_URL = f"https://api.crossref.org/prefixes/{CHEMRXIV_DOI_PREFIX}/works"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_ROWS = 1000
CROSSREF_SELECT = "DOI,title,abstract,relation,posted,license,link"
REQUEST_TIMEOUT_SECONDS = 120
USER_AGENT = "rs-graph-research-client (https://github.com/evamaxfield/rs-graph)"

# Old Figshare-era DOIs end ".vN"; Atypon-era DOIs end "-vN" or "/vN"
VERSION_SUFFIX_PATTERN = re.compile(r"(?:\.v|-v|/v)(\d+)$")
JATS_TAG_PATTERN = re.compile(r"<[^>]+>")

# Headings that start a new section in text pulled from a preprint PDF
PDF_HEADING_SECTIONS = [
    (
        re.compile(
            r"^\s*(?:\d+\.?\s*)?(?:data|code|software)\s+(?:and\s+(?:code|software|data)\s+)?"
            r"availability\b",
            re.IGNORECASE,
        ),
        "availability_statement",
    ),
    (
        re.compile(
            r"^\s*(?:\d+\.?\s*)?(?:references|bibliography|notes and references)\s*$",
            re.IGNORECASE,
        ),
        "reference_list",
    ),
    (re.compile(r"^\s*(?:\d+\.?\s*)?(?:abstract)\s*$", re.IGNORECASE), "abstract"),
    (
        re.compile(r"^\s*(?:\d+\.?\s*)?(?:introduction|background)\s*$", re.IGNORECASE),
        "introduction",
    ),
    (
        re.compile(
            r"^\s*(?:\d+\.?\s*)?(?:methods?|computational (?:details|methods)"
            r"|experimental(?: section| methods)?|materials and methods)\s*$",
            re.IGNORECASE,
        ),
        "methods",
    ),
    (
        re.compile(
            r"^\s*(?:\d+\.?\s*)?(?:results|discussion|results and discussion)\s*$",
            re.IGNORECASE,
        ),
        "results_discussion",
    ),
    (
        re.compile(r"^\s*(?:\d+\.?\s*)?(?:acknowledg(?:e)?ments?)\s*$", re.IGNORECASE),
        "acknowledgements",
    ),
    (
        re.compile(
            r"^\s*(?:supporting information|supplementary information)\b", re.IGNORECASE
        ),
        "supplementary",
    ),
]

WORKS_SCHEMA: dict[str, Any] = {
    "doi": pl.String,
    "base_doi": pl.String,
    "version": pl.Int64,
    "title": pl.String,
    "abstract": pl.String,
    "posted_year": pl.Int64,
    "license_url": pl.String,
    "pdf_url": pl.String,
    "published_doi": pl.String,
}

###############################################################################
# Step 1: every ChemRxiv DOI from Crossref, latest version per preprint


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=6)
def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(
        url, params=params, timeout=REQUEST_TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()
    return response.json()


def _split_version(doi: str) -> tuple[str, int]:
    match = VERSION_SUFFIX_PATTERN.search(doi)
    if match is None:
        return doi, 0
    return doi[: match.start()], int(match.group(1))


def _abstract_text(abstract: str | None) -> str | None:
    if not abstract:
        return None
    return " ".join(JATS_TAG_PATTERN.sub(" ", abstract).split()) or None


def _work_row(item: dict[str, Any]) -> dict[str, Any]:
    doi = item["DOI"].lower()
    base_doi, version = _split_version(doi)
    posted = (item.get("posted") or {}).get("date-parts") or [[None]]
    links = [link.get("URL") for link in item.get("link") or [] if link.get("URL")]
    licenses = [lic.get("URL") for lic in item.get("license") or [] if lic.get("URL")]
    preprint_of = (item.get("relation") or {}).get("is-preprint-of") or []
    return {
        "doi": doi,
        "base_doi": base_doi,
        "version": version,
        "title": " ".join(item.get("title") or []) or None,
        "abstract": _abstract_text(item.get("abstract")),
        "posted_year": posted[0][0],
        "license_url": licenses[0] if licenses else None,
        "pdf_url": links[0] if links else None,
        "published_doi": preprint_of[0]["id"].lower() if preprint_of else None,
    }


def harvest_crossref(cache_dir: Path) -> pl.DataFrame:
    """Page through every Crossref record under the ChemRxiv DOI prefix, cached per page."""
    pages_dir = cache_dir / "crossref"
    pages_dir.mkdir(parents=True, exist_ok=True)
    state_path = pages_dir / "state.json"
    state: dict[str, Any] = (
        json.loads(state_path.read_text()) if state_path.exists() else {"cursor": "*"}
    )
    page = len(list(pages_dir.glob("page-*.json")))

    while not state.get("done"):
        data = _get_json(
            CROSSREF_WORKS_URL,
            {"rows": CROSSREF_ROWS, "select": CROSSREF_SELECT, "cursor": state["cursor"]},
        )["message"]
        items = data.get("items") or []
        if not items:
            state["done"] = True
        else:
            (pages_dir / f"page-{page:04d}.json").write_text(json.dumps(items))
            page += 1
            state["cursor"] = data["next-cursor"]
            print(f"Crossref page {page}: {len(items)} records")
        state_path.write_text(json.dumps(state))
        time.sleep(1)

    rows = [
        _work_row(item)
        for path in sorted(pages_dir.glob("page-*.json"))
        for item in json.loads(path.read_text())
    ]
    works = pl.DataFrame(rows, schema=WORKS_SCHEMA).unique("doi", maintain_order=True)
    print(f"Crossref ChemRxiv DOIs: {len(works)}; preprints: {works['base_doi'].n_unique()}")
    return works


def latest_versions(works: pl.DataFrame) -> pl.DataFrame:
    """Keep one row per preprint: its highest version, with the abstract of any version."""
    any_abstract = works.group_by("base_doi").agg(
        pl.col("abstract").drop_nulls().last().alias("any_abstract"),
        pl.col("published_doi").drop_nulls().first().alias("any_published_doi"),
        pl.len().alias("n_versions"),
    )
    latest = (
        works.sort("base_doi", "version")
        .group_by("base_doi", maintain_order=True)
        .last()
        .join(any_abstract, on="base_doi")
        .with_columns(
            pl.coalesce("abstract", "any_abstract").alias("abstract"),
            pl.coalesce("published_doi", "any_published_doi").alias("published_doi"),
        )
        .drop("any_abstract", "any_published_doi")
    )
    print(f"Preprints (latest version each): {len(latest)}")
    return latest


###############################################################################
# Step 2: linking-article rate from OpenAlex full-text search


def openalex_fulltext_counts(
    years: list[int] | None = None, api_key: str | None = None
) -> pl.DataFrame:
    """Count ChemRxiv works in OpenAlex: all, with full text, and full text naming GitHub."""
    base = f"primary_location.source.id:{OPENALEX_CHEMRXIV_SOURCE}"
    filters = {
        "all": base,
        "has_fulltext": f"{base},has_fulltext:true",
        "fulltext_github": f"{base},has_fulltext:true,fulltext.search:github",
        "fulltext_github_com": f"{base},has_fulltext:true,fulltext.search:github.com",
    }
    rows: list[dict[str, Any]] = []
    for year in [None, *(years or [])]:
        row: dict[str, Any] = {"year": year}
        for name, value in filters.items():
            params: dict[str, Any] = {
                "filter": value if year is None else f"{value},publication_year:{year}",
                "per_page": 1,
                "select": "id",
            }
            if api_key:
                params["api_key"] = api_key
            row[name] = _get_json(OPENALEX_WORKS_URL, params)["meta"]["count"]
        rows.append(row)
    return pl.DataFrame(rows)


###############################################################################
# Step 3: GitHub links from text: abstracts now, full-text PDFs when they are available


def links_from_text(text: str | None, section: str) -> list[dict[str, str]]:
    """GitHub URLs in plain text, each with its section and surrounding context."""
    hits: dict[str, dict[str, str]] = {}
    for url in pmc_github._urls_in(text):
        if url in hits or text is None:
            continue
        index = text.lower().find(url.lower())
        start = max(0, index - pmc_github.CONTEXT_CHARS // 2)
        hits[url] = {
            "url": url,
            "section": section,
            "element_tag": "text",
            "context": text[start : start + pmc_github.CONTEXT_CHARS],
        }
    return list(hits.values())


def _pdf_lines(pdf_bytes: bytes) -> list[str]:
    from pdfminer.high_level import extract_text

    text = extract_text(io.BytesIO(pdf_bytes))
    # Rejoin URLs that the PDF wrapped across lines
    text = re.sub(r"(github\.com/\S*?)-?\n(\S)", r"\1\2", text, flags=re.IGNORECASE)
    return text.splitlines()


def links_from_pdf(pdf_bytes: bytes) -> list[dict[str, str]]:
    """GitHub URLs in a preprint PDF, sectioned by the nearest heading above each line."""
    section = "front_other"
    hits: list[dict[str, str]] = []
    lines = _pdf_lines(pdf_bytes)
    for i, line in enumerate(lines):
        for pattern, name in PDF_HEADING_SECTIONS:
            if len(line) < 80 and pattern.search(line):
                section = name
                break
        if "github" not in line.lower():
            continue
        window = " ".join(lines[max(0, i - 2) : i + 3])
        for hit in links_from_text(line, section):
            hit["context"] = window[: pmc_github.CONTEXT_CHARS * 2]
            hit["element_tag"] = "pdf_line"
            hits.append(hit)
    return hits


def scan_pdf_dir(pdf_dir: Path, works: pl.DataFrame) -> pl.DataFrame:
    """Scan local PDFs named <safe doi>.pdf; the files must come from an approved route."""
    by_name = {pwc_unofficial._safe_name(doi): doi for doi in works["doi"].to_list()}
    rows: list[dict[str, Any]] = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        doi = by_name.get(path.stem)
        if doi is None:
            continue
        hits = pmc_github.parse_links(links_from_pdf(path.read_bytes()))
        rows.extend({"doi": doi, **hit} for hit in hits)
    return _hits_frame(rows)


def _hits_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    schema = {
        "doi": pl.String,
        **{k: v for k, v in pmc_github.HITS_SCHEMA.items() if k not in ("pmcid", "doi")},
    }
    return pl.DataFrame(rows, schema=schema)


def scan_abstracts(preprints: pl.DataFrame) -> pl.DataFrame:
    """GitHub links in every preprint abstract."""
    rows: list[dict[str, Any]] = []
    for row in preprints.select("doi", "abstract").iter_rows(named=True):
        hits = pmc_github.parse_links(links_from_text(row["abstract"], "abstract"))
        rows.extend({"doi": row["doi"], **hit} for hit in hits)
    hits_df = _hits_frame(rows)
    print(f"Abstract GitHub hits: {len(hits_df)} in {hits_df['doi'].n_unique()} preprints")
    return hits_df


###############################################################################
# Step 4: sample, pairs, dedup


def build_pairs(
    preprints: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample preprints with a parsed repo; one row per new (doi, repo) pair."""
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    eligible = sorted(ok_hits["doi"].unique().to_list())
    sampled = random.Random(seed).sample(eligible, min(sample_size, len(eligible)))
    print(f"Eligible preprints: {len(eligible)}; sampled: {len(sampled)}")

    pairs = (
        ok_hits.filter(pl.col("doi").is_in(sampled))
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("section").unique().sort().alias("sections"),
            pl.len().alias("n_mentions"),
            pl.col("context"),
            pl.col("section")
            .is_in(list(pmc_github.AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
        )
        .rename({"context": "contexts"})
        .join(
            preprints.select("doi", "base_doi", "published_doi", "posted_year"),
            on="doi",
            how="left",
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")

    # RS-Graph may hold the preprint under its base DOI or its journal DOI
    kept = pwc_unofficial.drop_existing_rs_graph_pairs(
        pairs, rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
    )
    for column in ("base_doi", "published_doi"):
        alt = kept.select(pl.col(column).alias("doi"), "repo_identifier").drop_nulls()
        known = pwc_unofficial.drop_existing_rs_graph_pairs(
            alt, rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
        )
        dropped = alt.join(
            known.select("doi", "repo_identifier"), on=["doi", "repo_identifier"], how="anti"
        )
        kept = kept.join(
            dropped.rename({"doi": column}), on=[column, "repo_identifier"], how="anti"
        )
    stats = {
        "eligible_preprints": len(eligible),
        "sampled_preprints": len(sampled),
        "candidate_pairs": len(pairs),
        "dropped_existing": len(pairs) - len(kept),
    }
    print(f"Pairs after RS-Graph dedup (any DOI form): {len(kept)}")
    return kept, stats


###############################################################################
# Step 5: enrich, ready for ARMM scoring (scoring itself runs elsewhere)


def enrich_pairs(
    pairs: pl.DataFrame,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: Path | None = None,
) -> pl.DataFrame:
    """Fetch OpenAlex and GitHub data; try the version DOI, then the base DOI, in OpenAlex."""
    rows = pairs.to_dicts()
    tried = sorted({r["doi"] for r in rows})
    articles = pwc_unofficial._fetch_articles(tried, open_alex_tokens_file, cache_dir)
    retry = sorted(
        {
            r["base_doi"]
            for r in rows
            if isinstance(articles[r["doi"]], pwc_unofficial.types.ErrorResult)
            and r["base_doi"]
            and r["base_doi"] != r["doi"]
        }
    )
    if retry:
        articles.update(pwc_unofficial._fetch_articles(retry, open_alex_tokens_file, cache_dir))
    repos = pwc_unofficial._fetch_repos(
        sorted({(r["repo_owner"], r["repo_name"]) for r in rows}), github_tokens_file, cache_dir
    )

    out: list[dict[str, Any]] = []
    for row in rows:
        article = articles[row["doi"]]
        doi_used = row["doi"]
        if (
            isinstance(article, pwc_unofficial.types.ErrorResult)
            and row["base_doi"] in articles
        ):
            article, doi_used = articles[row["base_doi"]], row["base_doi"]
        repo = repos[row["repo_identifier"]]
        record: dict[str, Any] = {**row, "openalex_doi_used": doi_used}
        if isinstance(article, pwc_unofficial.types.ErrorResult):
            record.update(enrichment_ok=False, error_step=article.step, error=article.error)
        elif isinstance(repo, pwc_unofficial.types.ErrorResult):
            record.update(enrichment_ok=False, error_step=repo.step, error=repo.error)
        else:
            fields = pwc_unofficial._enriched_fields({"arxiv_id": ""}, article, repo)
            fields.pop("readme_mentions_arxiv_id", None)
            record.update(enrichment_ok=True, error_step=None, error=None, **fields)
        out.append(record)
    enriched = pl.DataFrame(out, infer_schema_length=None)
    print(f"Enriched ok: {enriched['enrichment_ok'].sum()} of {len(enriched)}")
    return enriched


def export_armm_inputs(enriched: pl.DataFrame, cache_dir: Path, out_path: Path) -> int:
    """Write ARMM input strings as JSON lines from the enrichment caches, to score remotely."""
    from sci_soft_models.binary_article_repo_em import main as armm

    count = 0
    with open(out_path, "w") as f:
        for row in enriched.filter(pl.col("enrichment_ok")).iter_rows(named=True):
            doi = pwc_unofficial._safe_name(row["openalex_doi_used"])
            repo = pwc_unofficial._safe_name(row["repo_identifier"])
            article = pickle.loads((cache_dir / "articles" / f"{doi}.pkl").read_bytes())
            github = pickle.loads((cache_dir / "repos" / f"{repo}.pkl").read_bytes())
            pair = pwc_unofficial._build_armm_input(article, github)
            text = armm._prepare_input(
                pair.article_details, pair.repository_details, model_choice="optimized"
            )
            key = {"doi": row["doi"], "repo_identifier": row["repo_identifier"]}
            f.write(json.dumps({**key, "text": text}) + "\n")
            count += 1
    print(f"ARMM input strings written: {count}")
    return count
