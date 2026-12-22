"""ChemRxiv (parked): GitHub links in preprint abstracts and PDFs, found through Crossref.

Steps: list every ChemRxiv DOI from Crossref, scan abstracts (and PDFs when available) for
GitHub links, group links into (DOI, repository) pairs, drop pairs RS-Graph already has, and
enrich through OpenAlex and GitHub so the ARMM can score them elsewhere.
It has no annotation sheet or dataset yet; add them as pmc.py does when they are needed.
Outputs and run scripts live in research/rs-graph-chemrxiv/.
"""

from __future__ import annotations

import io
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import jats, utils

###############################################################################

# Stays "chemrxiv-github": it labels rows in the RS-Graph database and the saved files
SOURCE_NAME = "chemrxiv-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = utils.DEFAULT_SEED
CHEMRXIV_DOI_PREFIX = "10.26434"
OPENALEX_CHEMRXIV_SOURCE = "S4393918830"
CROSSREF_WORKS_URL = f"https://api.crossref.org/prefixes/{CHEMRXIV_DOI_PREFIX}/works"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_ROWS = 1000
CROSSREF_SELECT = "DOI,title,abstract,relation,posted,license,link"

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


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET a JSON API response."""
    response = utils.http_get(url, params)
    assert response is not None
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
    if not text:
        return []
    hits: dict[str, dict[str, str]] = {}
    for url in utils.find_github_urls(text):
        if url in hits:
            continue
        index = text.lower().find(url.lower())
        start = max(0, index - utils.CONTEXT_CHARS // 2)
        hits[url] = {
            "url": url,
            "section": section,
            "element_tag": "text",
            "context": text[start : start + utils.CONTEXT_CHARS],
        }
    return list(hits.values())


def _pdf_lines(pdf_bytes: bytes) -> list[str]:
    from pdfminer.high_level import extract_text

    text = extract_text(io.BytesIO(pdf_bytes))
    # Rejoin links that the PDF wrapped across lines
    return utils.join_lines(text.splitlines(), separator="\n")[0].splitlines()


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
            hit["context"] = window[: utils.CONTEXT_CHARS * 2]
            hit["element_tag"] = "pdf_line"
            hits.append(hit)
    return hits


def scan_pdf_dir(pdf_dir: Path, works: pl.DataFrame) -> pl.DataFrame:
    """Scan local PDFs named <safe doi>.pdf; the files must come from an approved route."""
    by_name = {utils.safe_name(doi): doi for doi in works["doi"].to_list()}
    rows: list[dict[str, Any]] = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        doi = by_name.get(path.stem)
        if doi is None:
            continue
        hits = utils.parse_links(links_from_pdf(path.read_bytes()))
        rows.extend({"doi": doi, **hit} for hit in hits)
    return _hits_frame(rows)


def _hits_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=jats.HITS_SCHEMA)


def scan_abstracts(preprints: pl.DataFrame) -> pl.DataFrame:
    """GitHub links in every preprint abstract."""
    rows: list[dict[str, Any]] = []
    for row in preprints.select("doi", "abstract").iter_rows(named=True):
        hits = utils.parse_links(links_from_text(row["abstract"], "abstract"))
        rows.extend({"doi": row["doi"], **hit} for hit in hits)
    hits_df = _hits_frame(rows)
    print(f"Abstract GitHub hits: {len(hits_df)} in {hits_df['doi'].n_unique()} preprints")
    return hits_df


###############################################################################
# Step 4: sample, pairs, dedup


def add_primary_and_alternate_dois(pairs: pl.DataFrame) -> pl.DataFrame:
    """Add primary_doi and alternate_doi; the alternate is the version-free preprint DOI."""
    return utils.add_primary_and_alternate_dois(
        pairs.with_columns(pl.coalesce("base_doi", "doi").alias("preprint_doi")), "preprint_doi"
    )


def build_pairs(
    preprints: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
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
        )
        .rename({"context": "contexts"})
        .join(
            preprints.select("doi", "base_doi", "published_doi", "posted_year"),
            on="doi",
            how="left",
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
        .pipe(add_primary_and_alternate_dois)
    )
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")

    kept = utils.drop_pairs_already_in_rs_graph(pairs)
    stats = {
        "eligible_preprints": len(eligible),
        "sampled_preprints": len(sampled),
        "candidate_pairs": len(pairs),
        "dropped_existing": len(pairs) - len(kept),
    }
    print(f"Pairs after RS-Graph dedup (any DOI form): {len(kept)}")
    return kept, stats


###############################################################################
# Step 5: enrich with utils.enrich_pairs, then export ARMM inputs (scoring runs elsewhere)


def candidate_dois(row: dict[str, Any]) -> list[str]:
    """Return the DOIs to look up in OpenAlex: the version DOI, then the base DOI."""
    return [doi for doi in dict.fromkeys([row["doi"], row["base_doi"]]) if doi]


def export_armm_inputs(armm_inputs: dict[utils.PairKey, Any], out_path: Path) -> int:
    """Write ARMM input strings as JSON lines, to score remotely."""
    with open(out_path, "w") as f:
        for (doi, repo_identifier), pair in armm_inputs.items():
            text = utils.armm_input_text(pair)
            f.write(json.dumps({"doi": doi, "repo_identifier": repo_identifier, "text": text}))
            f.write("\n")
    print(f"ARMM input strings written: {len(armm_inputs)}")
    return len(armm_inputs)
