#!/usr/bin/env python

"""GitHub links in PubMed Central article XML, scored with the ARMM to find article code."""

from __future__ import annotations

import gzip
import json
import random
import re
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import requests
from lxml import etree
from sci_soft_models import binary_article_repo_em, dev_author_em
from tqdm import tqdm

from .. import types
from ..utils import code_host_parsing
from . import pwc_unofficial

###############################################################################

SOURCE_NAME = "pmc-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261221
DEFAULT_SCAN_SIZE = 30000
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
DEFAULT_CACHE_DIR = "cache"
FETCH_WORKERS = 16
FETCH_TIMEOUT_SECONDS = 60
CONTEXT_CHARS = 200
AVAILABILITY_SECTIONS = ("availability_statement", "code_availability", "data_availability")

PairKey = tuple[str, str]
Element = etree._Element

GITHUB_URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)/[^\s<>\"']*",
    re.IGNORECASE,
)
TRAILING_PUNCTUATION = ".,;:)]}'\""
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
AVAILABILITY_TITLE_PATTERN = re.compile(
    r"(data|code|software|resource) availab|availability of (data|code)"
    r"|accession code|code availability|data and code",
    re.IGNORECASE,
)
CODE_WORD_PATTERN = re.compile(r"\b(code|software)\b", re.IGNORECASE)
PARAGRAPH_TAGS = frozenset(
    {"p", "mixed-citation", "element-citation", "citation", "td", "th", "caption", "title"}
    | {"li", "fn", "meta-value", "attrib", "kwd"}
)
TAG_SECTIONS = {
    "ref-list": "reference_list",
    "ref": "reference_list",
    "supplementary-material": "supplementary",
    "fn": "footnote",
    "fn-group": "footnote",
    "table-wrap-foot": "footnote",
    "abstract": "abstract",
    "trans-abstract": "abstract",
    "ack": "acknowledgements",
    "table-wrap": "table",
    "fig": "figure_caption",
    "app": "appendix",
}
SEC_TITLE_SECTIONS = [
    (re.compile(r"method|material|implementation", re.IGNORECASE), "methods"),
    (re.compile(r"result|discussion", re.IGNORECASE), "results_discussion"),
    (re.compile(r"introduction|background", re.IGNORECASE), "introduction"),
]
OUTER_SECTIONS = {"body": "body_other", "back": "back_other", "front": "front_other"}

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
HITS_SCHEMA: dict[str, Any] = {
    "pmcid": pl.String,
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
# Step 1-2: inventory and scan frame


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
# Step 3: cached fetch from the public bucket

_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=3)
def _get(url: str) -> bytes | None:
    response = _session().get(url, timeout=FETCH_TIMEOUT_SECONDS)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.content


def fetch_xml(version: str, cache_dir: Path) -> bytes | None:
    """Fetch and cache one article's XML (gzip) and JSON record; return the XML bytes."""
    xml_dir = cache_dir / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    xml_path = xml_dir / f"{version}.xml.gz"
    json_path = xml_dir / f"{version}.json"

    if not json_path.exists():
        record = _get(f"{S3_BASE_URL}/{version}/{version}.json")
        if record is not None:
            json_path.write_bytes(record)

    if xml_path.exists():
        return gzip.decompress(xml_path.read_bytes())
    xml = _get(f"{S3_BASE_URL}/{version}/{version}.xml")
    if xml is not None:
        tmp_path = xml_path.with_suffix(".tmp")
        tmp_path.write_bytes(gzip.compress(xml))
        tmp_path.replace(xml_path)
    return xml


def _read_json(version: str, cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "xml" / f"{version}.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


###############################################################################
# Step 4: GitHub links and sections


def _local(el: Element) -> str:
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _child_text(el: Element, child_tag: str) -> str:
    return " ".join(
        " ".join("".join(c.itertext()).split()) for c in el if _local(c) == child_tag
    )


def _availability_rule(el: Element, tag: str) -> str | None:
    if tag == "custom-meta":
        label = _child_text(el, "meta-name")
        is_availability = "availability" in label.lower()
    elif tag in ("sec", "notes"):
        kind = el.get("sec-type") or el.get("notes-type") or ""
        label = f"{kind} {_child_text(el, 'title')}"
        is_availability = "availab" in kind.lower() or bool(
            AVAILABILITY_TITLE_PATTERN.search(label)
        )
    else:
        return None
    if not is_availability:
        return None
    return "code_availability" if CODE_WORD_PATTERN.search(label) else "data_availability"


def _tag_rule(el: Element, tag: str) -> str | None:
    return TAG_SECTIONS.get(tag)


def _sec_rule(el: Element, tag: str) -> str | None:
    if tag != "sec":
        return None
    label = f"{el.get('sec-type') or ''} {_child_text(el, 'title')}"
    for pattern, section in SEC_TITLE_SECTIONS:
        if pattern.search(label):
            return section
    return None


SECTION_RULES: list[Callable[[Element, str], str | None]] = [
    _availability_rule,
    _tag_rule,
    _sec_rule,
]


def _classify_section(chain: list[Element]) -> str:
    """Classify a link by its ancestors, innermost meaningful ancestor first."""
    for el in chain:
        tag = _local(el)
        for rule in SECTION_RULES:
            if section := rule(el, tag):
                return section
    tags = {_local(el) for el in chain}
    for tag, section in OUTER_SECTIONS.items():
        if tag in tags:
            return section
    return "other"


def _context(chain: list[Element], url: str) -> str:
    holder = next((el for el in chain if _local(el) in PARAGRAPH_TAGS), chain[0])
    text = " ".join("".join(holder.itertext()).split())
    core = re.sub(r"^https?://", "", url.lower())
    index = text.lower().find(core)
    start = max(0, index - CONTEXT_CHARS // 2) if index >= 0 else 0
    return text[start : start + CONTEXT_CHARS]


def _urls_in(text: str | None) -> list[str]:
    if not text or "github" not in text.lower():
        return []
    urls = (m.group(0).rstrip(TRAILING_PUNCTUATION) for m in GITHUB_URL_PATTERN.finditer(text))
    return [url for url in urls if url]


def _extract_from_root(root: Element) -> list[dict[str, str]]:
    hits: dict[tuple[str, str], dict[str, str]] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        sources: list[tuple[str | None, Element | None]] = [(el.text, el)]
        sources.extend((value, el) for key, value in el.attrib.items() if _is_href(key))
        sources.append((el.tail, el.getparent()))
        for text, start in sources:
            urls = _urls_in(text)
            if not urls or start is None:
                continue
            chain = [start, *start.iterancestors()]
            section = _classify_section(chain)
            for url in urls:
                if (url, section) not in hits:
                    hits[(url, section)] = {
                        "url": url,
                        "section": section,
                        "element_tag": _local(el),
                        "context": _context(chain, url),
                    }
    return list(hits.values())


def _is_href(key: str) -> bool:
    return key.lower().endswith("href")


def _parse_xml(xml_bytes: bytes) -> Element | None:
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    try:
        return etree.fromstring(xml_bytes, parser)
    except etree.XMLSyntaxError:
        return None


def extract_github_links(xml_bytes: bytes) -> list[dict[str, str]]:
    """Find GitHub URLs in every element's text, tail and href attributes."""
    root = _parse_xml(xml_bytes)
    return _extract_from_root(root) if root is not None else []


###############################################################################
# Step 5: parse links


def parse_links(hits: list[dict[str, str]]) -> list[dict[str, str | None]]:
    """Run each URL through the code host parser and record how it went."""
    out: list[dict[str, str | None]] = []
    for hit in hits:
        url = re.split(r"[?#]", hit["url"])[0]
        owner: str | None = None
        name: str | None = None
        try:
            parsed = code_host_parsing.parse_code_host_url(url)
        except ValueError:
            status = "error"
        else:
            owner, name = parsed.owner, parsed.name
            if parsed.host != "github":
                status = "not_github"
            elif owner and name:
                status = "ok"
            else:
                status = "owner_only"
        ok = status == "ok"
        out.append(
            {
                **hit,
                "parse_status": status,
                "repo_owner": owner if ok else None,
                "repo_name": name if ok else None,
                "repo_identifier": f"{owner}/{name}".lower() if ok else None,
            }
        )
    return out


###############################################################################
# Step 6: scan


def _xml_doi_and_year(root: Element) -> tuple[str | None, int | None]:
    doi: str | None = None
    year: int | None = None
    for el in root.iter():
        tag = _local(el)
        if doi is None and tag == "article-id" and el.get("pub-id-type") == "doi" and el.text:
            doi = el.text
        elif year is None and tag == "pub-date":
            value = _child_text(el, "year")
            year = int(value) if value.isdigit() else None
    return doi, year


def _clean_doi(doi: Any) -> str | None:
    if not isinstance(doi, str):
        return None
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip().lower())
    return cleaned or None


def _scan_one(version: str, cache_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pmcid = version.rpartition(".")[0]
    xml, info = _read_json_after_fetch(version, cache_dir)
    article: dict[str, Any] = {
        "pmcid": pmcid,
        "version": version,
        "doi": _clean_doi(info.get("doi")),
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

    root = _parse_xml(xml) if b"github" in xml.lower() or not article["doi"] else None
    hits: list[dict[str, Any]] = []
    if root is not None:
        xml_doi, xml_year = _xml_doi_and_year(root)
        article["doi"] = article["doi"] or _clean_doi(xml_doi)
        article["pub_year"] = article["pub_year"] or xml_year
        hits = [
            {"pmcid": pmcid, "doi": article["doi"], **parsed}
            for parsed in parse_links(_extract_from_root(root))
        ]
    article["n_github_hits"] = len(hits)
    article["n_parsed_repos"] = len(
        {h["repo_identifier"] for h in hits if h["parse_status"] == "ok"}
    )
    return article, hits


def _read_json_after_fetch(
    version: str, cache_dir: Path
) -> tuple[bytes | None, dict[str, Any]]:
    try:
        xml = fetch_xml(version, cache_dir)
    except requests.RequestException:
        xml = None
    return xml, _read_json(version, cache_dir)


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
                executor.map(lambda v: _scan_one(v, cache_dir), versions),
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
# Step 7: sample and build pairs


def sample_articles(
    articles_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample articles with a parsed repo and return one row per new (doi, repo) pair."""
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
            pl.col("section")
            .is_in(list(AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
        )
        .with_columns(
            ("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"),
        )
    )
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


###############################################################################
# Step 8: enrich, score, assemble


def run_sample(
    inventory_versions_file: str,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    use_coiled: bool = False,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
    cache_dir: str | None = None,
    coiled_region: str = "us-west-2",
    stats: dict[str, int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[types.ErrorResult]]:
    """Run scan, sample, dedup, enrich and score; return pairs, articles, hits and errors."""
    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    articles_df, hits_df = scan(inventory_versions_file, cache_path, scan_size, seed)
    pairs, sample_stats = sample_articles(
        articles_df, hits_df, sample_size, seed, rs_graph_full_dir
    )
    if stats is not None:
        stats.update(sample_stats)
    pair_rows = pairs.to_dicts()

    articles = pwc_unofficial._fetch_articles(
        sorted({row["doi"] for row in pair_rows}), open_alex_tokens_file, cache_path
    )
    repos = pwc_unofficial._fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in pair_rows}),
        github_tokens_file,
        cache_path,
    )

    errors: dict[PairKey, types.ErrorResult] = {}
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair] = {}
    adamm_inputs: dict[PairKey, tuple[list[dev_author_em.DeveloperDetails], list[str]]] = {}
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
                adamm_inputs[key] = pwc_unofficial._build_adamm_input(
                    article_result, repo_result
                )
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

    scores: dict[str, dict[PairKey, dict[str, Any]]] = {"armm": {}, "adamm": {}}
    if armm_inputs:
        scores = pwc_unofficial.score_pairs(
            armm_inputs, adamm_inputs, use_coiled, coiled_region
        )

    rows: list[dict[str, Any]] = []
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        out: dict[str, Any] = {**row}
        error = errors.get(key)
        out["enrichment_ok"] = key in enriched
        out["error_step"] = error.step if error else None
        out.update(enriched.get(key, {}))

        armm = scores["armm"].get(key)
        adamm = scores["adamm"].get(key)
        confidence = armm["confidence"] if armm else None
        adamm_max = adamm["max_confidence"] if adamm else None
        out.update(
            {
                "armm_label": armm["label"] if armm else None,
                "armm_confidence": confidence,
                "armm_model_name": armm["model_name"] if armm else None,
                "armm_model_version": armm["model_version"] if armm else None,
                "adamm_max_confidence": adamm_max,
                "adamm_any_match_097": (
                    adamm_max is not None and adamm_max >= pwc_unofficial.ADAMM_MATCH_THRESHOLD
                    if adamm
                    else None
                ),
                "pass_09994": confidence is not None and confidence >= ARMM_THRESHOLD,
            }
        )
        rows.append(out)

    scored = pl.DataFrame(rows, infer_schema_length=None)
    return scored, articles_df, hits_df, list(errors.values())


###############################################################################


def get_dataset(
    inventory_versions_file: str = "cache/all_versions.txt",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    scan_size: int = DEFAULT_SCAN_SIZE,
    seed: int = DEFAULT_SEED,
    use_coiled: bool = False,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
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
        rs_graph_full_dir=rs_graph_full_dir,
        cache_dir=cache_dir,
    )

    matched = scored.filter(
        (pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD)
    )
    matched = add_primary_and_alternate_dois(matched, Path(cache_dir) if cache_dir else None)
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
        for row in matched.to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(pairs)}")
    print(f"Total errored: {len(errors)}")

    return types.SuccessAndErroredResultsLists(
        successful_results=pairs,
        errored_results=errors,
    )


###############################################################################
# Published DOIs for PMC preprint records


IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
IDCONV_BATCH_SIZE = 100


def _published_article_refs(root: Element) -> list[tuple[str, str]]:
    """Return (id type, id) for each published-article link in a PMC preprint record."""
    refs: list[tuple[str, str]] = []
    for el in root.iter():
        if _local(el) != "related-article":
            continue
        if el.get("related-article-type") != "published-article":
            continue
        href = next((v for k, v in el.attrib.items() if _is_href(k)), None)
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
        response = _session().get(
            IDCONV_URL,
            params={"ids": ",".join(batch), "idtype": "pmcid", "format": "json"},
            timeout=FETCH_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        for record in response.json().get("records", []):
            if str(record.get("requested-id")) in found:
                found[str(record.get("requested-id"))] = _clean_doi(record.get("doi"))
        # Stay under NCBI's three requests a second without an API key
        time.sleep(0.4)
    return found


def _openalex_pmid_dois(pmids: list[str], open_alex_tokens_file: str) -> dict[str, str | None]:
    """Map PMIDs to DOIs with OpenAlex (PMIDs outside PMC are unknown to the converter)."""
    import pyalex

    from ..bin import pipeline_utils

    pyalex.config.api_key = pipeline_utils._load_open_alex_tokens(open_alex_tokens_file)[0]
    found: dict[str, str | None] = {}
    for pmid in pmids:
        try:
            work = pyalex.Works()[f"pmid:{pmid}"]
        except Exception:
            found[pmid] = None
            continue
        found[pmid] = _clean_doi(work.get("doi"))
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
    """Add primary_doi (published DOI for PMC preprint records) and alternate_doi."""
    cache_path = cache_dir or Path(DEFAULT_CACHE_DIR)
    refs: dict[str, list[tuple[str, str]]] = {}
    for pmcid in pairs["pmcid"].unique().to_list():
        xml = _cached_xml(pmcid, cache_path)
        root = _parse_xml(xml) if xml and b"published-article" in xml else None
        refs[pmcid] = _published_article_refs(root) if root is not None else []

    all_refs = [ref for rs in refs.values() for ref in rs if ref[0] != "doi"]
    converted = (
        _resolve_published_ids(all_refs, cache_path, open_alex_tokens_file) if all_refs else {}
    )

    published: dict[str, str | None] = {}
    for pmcid, rs in refs.items():
        dois = [_clean_doi(ref) if kind == "doi" else converted.get(ref) for kind, ref in rs]
        published[pmcid] = next((d for d in dois if d), None)

    with_published = pairs.with_columns(
        pl.col("pmcid")
        .replace_strict(published, default=None, return_dtype=pl.String)
        .alias("published_doi")
    )
    has_published = pl.col("published_doi").is_not_null() & (
        pl.col("published_doi") != pl.col("doi")
    )
    return with_published.with_columns(
        pl.when(has_published)
        .then(pl.col("published_doi"))
        .otherwise(pl.col("doi"))
        .alias("primary_doi"),
        pl.when(has_published).then(pl.col("doi")).otherwise(None).alias("alternate_doi"),
    )


###############################################################################
# Annotation sheets for Eva


SHEET_SIZE = 40
BAND_SIZE = 20
SHEET2_BANDS = [("0.999-0.9994", 0.999, ARMM_THRESHOLD), ("0.99-0.999", 0.99, 0.999)]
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


def _sheet_rows(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    return df.with_row_index("row", offset=1).select(
        (pl.lit(prefix) + pl.col("row").cast(pl.String).str.zfill(3)).alias("pair_id"),
        "primary_doi",
        "alternate_doi",
        ("https://doi.org/" + pl.col("primary_doi")).alias("doi_url"),
        ("https://pmc.ncbi.nlm.nih.gov/articles/" + pl.col("pmcid") + "/").alias("article_url"),
        pl.col("openalex_title").alias("title"),
        pl.col("publication_date").cast(pl.String).str.slice(0, 4).alias("year"),
        ("https://github.com/" + pl.col("repo_owner") + "/" + pl.col("repo_name")).alias(
            "repo_url"
        ),
        pl.col("url").alias("original_link_url"),
        pl.col("sections").list.join("; ").alias("link_sections"),
        pl.col("contexts").list.first().str.slice(0, 300).alias("link_context"),
        pl.lit("").alias("label"),
        pl.lit("").alias("notes"),
        pl.col("armm_confidence").alias("confidence"),
        "band",
    )


def make_annotation_sheets(
    scored: pl.DataFrame,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    cache_dir: str | Path | None = None,
    source: str = "pmc",
) -> dict[str, int]:
    """Write two blind 40-row sheets (general >= 0.9994; availability near misses) and keys.

    Labels to fill: own code / used or cited / unclear. Returns the row count per band.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    matches = scored.filter(pl.col("enrichment_ok") & (pl.col("armm_label") == "match")).sort(
        "doi", "repo_identifier"
    )
    confidence = pl.col("armm_confidence")

    passing = matches.filter(confidence >= ARMM_THRESHOLD)
    general = passing.sample(n=min(SHEET_SIZE, passing.height), seed=seed).with_columns(
        pl.lit(">=0.9994").alias("band")
    )
    availability = matches.filter(pl.col("in_availability_statement"))
    band_frames: list[pl.DataFrame] = []
    counts: dict[str, int] = {"sheet1 >=0.9994": general.height}
    for name, low, high in SHEET2_BANDS:
        band = availability.filter((confidence >= low) & (confidence < high))
        if band.height < BAND_SIZE:
            print(f"Band {name} has only {band.height} pairs; taking all of them")
        band = band.sample(n=min(BAND_SIZE, band.height), seed=seed)
        band_frames.append(band.with_columns(pl.lit(name).alias("band")))
        counts[f"sheet2 {name}"] = band.height
    near_misses = pl.concat(band_frames).sample(fraction=1.0, seed=seed, shuffle=True)

    cache_path = Path(cache_dir) if cache_dir else None
    for sheet, frame, prefix in [
        ("sheet1-general-40", general, f"{source}-g"),
        ("sheet2-availability-40", near_misses, f"{source}-a"),
    ]:
        rows = _sheet_rows(add_primary_and_alternate_dois(frame, cache_path), prefix)
        rows.select(SHEET_COLUMNS).write_csv(out_path / f"eva-annotation-{source}-{sheet}.csv")
        rows.select("pair_id", "confidence", "band").write_csv(
            out_path / f"eva-annotation-{source}-{sheet}-key.csv"
        )
    print(f"Annotation sheet rows: {counts}")
    return counts
