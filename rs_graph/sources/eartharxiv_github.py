#!/usr/bin/env python

"""GitHub links in EarthArXiv preprint PDFs, scored with the ARMM to find article code."""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import backoff
import polars as pl
import requests
from tqdm import tqdm

# Imported lazily so the scan and scoring steps run without sci-soft-models installed
if TYPE_CHECKING:
    from .. import types

###############################################################################

SOURCE_NAME = "eartharxiv-github"
API_URL = "https://eartharxiv.org/api/preprints/"
SITE_URL = "https://eartharxiv.org"
USER_AGENT = "rs-graph-research (EarthArXiv GitHub link study)"
API_PAGE_SIZE = 500
FETCH_WORKERS = 4
FETCH_TIMEOUT_SECONDS = 120
MAX_PDF_BYTES = 150 * 1024 * 1024
CONTEXT_CHARS = 200
HEADING_MAX_CHARS = 70
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
AVAILABILITY_SECTIONS = ("availability_statement", "code_availability", "data_availability")
PLATFORM_SECTION = "platform_supplementary_link"

PairKey = tuple[str, str]

GITHUB_URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)/[^\s<>\"'\]\)]*",
    re.IGNORECASE,
)
# A URL broken over a line after /, _ or - continues on the next line
BROKEN_URL_PATTERN = re.compile(
    r"((?:github\.(?:com|io))/(?:[^\s<>\"']*?[/_\-])?)[ \t]*\n(?=[A-Za-z0-9_\-./])",
    re.IGNORECASE,
)
TRAILING_PUNCTUATION = ".,;:)]}'\""
NUMBERING = r"^(?:(?:\d+(?:\.\d+)*|[IVXivx]+|[A-Z])[.)]?\s+)?"
AVAILABILITY_PATTERN = re.compile(
    NUMBERING + r"(?:(?:data|code|software|model|resources?|materials?)"
    r"(?:\s*(?:,|and|&)\s*(?:data|code|software|models?|materials?))*"
    r"\s+(?:and\s+materials\s+)?(?:availability|accessibility)(?:\s+statements?)?"
    r"|availability\s+of\s+(?:data|code|software)[a-z ,&]*"
    r"|open\s+research(?:\s+section)?"
    r"|availability\s+statements?)\b",
    re.IGNORECASE,
)
CODE_WORD_PATTERN = re.compile(r"\b(code|software|model)\b", re.IGNORECASE)
HEADING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            NUMBERING + r"(abstract|summary|key\s*points|plain\s+language\s+summary)\b",
            re.IGNORECASE,
        ),
        "abstract",
    ),
    (re.compile(NUMBERING + r"(introduction|background)\b", re.IGNORECASE), "introduction"),
    (
        re.compile(
            NUMBERING + r"(methods?|methodology|materials?|data\s+and\s+methods?"
            r"|study\s+(area|site)|model\s+description|data\s+sources?)\b",
            re.IGNORECASE,
        ),
        "methods",
    ),
    (
        re.compile(
            NUMBERING + r"(results?|discussions?|conclusions?|summary\s+and\s+conclusions?)\b",
            re.IGNORECASE,
        ),
        "results_discussion",
    ),
    (re.compile(NUMBERING + r"acknowledge?ments?\b", re.IGNORECASE), "acknowledgements"),
    (
        re.compile(
            NUMBERING + r"(references(\s+cited)?|bibliography|literature\s+cited"
            r"|works\s+cited|cited\s+literature)\s*$",
            re.IGNORECASE,
        ),
        "reference_list",
    ),
    (
        re.compile(
            NUMBERING + r"(appendix|appendices|supplementary|supporting\s+information)\b",
            re.IGNORECASE,
        ),
        "appendix",
    ),
]

HITS_SCHEMA: dict[str, Any] = {
    "preprint_pk": pl.Int64,
    "url": pl.String,
    "section": pl.String,
    "origin": pl.String,
    "page": pl.Int64,
    "context": pl.String,
    "parse_status": pl.String,
    "repo_owner": pl.String,
    "repo_name": pl.String,
    "repo_identifier": pl.String,
}
ARTICLES_SCHEMA: dict[str, Any] = {
    "preprint_pk": pl.Int64,
    "preprint_doi": pl.String,
    "published_doi": pl.String,
    "title": pl.String,
    "date_published": pl.String,
    "pub_year": pl.Int64,
    "n_files": pl.Int64,
    "pdf_url": pl.String,
    "fetch_ok": pl.Boolean,
    "parse_ok": pl.Boolean,
    "n_pages": pl.Int64,
    "pdf_bytes": pl.Int64,
    "error": pl.String,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
}

###############################################################################
# Step 1: preprint list from the Janeway API


def _clean_doi(doi: Any) -> str | None:
    if not isinstance(doi, str):
        return None
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip().lower())
    return cleaned or None


def load_preprints(cache_dir: Path, refresh: bool = False) -> list[dict[str, Any]]:
    """Return every EarthArXiv preprint record from the API, cached as JSON."""
    path = cache_dir / "api_preprints.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())

    records: list[dict[str, Any]] = []
    url: str | None = f"{API_URL}?limit={API_PAGE_SIZE}&offset=0"
    while url:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=180)
        response.raise_for_status()
        data = response.json()
        for record in data["results"]:
            if isinstance(record.get("license"), dict):
                record["license"] = record["license"].get("short_name")
            records.append(record)
        url = data.get("next")
        time.sleep(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records))
    return records


def _pdf_urls(record: dict[str, Any]) -> list[str]:
    """Return the PDF URLs, highest download ID (taken as the current version) first."""
    found: list[tuple[int, str]] = []
    for f in record.get("files") or []:
        if f.get("mime_type") != "application/pdf":
            continue
        match = re.search(r"/download/(\d+)/?$", f.get("download_url") or "")
        if match:
            found.append((int(match.group(1)), f"{SITE_URL}{f['download_url']}"))
    return [url for _, url in sorted(found, reverse=True)]


###############################################################################
# Step 2: cached PDF fetch

_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        _thread_local.session = session
    return _thread_local.session


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=4)
def _get(url: str) -> bytes | None:
    response = _session().get(url, timeout=FETCH_TIMEOUT_SECONDS)
    # Some newer file versions are not public yet (403); the caller tries the next one
    if response.status_code in (403, 404):
        return None
    response.raise_for_status()
    return response.content


def fetch_pdf(pk: int, url: str, cache_dir: Path) -> bytes | None:
    """Fetch and cache one preprint's current PDF."""
    pdf_dir = cache_dir / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"{pk}.pdf"
    if path.exists():
        return path.read_bytes()
    content = _get(url)
    if content is not None:
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(path)
    return content


###############################################################################
# Step 3: GitHub links and sections from the PDF


def _urls_in(text: str) -> list[str]:
    if "github" not in text.lower():
        return []
    text = BROKEN_URL_PATTERN.sub(r"\1", text)
    urls = (m.group(0).rstrip(TRAILING_PUNCTUATION) for m in GITHUB_URL_PATTERN.finditer(text))
    return [url for url in urls if url]


def _heading_section(line: str) -> str | None:
    """Return a section when the line reads as a heading, or opens an availability statement."""
    stripped = line.strip()
    if not stripped:
        return None
    if AVAILABILITY_PATTERN.match(stripped):
        label = AVAILABILITY_PATTERN.match(stripped)
        assert label is not None
        if CODE_WORD_PATTERN.search(label.group(0)):
            return "code_availability"
        if re.search(r"open\s+research|availability\s+statement", label.group(0), re.I):
            return "availability_statement"
        return "data_availability"
    if len(stripped) > HEADING_MAX_CHARS:
        return None
    for pattern, section in HEADING_PATTERNS:
        match = pattern.match(stripped)
        # A heading is the whole line, or the label before a colon or full stop
        if match and (len(stripped) - match.end() <= 3 or stripped[match.end()] in ":."):
            return section
    return None


def _context(text: str, url: str) -> str:
    flat = " ".join(text.split())
    core = re.sub(r"^https?://", "", url.lower())
    index = flat.lower().find(core[:40])
    start = max(0, index - CONTEXT_CHARS // 2) if index >= 0 else 0
    return flat[start : start + CONTEXT_CHARS]


LINE_NUMBER_PATTERN = re.compile(r"^\s*\d{1,4}\s*$")
# A trailing full stop usually ends the sentence, so only these mark a cut URL
URL_SEPARATORS = "/_-"


def _clean_block_text(text: str) -> str:
    """Normalise ligatures and drop manuscript line-number lines."""
    text = unicodedata.normalize("NFKC", text)
    return "\n".join(line for line in text.split("\n") if not LINE_NUMBER_PATTERN.match(line))


def _join_next_block(text: str, next_text: str | None) -> str:
    """Join a URL cut off after /, _ or - at a block end to the next block's first token."""
    stripped = text.rstrip()
    if not next_text or not stripped or stripped[-1] not in URL_SEPARATORS:
        return text
    tail = stripped.split()[-1] if stripped.split() else ""
    if "github" not in tail.lower():
        return text
    first = next_text.strip().split()[0] if next_text.strip() else ""
    return f"{stripped}{first}" if first else text


def _url_key(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.)?", "", url.lower()).rstrip("/")


def _drop_truncated(page_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop URLs that are a strict prefix of a longer URL on the same page."""
    keys = {_url_key(h["url"]) for h in page_hits}
    return [
        h
        for h in page_hits
        if not any(k != _url_key(h["url"]) and k.startswith(_url_key(h["url"])) for k in keys)
    ]


def _page_hits(page: Any, section: str, page_number: int) -> tuple[list[dict[str, Any]], str]:
    """Return the page's GitHub hits and the section in force at the end of the page."""
    import pymupdf

    raw = [b for b in page.get_text("blocks", sort=False) if b[6] == 0]
    texts = [_clean_block_text(b[4]) for b in raw]
    blocks: list[tuple[Any, str, str]] = []
    hits: list[dict[str, Any]] = []
    for index, (block, text) in enumerate(zip(raw, texts, strict=True)):
        for line in [line for line in text.split("\n") if line.strip()][:2]:
            if heading := _heading_section(line):
                section = heading
                break
        blocks.append((pymupdf.Rect(block[:4]), section, text))
        next_text = texts[index + 1] if index + 1 < len(texts) else None
        joined = _join_next_block(text, next_text)
        for url in _urls_in(joined):
            hits.append(_hit(url, section, "text", page_number, _context(joined, url)))

    for link in page.get_links():
        uri = re.sub(r"\s+", "", unicodedata.normalize("NFKC", link.get("uri") or ""))
        if "github" not in uri.lower():
            continue
        rect = link.get("from")
        link_section, link_text = section, ""
        for block_rect, block_section, text in blocks:
            if rect is not None and block_rect.intersects(rect):
                link_section, link_text = block_section, text
                break
        for url in _urls_in(uri):
            hits.append(
                _hit(url, link_section, "annotation", page_number, _context(link_text, url))
            )
    return _drop_truncated(hits), section


def _hit(url: str, section: str, origin: str, page: int, context: str) -> dict[str, Any]:
    return {
        "url": url.rstrip(TRAILING_PUNCTUATION),
        "section": section,
        "origin": origin,
        "page": page,
        "context": context,
    }


def extract_github_links(pdf_bytes: bytes) -> tuple[list[dict[str, Any]], int]:
    """Find GitHub URLs in a PDF's text and link annotations, with the section of each."""
    import pymupdf

    hits: dict[tuple[str, str], dict[str, Any]] = {}
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        section = "front_matter"
        for page_number, page in enumerate(doc, start=1):
            page_hits, section = _page_hits(page, section, page_number)
            for hit in page_hits:
                hits.setdefault((hit["url"], hit["section"]), hit)
        n_pages = doc.page_count
    return list(hits.values()), n_pages


def parse_links(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run each URL through the code host parser and record how it went."""
    from ..utils import code_host_parsing

    out: list[dict[str, Any]] = []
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
        if ok and name and name.lower().endswith(".git"):
            name = name[:-4]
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
# Step 4: scan every preprint


def _platform_hits(record: dict[str, Any]) -> list[dict[str, Any]]:
    hits = []
    for supp in record.get("supplementary_files") or []:
        for url in _urls_in(supp.get("url") or ""):
            hits.append(
                {
                    "url": url,
                    "section": PLATFORM_SECTION,
                    "origin": "api_supplementary_files",
                    "page": None,
                    "context": f"{supp.get('label') or ''}: {supp.get('url')}"[:CONTEXT_CHARS],
                }
            )
    return hits


def _scan_one(
    record: dict[str, Any], cache_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pk = int(record["pk"])
    pdf_urls = _pdf_urls(record)
    date_published = record.get("date_published") or record.get("date_submitted")
    article: dict[str, Any] = {
        "preprint_pk": pk,
        "preprint_doi": _clean_doi(record.get("preprint_doi")),
        "published_doi": _clean_doi(record.get("doi")),
        "title": record.get("title"),
        "date_published": date_published,
        "pub_year": int(date_published[:4]) if date_published else None,
        "n_files": len(record.get("files") or []),
        "pdf_url": None,
        "fetch_ok": False,
        "parse_ok": False,
        "n_pages": None,
        "pdf_bytes": None,
        "error": None,
        "n_github_hits": 0,
        "n_parsed_repos": 0,
    }
    raw_hits = _platform_hits(record)
    if not pdf_urls:
        article["error"] = "no_pdf"
    else:
        pdf: bytes | None = None
        for pdf_url in pdf_urls:
            try:
                pdf = fetch_pdf(pk, pdf_url, cache_dir)
            except requests.RequestException as e:
                article["error"] = f"fetch: {e}"[:300]
            if pdf is not None:
                article["pdf_url"], article["error"] = pdf_url, None
                break
        if pdf is not None:
            article["fetch_ok"] = True
            article["pdf_bytes"] = len(pdf)
            if len(pdf) > MAX_PDF_BYTES:
                article["error"] = "pdf_too_large"
            else:
                try:
                    pdf_hits, article["n_pages"] = extract_github_links(pdf)
                    raw_hits.extend(pdf_hits)
                    article["parse_ok"] = True
                except Exception as e:
                    article["error"] = f"parse: {e}"[:300]
        elif article["error"] is None:
            article["error"] = "not_found"

    hits = [{"preprint_pk": pk, **hit} for hit in raw_hits]
    article["n_github_hits"] = len(hits)
    return article, hits


def scan(
    cache_dir: Path, limit: int | None = None, workers: int = FETCH_WORKERS
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan every EarthArXiv preprint; return one table of preprints and one of link hits."""
    records = load_preprints(cache_dir)
    if limit:
        records = records[:limit]
    print(f"Preprints to scan: {len(records)}")

    def _safe(record: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            return _scan_one(record, cache_dir)
        except Exception as e:
            return (
                {"preprint_pk": int(record["pk"]), "error": f"scan: {e}"[:300]},
                [],
            )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            tqdm(executor.map(_safe, records), total=len(records), desc="Scanning EarthArXiv")
        )
    articles_df = pl.DataFrame([a for a, _ in results], schema=ARTICLES_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)
    print(f"Fetched ok: {articles_df['fetch_ok'].sum()}")
    print(f"Parsed ok: {articles_df['parse_ok'].sum()}")
    print(f"With any GitHub hit: {(articles_df['n_github_hits'] > 0).sum()}")
    return articles_df, hits_df


def parse_hits(
    articles_df: pl.DataFrame, hits_df: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Parse the scanned URLs into repos and count parsed repos per preprint."""
    raw = hits_df.drop("parse_status", "repo_owner", "repo_name", "repo_identifier").to_dicts()
    parsed = pl.DataFrame(parse_links(raw), schema=HITS_SCHEMA)
    counts = (
        parsed.filter(pl.col("parse_status") == "ok")
        .group_by("preprint_pk")
        .agg(pl.col("repo_identifier").n_unique().alias("n_parsed_repos"))
    )
    articles_df = (
        articles_df.drop("n_parsed_repos")
        .join(counts, on="preprint_pk", how="left")
        .with_columns(pl.col("n_parsed_repos").fill_null(0))
    )
    print(f"With a parsed GitHub repo: {(articles_df['n_parsed_repos'] > 0).sum()}")
    return articles_df, parsed


###############################################################################
# Step 5: pairs and RS-Graph dedup


def build_pairs(articles_df: pl.DataFrame, hits_df: pl.DataFrame) -> pl.DataFrame:
    """One row per (preprint, repo), keyed by the preprint DOI."""
    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    return (
        ok_hits.join(
            articles_df.select("preprint_pk", "preprint_doi", "published_doi", "pub_year"),
            on="preprint_pk",
        )
        .filter(pl.col("preprint_doi").is_not_null())
        .rename({"preprint_doi": "doi"})
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("preprint_pk").first(),
            pl.col("published_doi").first(),
            pl.col("pub_year").first(),
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("section").unique().sort().alias("sections"),
            pl.col("origin").unique().sort().alias("origins"),
            pl.len().alias("n_mentions"),
            pl.col("context").alias("contexts"),
            pl.col("section")
            .is_in(list(AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
            (pl.col("section") == PLATFORM_SECTION).any().alias("in_platform_metadata"),
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )


def drop_existing_rs_graph_pairs(
    pairs: pl.DataFrame, rs_graph_full_dir: str | None = None
) -> pl.DataFrame:
    """Drop pairs already in RS-Graph under the preprint, published or alternate DOI."""
    full_dir = Path(rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR)
    documents = pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"])
    doc_dois = documents.select(
        pl.col("id").alias("document_id"), pl.col("doi").str.to_lowercase()
    )
    alt_path = full_dir / "document_alternate_doi.parquet"
    if alt_path.exists():
        alt = pl.read_parquet(alt_path)
        doi_col = next(c for c in alt.columns if "doi" in c.lower())
        doc_dois = pl.concat(
            [
                doc_dois,
                alt.select(
                    pl.col("document_id"), pl.col(doi_col).str.to_lowercase().alias("doi")
                ),
            ]
        ).unique()
    repositories = pl.read_parquet(
        full_dir / "repository.parquet", columns=["id", "owner", "name"]
    ).select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links = pl.read_parquet(
        full_dir / "document_repository_link.parquet", columns=["document_id", "repository_id"]
    )
    existing = (
        links.join(doc_dois, on="document_id")
        .join(repositories, on="repository_id")
        .select("doi", "repo_identifier")
        .unique()
    )
    existing_published = existing.rename({"doi": "published_doi"})
    kept = pairs.join(existing, on=["doi", "repo_identifier"], how="anti").join(
        existing_published, on=["published_doi", "repo_identifier"], how="anti"
    )
    known_dois = doc_dois["doi"].implode()
    kept = kept.with_columns(
        (pl.col("doi").is_in(known_dois) | pl.col("published_doi").is_in(known_dois)).alias(
            "paper_in_rs_graph"
        ),
        pl.col("repo_identifier")
        .is_in(repositories["repo_identifier"].implode())
        .alias("repo_in_rs_graph"),
    )
    print(f"Candidate pairs: {len(pairs)}; already in RS-Graph: {len(pairs) - len(kept)}")
    return kept


###############################################################################
# Step 6: enrichment and ARMM scoring (author-developer matching skipped)


def enrich_pairs(
    pairs: pl.DataFrame,
    github_tokens_file: str,
    open_alex_tokens_file: str,
    cache_dir: Path,
) -> tuple[dict[PairKey, Any], dict[PairKey, dict[str, Any]], dict[PairKey, types.ErrorResult]]:
    """Fetch OpenAlex and GitHub data for each pair and build the ARMM inputs."""
    from .. import types
    from . import pwc_unofficial

    rows = pairs.to_dicts()
    articles = pwc_unofficial._fetch_articles(
        sorted({row["doi"] for row in rows}), open_alex_tokens_file, cache_dir
    )
    repos = pwc_unofficial._fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in rows}),
        github_tokens_file,
        cache_dir,
    )

    armm_inputs: dict[PairKey, Any] = {}
    enriched: dict[PairKey, dict[str, Any]] = {}
    errors: dict[PairKey, types.ErrorResult] = {}
    for row in rows:
        key = (row["doi"], row["repo_identifier"])
        article_result = articles[row["doi"]]
        repo_result = repos[row["repo_identifier"]]
        if isinstance(article_result, types.ErrorResult):
            errors[key] = article_result
            continue
        if isinstance(repo_result, types.ErrorResult):
            errors[key] = repo_result
            continue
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
    return armm_inputs, enriched, errors


def build_armm_texts(armm_inputs: dict[PairKey, Any]) -> pl.DataFrame:
    """Format each pair's ARMM input string exactly as sci-soft-models does."""
    from sci_soft_models.binary_article_repo_em import main as armm_main

    return pl.DataFrame(
        [
            {
                "doi": doi,
                "repo_identifier": repo,
                "text": armm_main._prepare_input(
                    article_details=pair.article_details,
                    repository_details=pair.repository_details,
                    model_choice="optimized",
                ),
            }
            for (doi, repo), pair in armm_inputs.items()
        ],
        schema={"doi": pl.String, "repo_identifier": pl.String, "text": pl.String},
    )


def score_texts(texts: pl.DataFrame) -> pl.DataFrame:
    """Score ARMM input strings with the Hugging Face pipeline, as sci-soft-models loads it."""
    from transformers import pipeline

    clf = pipeline(
        "text-classification",
        model="evamxb/binary-article-repo-em-clf-optimized",
        device="cpu",
        trust_remote_code=True,
    )
    outputs = [clf(text)[0] for text in tqdm(texts["text"].to_list(), desc="ARMM")]
    return texts.select("doi", "repo_identifier").with_columns(
        pl.Series("armm_raw_label", [o["label"] for o in outputs]),
        pl.Series("armm_raw_score", [float(o["score"]) for o in outputs]),
    )


def scores_from_table(scored_texts: pl.DataFrame) -> dict[PairKey, dict[str, Any]]:
    """Turn pipeline outputs into ARMM results; only matches carry a confidence."""
    from sci_soft_models import binary_article_repo_em

    details = binary_article_repo_em.get_model_details("optimized")
    out: dict[PairKey, dict[str, Any]] = {}
    for row in scored_texts.to_dicts():
        is_match = row["armm_raw_label"] == "match"
        out[(row["doi"], row["repo_identifier"])] = {
            "label": "match" if is_match else "no-match",
            "confidence": row["armm_raw_score"] if is_match else None,
            "model_name": details.name,
            "model_version": details.version,
        }
    return out


def assemble(
    pairs: pl.DataFrame,
    enriched: dict[PairKey, dict[str, Any]],
    errors: dict[PairKey, types.ErrorResult],
    scores: dict[PairKey, dict[str, Any]],
) -> pl.DataFrame:
    """One output row per pair with enrichment fields, ARMM result and the 0.9994 flag."""
    rows: list[dict[str, Any]] = []
    for row in pairs.to_dicts():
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
    scored_pairs_path: str = "outputs/eartharxiv-github-pairs-scored.parquet",
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every scored pair the ARMM matches at confidence >= 0.9994."""
    from .. import types

    scored = pl.read_parquet(scored_pairs_path)
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["doi"],
            paper_extra_data={
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "eartharxiv_pk": row["preprint_pk"],
                "published_doi": row["published_doi"],
            },
        )
        for row in scored.filter(
            (pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD)
        ).to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(pairs)}")
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=[])
