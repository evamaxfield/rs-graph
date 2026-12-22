#!/usr/bin/env python

"""GitHub links in arXiv LaTeX source (bulk S3 tars), scored with the ARMM."""

from __future__ import annotations

import gzip
import io
import random
import re
import tarfile
import time
import traceback
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import polars as pl

from .. import types
from ..utils import code_host_parsing

###############################################################################

SOURCE_NAME = "arxiv-github"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_N_TARS = 200
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
ARMM_BATCH_SIZE = 64
ARXIV_BUCKET = "arxiv"
ARXIV_REGION = "us-east-1"
MANIFEST_KEY = "src/arXiv_src_manifest.xml"
CONTEXT_CHARS = 200
MAX_BRACE_SPAN = 20000
MAX_MEMBER_BYTES = 200_000_000
TEXT_SUFFIXES = (".tex", ".ltx", ".latex", ".bbl")
AVAILABILITY_SECTIONS = ("code_availability", "data_availability")

PairKey = tuple[str, str]
Span = tuple[int, int]

GITHUB_URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)/[^\s<>\"'{}\\|^`]*",
    re.IGNORECASE,
)
TRAILING_PUNCTUATION = ".,;:)]}'\"~"
COMMENT_PATTERN = re.compile(r"(?<!\\)%.*")
LATEX_ESCAPES = [
    (re.compile(r"\\(?:_|textunderscore(?:\{\})?\s?)"), "_"),
    (re.compile(r"\\#"), "#"),
    (re.compile(r"\\&"), "&"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"\\(?:~|textasciitilde)(?:\{\})?"), "~"),
    (re.compile(r"\\-|\\allowbreak(?:\{\})?|\\linebreak(?:\[\d\])?|\\penalty0"), ""),
    (re.compile(r"\{\}"), ""),
]
SECTION_COMMAND = re.compile(
    r"\\(?:sub)*section\*?\s*(?:\[[^\]]*\])?\s*\{|\\paragraph\*?\s*\{|\\chapter\*?\s*\{"
)
ENV_SECTIONS = {
    "abstract": "abstract",
    "thebibliography": "reference_list",
    "acknowledgments": "acknowledgements",
    "acknowledgements": "acknowledgements",
    "acknowledgment": "acknowledgements",
    "acknowledgement": "acknowledgements",
    "tabular": "table",
    "tabular*": "table",
    "tabularx": "table",
    "table": "table",
    "table*": "table",
    "figure": "figure_caption",
    "figure*": "figure_caption",
}
BRACE_COMMANDS = {
    "abstract": "abstract",
    "footnote": "footnote",
    "footnotetext": "footnote",
    "thanks": "title_footnote",
    "caption": "figure_caption",
    "title": "title",
}
AVAILABILITY_TITLE_PATTERN = re.compile(
    r"availab|reproducib|open[- ]source|source code|code release|data and code",
    re.IGNORECASE,
)
AVAILABILITY_SENTENCE_PATTERN = re.compile(
    r"\b(code|codes|implementation|software|package|library|toolkit|datasets?|data|models?"
    r"|scripts?|source)\b[^.]{0,80}?\b(is|are|will be|has been|have been|can be|were|was)\s+"
    r"(made\s+)?(publicly\s+|freely\s+|openly\s+)?"
    r"(available|released|accessible|found|obtained|downloaded)"
    r"|\b(publicly|freely|openly)\s+available|\bavailable\s+(at|on|from|online|via)\b"
    r"|\bcode\s*:|\bproject page\b",
    re.IGNORECASE,
)
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_API_BATCH = 100
ARXIV_API_DELAY_SECONDS = 3
ARXIV_API_RETRIES = 4
ARXIV_API_BACKOFF_SECONDS = 30
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
ANNOTATION_SIZE = 40
ANNOTATION_BANDS = [("0.999-0.9994", 0.999, ARMM_THRESHOLD), ("0.99-0.999", 0.99, 0.999)]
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
CODE_WORD_PATTERN = re.compile(r"\b(code|software|implementation|reproducib)", re.IGNORECASE)
SEC_TITLE_SECTIONS = [
    (re.compile(r"acknowledg", re.IGNORECASE), "acknowledgements"),
    (re.compile(r"method|material|implementation|experiment|setup", re.IGNORECASE), "methods"),
    (re.compile(r"result|discussion|evaluation", re.IGNORECASE), "results_discussion"),
    (re.compile(r"introduction|background|related", re.IGNORECASE), "introduction"),
    (re.compile(r"conclusion|summary|future", re.IGNORECASE), "conclusion"),
]
OLD_STYLE_ID = re.compile(r"^([a-z-]+(?:\.[A-Z]{2})?)(\d{7})$")

PAPERS_SCHEMA: dict[str, Any] = {
    "arxiv_id": pl.String,
    "tar": pl.String,
    "yymm": pl.String,
    "kind": pl.String,
    "n_text_files": pl.Int64,
    "n_github_hits": pl.Int64,
    "n_parsed_repos": pl.Int64,
}
HITS_SCHEMA: dict[str, Any] = {
    "arxiv_id": pl.String,
    "file": pl.String,
    "url": pl.String,
    "section": pl.String,
    "section_title": pl.String,
    "context": pl.String,
    "parse_status": pl.String,
    "repo_owner": pl.String,
    "repo_name": pl.String,
    "repo_identifier": pl.String,
}

###############################################################################
# Step 1: manifest and tar sample


def load_manifest(manifest_path: str) -> pl.DataFrame:
    """Read the bulk-source manifest into one row per tar."""
    root = ET.parse(manifest_path).getroot()
    rows = [
        {
            "filename": f.findtext("filename"),
            "yymm": f.findtext("yymm"),
            "num_items": int(f.findtext("num_items") or 0),
            "size": int(f.findtext("size") or 0),
        }
        for f in root.findall("file")
    ]
    return pl.DataFrame(rows).sort("filename")


def sample_tars(manifest: pl.DataFrame, n_tars: int, seed: int) -> list[str]:
    """Draw a simple random sample of tars; each holds one month of papers."""
    names = manifest["filename"].to_list()
    return sorted(random.Random(seed).sample(names, min(n_tars, len(names))))


###############################################################################
# Step 2: LaTeX link and section extraction


def _arxiv_id_from_member(name: str) -> str:
    stem = name.rsplit("/", 1)[-1]
    for suffix in (".gz", ".pdf"):
        stem = stem.removesuffix(suffix)
    if match := OLD_STYLE_ID.match(stem):
        return f"{match.group(1)}/{match.group(2)}"
    return stem


def _brace_end(text: str, open_index: int) -> int:
    depth = 0
    limit = min(len(text), open_index + MAX_BRACE_SPAN)
    i = open_index
    while i < limit:
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return limit


def _labelled_spans(text: str) -> list[tuple[Span, str]]:
    spans: list[tuple[Span, str]] = []
    for env, section in ENV_SECTIONS.items():
        begin = re.compile(r"\\begin\s*\{" + re.escape(env) + r"\}")
        end = re.compile(r"\\end\s*\{" + re.escape(env) + r"\}")
        for match in begin.finditer(text):
            end_match = end.search(text, match.end())
            spans.append(
                ((match.start(), end_match.end() if end_match else len(text)), section)
            )
    for command, section in BRACE_COMMANDS.items():
        pattern = re.compile(r"\\" + command + r"\s*(?:\[[^\]]*\])?\s*\{")
        for match in pattern.finditer(text):
            spans.append(((match.start(), _brace_end(text, match.end() - 1)), section))
    return spans


def _section_titles(text: str) -> list[tuple[int, str]]:
    titles: list[tuple[int, str]] = []
    for match in SECTION_COMMAND.finditer(text):
        end = _brace_end(text, match.end() - 1)
        titles.append((match.start(), " ".join(text[match.end() : end].split())[:120]))
    return titles


def _title_section(title: str) -> str | None:
    if AVAILABILITY_TITLE_PATTERN.search(title):
        return "code_availability" if CODE_WORD_PATTERN.search(title) else "data_availability"
    for pattern, section in SEC_TITLE_SECTIONS:
        if pattern.search(title):
            return section
    return None


def _classify(
    position: int,
    spans: list[tuple[Span, str]],
    titles: list[tuple[int, str]],
    document_start: int,
    appendix_start: int | None,
) -> tuple[str, str]:
    """Innermost labelled span wins; otherwise the nearest preceding section title."""
    containing = [
        (end - start, section) for (start, end), section in spans if start <= position < end
    ]
    previous = [title for start, title in titles if start < position]
    title = previous[-1] if previous else ""
    if containing:
        return min(containing)[1], title
    if position < document_start:
        return "preamble", title
    if title and (section := _title_section(title)):
        return section, title
    if appendix_start is not None and position > appendix_start:
        return "appendix", title
    return ("body_other" if title else "front_matter"), title


def _clean_latex(raw: str) -> str:
    lines = [COMMENT_PATTERN.sub("", line) for line in raw.split("\n")]
    text = "\n".join(lines)
    for pattern, replacement in LATEX_ESCAPES:
        text = pattern.sub(replacement, text)
    return text


def extract_github_links(name: str, raw: str) -> list[dict[str, str]]:
    """Find GitHub URLs in one LaTeX or .bbl file, with the section each sits in."""
    if "github" not in raw.lower():
        return []
    text = _clean_latex(raw)
    lower = text.lower()
    if "github" not in lower:
        return []
    is_bbl = name.lower().endswith(".bbl")
    spans = [] if is_bbl else _labelled_spans(text)
    titles = [] if is_bbl else _section_titles(text)
    begin_doc = lower.find("\\begin{document}")
    document_start = begin_doc if begin_doc >= 0 else 0
    appendix_match = re.search(r"\\appendix\b|\\begin\{appendix", text)
    appendix_start = appendix_match.start() if appendix_match else None

    hits: dict[tuple[str, str], dict[str, str]] = {}
    for match in GITHUB_URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(TRAILING_PUNCTUATION)
        if is_bbl:
            section, title = "reference_list", ""
        else:
            section, title = _classify(
                match.start(), spans, titles, document_start, appendix_start
            )
        if (url, section) in hits:
            continue
        start = max(0, match.start() - CONTEXT_CHARS // 2)
        hits[(url, section)] = {
            "file": name,
            "url": url,
            "section": section,
            "section_title": title,
            "context": " ".join(text[start : start + CONTEXT_CHARS].split()),
        }
    return list(hits.values())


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
# Step 3: read one paper and one tar


def _text_files(payload: bytes) -> tuple[str, list[tuple[str, str]]]:
    """Return the submission kind and its (name, text) LaTeX and .bbl files."""
    if payload[:4] == b"%PDF":
        return "pdf", []
    try:
        data = gzip.decompress(payload)
    except (OSError, EOFError):
        return "unreadable", []
    if data[:4] == b"%PDF":
        return "pdf", []
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as inner:
            files = []
            for member in inner.getmembers():
                if not member.isfile() or not member.name.lower().endswith(TEXT_SUFFIXES):
                    continue
                handle = inner.extractfile(member)
                if handle is not None:
                    files.append((member.name, handle.read().decode("utf-8", "replace")))
            return "tar", files
    except tarfile.TarError:
        pass
    if data[:5] == b"<?xml" or data[:6].lower().startswith(b"<html"):
        return "other", []
    return "single", [("main.tex", data.decode("utf-8", "replace"))]


def scan_paper(
    member_name: str, payload: bytes, tar_name: str, yymm: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    arxiv_id = _arxiv_id_from_member(member_name)
    kind, files = ("pdf", []) if member_name.endswith(".pdf") else _text_files(payload)
    hits: list[dict[str, Any]] = []
    for name, raw in files:
        hits.extend(extract_github_links(name, raw))
    parsed = [{"arxiv_id": arxiv_id, **hit} for hit in parse_links(hits)]
    paper = {
        "arxiv_id": arxiv_id,
        "tar": tar_name,
        "yymm": yymm,
        "kind": kind,
        "n_text_files": len(files),
        "n_github_hits": len(parsed),
        "n_parsed_repos": len(
            {h["repo_identifier"] for h in parsed if h["parse_status"] == "ok"}
        ),
    }
    return paper, parsed


def _iter_tar_members(tar_path: str) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(tar_path) as outer:
        for member in outer:
            if not member.isfile() or member.size > MAX_MEMBER_BYTES:
                continue
            handle = outer.extractfile(member)
            if handle is not None:
                yield member.name, handle.read()


def download_tar(tar_name: str, dest_dir: Path) -> Path:
    """Fetch one requester-pays bulk tar from S3 (run in us-east-1 to avoid transfer cost)."""
    import boto3

    dest = dest_dir / tar_name.rsplit("/", 1)[-1]
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        boto3.client("s3", region_name=ARXIV_REGION).download_file(
            ARXIV_BUCKET, tar_name, str(tmp), ExtraArgs={"RequestPayer": "requester"}
        )
        tmp.replace(dest)
    return dest


def scan_tar(
    tar_name: str, yymm: str, download_dir: str, keep_tar: bool = False
) -> dict[str, Any]:
    """Download and scan one bulk tar; return its papers, hits and timings."""
    started = time.perf_counter()
    path = download_tar(tar_name, Path(download_dir))
    downloaded = time.perf_counter()
    papers: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    error: str | None = None
    try:
        for member_name, payload in _iter_tar_members(str(path)):
            try:
                paper, paper_hits = scan_paper(member_name, payload, tar_name, yymm)
            except Exception as e:
                paper = {
                    "arxiv_id": _arxiv_id_from_member(member_name),
                    "tar": tar_name,
                    "yymm": yymm,
                    "kind": f"error: {type(e).__name__}",
                    "n_text_files": 0,
                    "n_github_hits": 0,
                    "n_parsed_repos": 0,
                }
                paper_hits = []
            papers.append(paper)
            hits.extend(paper_hits)
    except (tarfile.TarError, OSError) as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        size = path.stat().st_size
        if not keep_tar:
            path.unlink(missing_ok=True)
    return {
        "tar": tar_name,
        "papers": papers,
        "hits": hits,
        "bytes": size,
        "download_seconds": downloaded - started,
        "parse_seconds": time.perf_counter() - downloaded,
        "error": error,
    }


def scan(
    manifest_path: str,
    download_dir: str,
    n_tars: int = DEFAULT_N_TARS,
    seed: int = DEFAULT_SEED,
    workers: int = 8,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Scan a random set of bulk tars; return papers, link hits and per-tar timings."""
    manifest = load_manifest(manifest_path)
    chosen = sample_tars(manifest, n_tars, seed)
    yymm_of = dict(zip(manifest["filename"], manifest["yymm"], strict=True))
    Path(download_dir).mkdir(parents=True, exist_ok=True)
    print(f"Manifest tars: {len(manifest)}; sampled: {len(chosen)}", flush=True)

    papers: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    wall_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(scan_tar, t, yymm_of[t], download_dir) for t in chosen]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            papers.extend(result["papers"])
            hits.extend(result["hits"])
            timings.append(
                {
                    k: result[k]
                    for k in ("tar", "bytes", "download_seconds", "parse_seconds", "error")
                }
                | {"n_papers": len(result["papers"])}
            )
            print(
                f"[{done}/{len(chosen)}] {result['tar']} papers={len(result['papers'])} "
                f"elapsed={time.perf_counter() - wall_start:.0f}s",
                flush=True,
            )
    papers_df = pl.DataFrame(papers, schema=PAPERS_SCHEMA)
    hits_df = pl.DataFrame(hits, schema=HITS_SCHEMA)
    timings_df = pl.DataFrame(timings, infer_schema_length=None).with_columns(
        pl.lit(time.perf_counter() - wall_start).alias("scan_wall_seconds")
    )
    print(f"Papers scanned: {len(papers_df)}; hits: {len(hits_df)}", flush=True)
    return papers_df, hits_df, timings_df


###############################################################################
# Step 4: sample linking papers, build pairs, drop RS-Graph pairs, flag PwC


def arxiv_doi(arxiv_id: str) -> str:
    return f"10.48550/arxiv.{arxiv_id}".lower()


def sample_papers(
    papers_df: pl.DataFrame,
    hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample papers with a parsed repo and return one row per new (doi, repo) pair."""
    from . import pwc_unofficial

    ok_hits = hits_df.filter(pl.col("parse_status") == "ok")
    eligible = papers_df.filter(pl.col("arxiv_id").is_in(ok_hits["arxiv_id"].implode())).sort(
        "arxiv_id"
    )
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    print(f"Eligible papers: {len(eligible)}; sampled: {len(sampled)}")

    pairs = (
        ok_hits.join(sampled.select("arxiv_id", "yymm"), on="arxiv_id")
        .with_columns(
            pl.col("arxiv_id").map_elements(arxiv_doi, return_dtype=pl.String).alias("doi")
        )
        .group_by("doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("arxiv_id").first(),
            pl.col("yymm").first(),
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("section").unique().sort().alias("sections"),
            pl.col("section_title").unique().alias("section_titles"),
            pl.len().alias("n_mentions"),
            pl.col("context").alias("contexts"),
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )
    pairs = flag_availability(pairs)
    pairs = flag_pwc(pairs)
    print(f"Candidate (doi, repo) pairs: {len(pairs)}")

    full_dir = rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
    kept_primary = pwc_unofficial.drop_existing_rs_graph_pairs(pairs, full_dir)
    kept = drop_alternate_doi_pairs(kept_primary, full_dir)
    stats = {
        "eligible_papers": len(eligible),
        "sampled_papers": len(sampled),
        "candidate_pairs": len(pairs),
        "dropped_existing_primary_doi": len(pairs) - len(kept_primary),
        "dropped_existing_alternate_doi": len(kept_primary) - len(kept),
    }
    return kept, stats


def _availability_sentence(contexts: Any) -> bool:
    if contexts is None:
        return False
    return any(AVAILABILITY_SENTENCE_PATTERN.search(c) for c in contexts if c)


def flag_availability(pairs: pl.DataFrame) -> pl.DataFrame:
    """Flag links in an availability section or a sentence like "code is available at"."""
    return pairs.with_columns(
        (
            pl.col("sections")
            .list.eval(pl.element().is_in(list(AVAILABILITY_SECTIONS)))
            .list.any()
            | pl.col("contexts").map_elements(_availability_sentence, return_dtype=pl.Boolean)
        ).alias("in_availability_statement")
    )


def drop_alternate_doi_pairs(df: pl.DataFrame, rs_graph_full_dir: str) -> pl.DataFrame:
    """Drop pairs RS-Graph holds under the published DOI, with the arXiv DOI as an alternate."""
    full_dir = Path(rs_graph_full_dir)
    alternates = pl.read_parquet(
        full_dir / "document_alternate_doi.parquet", columns=["document_id", "doi"]
    ).with_columns(pl.col("doi").str.to_lowercase())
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
        links.join(alternates, on="document_id")
        .join(repositories, on="repository_id")
        .select("doi", "repo_identifier")
        .unique()
    )
    kept = df.join(existing, on=["doi", "repo_identifier"], how="anti").with_columns(
        pl.col("doi").is_in(alternates["doi"].implode()).alias("paper_in_rs_graph_alternate")
    )
    print(f"Dropped as in RS-Graph under an alternate DOI: {len(df) - len(kept)}")
    return kept


def flag_pwc(pairs: pl.DataFrame) -> pl.DataFrame:
    """Mark pairs that the Papers with Code snapshot links, official or not."""
    from . import pwc

    official: set[PairKey] = set()
    unofficial: set[PairKey] = set()
    pwc_ids: set[str] = set()
    for item in pwc._get_raw_data():
        arxiv_id = item.get("paper_arxiv_id")
        if not arxiv_id:
            continue
        pwc_ids.add(arxiv_doi(arxiv_id))
        try:
            parsed = code_host_parsing.parse_code_host_url(item["repo_url"])
        except ValueError:
            continue
        if parsed.host != "github" or not parsed.owner or not parsed.name:
            continue
        key = (arxiv_doi(arxiv_id), f"{parsed.owner}/{parsed.name}".lower())
        (official if item["is_official"] else unofficial).add(key)

    def _status(row: dict[str, Any]) -> str:
        key = (row["doi"], row["repo_identifier"])
        if key in official:
            return "official"
        if key in unofficial:
            return "unofficial"
        return "paper_only" if row["doi"] in pwc_ids else "absent"

    return pairs.with_columns(
        pl.struct("doi", "repo_identifier")
        .map_elements(_status, return_dtype=pl.String)
        .alias("pwc_status")
    )


###############################################################################
# Step 5: enrich and score with the ARMM only (no author-developer matching)


def enrich(
    pairs: pl.DataFrame,
    github_tokens_file: str,
    open_alex_tokens_file: str,
    cache_dir: str,
) -> tuple[pl.DataFrame, dict[PairKey, Any], list[types.ErrorResult]]:
    """Fetch OpenAlex and GitHub data; return the table, ARMM inputs and errors."""
    from . import pwc_unofficial

    cache_path = Path(cache_dir)
    rows = pairs.to_dicts()
    articles = pwc_unofficial._fetch_articles(
        sorted({row["doi"] for row in rows}), open_alex_tokens_file, cache_path
    )
    repos = pwc_unofficial._fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in rows}),
        github_tokens_file,
        cache_path,
    )
    errors: dict[PairKey, types.ErrorResult] = {}
    armm_inputs: dict[PairKey, Any] = {}
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        key = (row["doi"], row["repo_identifier"])
        article_result = articles[row["doi"]]
        repo_result = repos[row["repo_identifier"]]
        out: dict[str, Any] = {**row}
        if isinstance(article_result, types.ErrorResult):
            errors[key] = article_result
        elif isinstance(repo_result, types.ErrorResult):
            errors[key] = repo_result
        else:
            try:
                armm_inputs[key] = pwc_unofficial._build_armm_input(article_result, repo_result)
                out.update(
                    pwc_unofficial._enriched_fields(
                        {"arxiv_id": row["arxiv_id"]}, article_result, repo_result
                    )
                )
            except Exception as e:
                errors[key] = types.ErrorResult(
                    source=SOURCE_NAME,
                    step="build-model-inputs",
                    identifier=f"{key[0]} {key[1]}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
        error = errors.get(key)
        out["enrichment_ok"] = key in armm_inputs
        out["error_step"] = error.step if error else None
        out_rows.append(out)
    print(f"Enriched ok: {len(armm_inputs)}; enrichment errors: {len(errors)}")
    return pl.DataFrame(out_rows, infer_schema_length=None), armm_inputs, list(errors.values())


def score_armm(armm_inputs: dict[PairKey, Any]) -> dict[PairKey, dict[str, Any]]:
    """Run the ARMM in batches on the local device and map results back by identity."""
    from sci_soft_models import binary_article_repo_em

    from ..enrichment import entity_matching

    model = entity_matching._get_article_repo_model()
    keys = list(armm_inputs)
    matched: dict[PairKey, dict[str, Any]] = {}
    for start in range(0, len(keys), ARMM_BATCH_SIZE):
        batch = keys[start : start + ARMM_BATCH_SIZE]
        id_to_key = {id(armm_inputs[k].article_details): k for k in batch}
        for result in binary_article_repo_em.match_articles_and_repositories(
            inference_ready_article_repository_pairs=[armm_inputs[k] for k in batch],
            model_choice="optimized",
            loaded_binary_article_repo_em_model=model,
            skip_pairs_with_missing_or_short_readme=False,
        ):
            matched[id_to_key[id(result.article_details)]] = {
                "armm_label": "match",
                "armm_confidence": result.confidence,
                "armm_model_name": result.model_name,
                "armm_model_version": result.model_version,
            }
    details = binary_article_repo_em.get_model_details("optimized")
    return {
        key: matched.get(
            key,
            {
                "armm_label": "no-match",
                "armm_confidence": None,
                "armm_model_name": details.name,
                "armm_model_version": details.version,
            },
        )
        for key in keys
    }


def add_scores(enriched: pl.DataFrame, scores: dict[PairKey, dict[str, Any]]) -> pl.DataFrame:
    rows = []
    for row in enriched.to_dicts():
        score = scores.get((row["doi"], row["repo_identifier"]), {})
        confidence = score.get("armm_confidence")
        rows.append(
            {
                **row,
                "armm_label": score.get("armm_label"),
                "armm_confidence": confidence,
                "armm_model_name": score.get("armm_model_name"),
                "armm_model_version": score.get("armm_model_version"),
                "pass_09994": confidence is not None and confidence >= ARMM_THRESHOLD,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


###############################################################################


def fetch_published_dois(arxiv_ids: list[str], cache_path: str | None = None) -> pl.DataFrame:
    """Look up the journal DOI and journal reference that arXiv records for each paper."""
    import requests

    if cache_path and Path(cache_path).exists():
        cached = pl.read_parquet(cache_path)
        if set(arxiv_ids) <= set(cached["arxiv_id"].to_list()):
            return cached.filter(pl.col("arxiv_id").is_in(arxiv_ids))

    rows: list[dict[str, str | None]] = []
    unique_ids = sorted(set(arxiv_ids))
    for start in range(0, len(unique_ids), ARXIV_API_BATCH):
        batch = unique_ids[start : start + ARXIV_API_BATCH]
        for attempt in range(1, ARXIV_API_RETRIES + 1):
            response = requests.get(
                ARXIV_API_URL,
                params={"id_list": ",".join(batch), "max_results": len(batch)},
                headers={"User-Agent": "rs-graph-research"},
                timeout=60,
            )
            if response.status_code != 429 or attempt == ARXIV_API_RETRIES:
                break
            time.sleep(ARXIV_API_BACKOFF_SECONDS * attempt)
        response.raise_for_status()
        found: dict[str, dict[str, str | None]] = {}
        for entry in ET.fromstring(response.content).findall("atom:entry", ATOM_NS):
            entry_id = (entry.findtext("atom:id", "", ATOM_NS) or "").split("/abs/")[-1]
            base_id = re.sub(r"v\d+$", "", entry_id)
            doi = entry.findtext("arxiv:doi", None, ATOM_NS)
            found[base_id] = {
                "published_doi": doi.strip().lower() if doi else None,
                "journal_ref": entry.findtext("arxiv:journal_ref", None, ATOM_NS),
            }
        for arxiv_id in batch:
            info = found.get(arxiv_id, {"published_doi": None, "journal_ref": None})
            rows.append({"arxiv_id": arxiv_id, **info})
        time.sleep(ARXIV_API_DELAY_SECONDS)

    published = pl.DataFrame(
        rows,
        schema={"arxiv_id": pl.String, "published_doi": pl.String, "journal_ref": pl.String},
    )
    if cache_path:
        published.write_parquet(cache_path)
    print(f"arXiv records a journal DOI for {published['published_doi'].is_not_null().sum()}")
    return published


def add_published_dois(scored: pl.DataFrame, published: pl.DataFrame) -> pl.DataFrame:
    """Make the journal DOI primary where arXiv has one; keep the arXiv DOI as the alternate."""
    return (
        scored.drop("published_doi", "journal_ref", strict=False)
        .join(published, on="arxiv_id", how="left")
        .with_columns(
            pl.coalesce("published_doi", "doi").alias("primary_doi"),
            pl.when(pl.col("published_doi").is_not_null())
            .then(pl.col("doi"))
            .otherwise(None)
            .alias("alternate_doi"),
        )
    )


def drop_published_doi_pairs(
    df: pl.DataFrame,
    rs_graph_full_dir: str | None = None,
) -> pl.DataFrame:
    """Drop pairs RS-Graph already holds under the journal DOI as primary or alternate."""
    full_dir = Path(rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR)
    documents = pl.concat(
        [
            pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"]).rename(
                {"id": "document_id"}
            ),
            pl.read_parquet(
                full_dir / "document_alternate_doi.parquet", columns=["document_id", "doi"]
            ),
        ]
    ).with_columns(pl.col("doi").str.to_lowercase())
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
        links.join(documents, on="document_id")
        .join(repositories, on="repository_id")
        .select(pl.col("doi").alias("published_doi"), "repo_identifier")
        .unique()
    )
    kept = df.join(existing, on=["published_doi", "repo_identifier"], how="anti")
    print(f"Dropped as in RS-Graph under the journal DOI: {len(df) - len(kept)}")
    return kept


def _scored_with_dois(
    scored_pairs_path: str,
    published_dois_path: str | None,
    rs_graph_full_dir: str | None,
) -> pl.DataFrame:
    scored = pl.read_parquet(scored_pairs_path)
    published = fetch_published_dois(scored["arxiv_id"].unique().to_list(), published_dois_path)
    return drop_published_doi_pairs(add_published_dois(scored, published), rs_graph_full_dir)


def get_dataset(
    scored_pairs_path: str = "outputs/arxiv-github-pairs-scored-new.parquet",
    published_dois_path: str | None = "outputs/arxiv-published-dois.parquet",
    rs_graph_full_dir: str | None = None,
    **kwargs: Any,
) -> types.SuccessAndErroredResultsLists[types.BasicRepositoryDocumentPair]:
    """Return every scored pair the ARMM matches at confidence >= 0.9994.

    The journal DOI is the paper DOI when arXiv records one; the arXiv DOI is kept as the
    alternate in paper_extra_data.
    """
    scored = _scored_with_dois(scored_pairs_path, published_dois_path, rs_graph_full_dir)
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["primary_doi"],
            paper_extra_data={
                "alternate_doi": row["alternate_doi"],
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row.get("armm_model_name", row.get("model_name")),
                "armm_model_version": row.get("armm_model_version", row.get("model_version")),
                "arxiv_id": row["arxiv_id"],
            },
        )
        for row in scored.filter(
            (pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD)
        ).to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(pairs)}")
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=[])


def _sheet_rows(df: pl.DataFrame, prefix: str, availability_only: bool) -> pl.DataFrame:
    rows = []
    for i, row in enumerate(df.to_dicts(), start=1):
        contexts = row["contexts"] or [""]
        if availability_only:
            contexts = [
                c for c in contexts if AVAILABILITY_SENTENCE_PATTERN.search(c)
            ] or contexts
        sections = list(row["sections"] or [])
        if row["in_availability_statement"] and "availability" not in sections:
            sections.append("availability")
        date = row.get("publication_date")
        rows.append(
            {
                "pair_id": f"{prefix}{i:03d}",
                "primary_doi": row["primary_doi"],
                "alternate_doi": row["alternate_doi"] or "",
                "doi_url": f"https://doi.org/{row['primary_doi']}",
                "article_url": f"https://arxiv.org/abs/{row['arxiv_id']}",
                "title": row.get("openalex_title") or "",
                "year": str(date.year) if date else "",
                "repo_url": row["repo_url"],
                "original_link_url": row["url"],
                "link_sections": "; ".join(sections),
                "link_context": " ".join(contexts[0].split())[:300],
                "label": "",
                "notes": "",
                "confidence": row["armm_confidence"],
                "band": row["band"],
            }
        )
    return pl.DataFrame(rows)


def make_annotation_sheets(
    scored_pairs_path: str = "outputs/arxiv-github-pairs-scored-new.parquet",
    out_dir: str = "review",
    published_dois_path: str | None = "outputs/arxiv-published-dois.parquet",
    rs_graph_full_dir: str | None = None,
    seed: int = DEFAULT_SEED,
    n_rows: int = ANNOTATION_SIZE,
) -> dict[str, int]:
    """Write Eva's two blind annotation sheets and their confidence keys.

    Sheet 1: n_rows random pairs at >= 0.9994, any section, github.com and github.io links.
    Sheet 2: availability links, half at 0.999-0.9994 and half at 0.99-0.999. A short band is
    taken whole and not filled from the other band. Labels: own code / used or cited / unclear.
    """
    scored = flag_availability(
        _scored_with_dois(scored_pairs_path, published_dois_path, rs_graph_full_dir)
    ).filter(pl.col("armm_label") == "match")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    passing = scored.filter(pl.col("armm_confidence") >= ARMM_THRESHOLD).sort(
        "doi", "repo_identifier"
    )
    sheet1 = passing.sample(n=min(n_rows, len(passing)), seed=seed, shuffle=True)
    sheet1 = _sheet_rows(sheet1.with_columns(band=pl.lit(">=0.9994")), "arxiv-g", False)

    per_band = n_rows // len(ANNOTATION_BANDS)
    band_frames = []
    counts = {"sheet1_>=0.9994": len(sheet1)}
    for name, low, high in ANNOTATION_BANDS:
        pool = scored.filter(
            pl.col("in_availability_statement")
            & (pl.col("armm_confidence") >= low)
            & (pl.col("armm_confidence") < high)
        ).sort("doi", "repo_identifier")
        picked = pool.sample(n=min(per_band, len(pool)), seed=seed, shuffle=True)
        band_frames.append(picked.with_columns(band=pl.lit(name)))
        counts[f"sheet2_{name}"] = len(picked)
        counts[f"sheet2_{name}_pool"] = len(pool)
    sheet2 = pl.concat(band_frames).sample(fraction=1.0, seed=seed, shuffle=True)
    sheet2 = _sheet_rows(sheet2, "arxiv-a", True)

    for sheet, stem in [
        (sheet1, "eva-annotation-arxiv-sheet1-general-40"),
        (sheet2, "eva-annotation-arxiv-sheet2-availability-40"),
    ]:
        sheet.select(ANNOTATION_COLUMNS).write_csv(out / f"{stem}.csv")
        sheet.select("pair_id", "confidence", "band").write_csv(out / f"{stem}-key.csv")
    print(counts)
    return counts
