#!/usr/bin/env python

"""GitHub links in PsyArXiv preprints (OSF), found in PDF/DOCX full text and scored by the ARMM.

The harvest, download and parse steps use no rs_graph imports, so this file also runs on its
own on a remote machine. Parsing, dedup and enrichment import rs_graph helpers lazily.
"""

from __future__ import annotations

import gzip
import importlib
import json
import random
import re
import threading
import time
import traceback
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from io import BytesIO
from pathlib import Path
from typing import Any

import polars as pl
import requests

###############################################################################

SOURCE_NAME = "psyarxiv-github"
PROVIDER = "psyarxiv"
OSF_API = "https://api.osf.io/v2/preprints/"
OSF_DOWNLOAD = "https://osf.io/download/{file_id}/"
PAGE_SIZE = 100
LIST_FIELDS = (
    "title,description,doi,data_links,has_data_links,version,is_latest_version,"
    "date_published,date_withdrawn,reviews_state,primary_file"
)
DEFAULT_SEED = 20261222
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
ARMM_BATCH_SIZE = 64
FETCH_TIMEOUT_SECONDS = 120
CHUNK_TIMEOUT_SECONDS = 600
MAX_FILE_BYTES = 80_000_000
CONTEXT_CHARS = 200
USER_AGENT = "rs-graph-research-sampler/0.1"
AVAILABILITY_SECTIONS = ("code_availability", "data_availability", "osf_data_links_field")

PairKey = tuple[str, str]

URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com|osf\.io)/[^\s<>\"'\])}\u200b]*",
    re.IGNORECASE,
)
TRAILING_PUNCTUATION = ".,;:)]}'\"\u201d\u2019"
URL_JOIN_PATTERN = re.compile(r"[/_\-]$")

HEADING_PREFIX = re.compile(
    r"^\s*(?:(?:[0-9]+(?:\.[0-9]+)*|[IVX]+)\.?\s+|study\s+\d+[a-z]?\s*[:.\-\u2013]?\s*)?",
    re.IGNORECASE,
)
HEADING_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"^(?:(?:data|code|materials?|software|scripts?|analysis|resource)s?"
            r"(?:\s*(?:,|and|&)\s*(?:data|code|materials?|software|scripts?|analysis)s?)*"
            r"\s+(?:availability|accessibility|sharing|access)"
            r"|availability\s+of\s+(?:data|code|materials)"
            r"|open\s+(?:science|practices|data|materials|research)"
            r"|transparency(?:\s+and\s+openness)?|(?:data|code)\s+and\s+(?:code|data)\b)",
            re.IGNORECASE,
        ),
        "availability",
    ),
    (re.compile(r"^abstract\b", re.IGNORECASE), "abstract"),
    (
        re.compile(
            r"^(?:author(?:s|s')?\s+note|acknowledge?ments?|funding|conflicts?\s+of\s+interest"
            r"|competing\s+interests?|declarations?|author\s+contributions?|credit\s+author)",
            re.IGNORECASE,
        ),
        "author_note_declarations",
    ),
    (
        re.compile(r"^(?:references?|bibliography|works\s+cited|literature\s+cited)\b", re.I),
        "reference_list",
    ),
    (
        re.compile(r"^(?:appendix|appendices|supplementa(?:l|ry)|online\s+supplement)", re.I),
        "appendix_supplement",
    ),
    (
        re.compile(r"^(?:introduction|background|the\s+present\s+stud|overview)", re.I),
        "introduction",
    ),
    (
        re.compile(
            r"^(?:methods?\b|materials?\s+and\s+methods?|participants|procedures?\b|measures\b"
            r"|analysis\s+plan|data\s+analys[ie]s|statistical\s+analys[ie]s|design\b"
            r"|stimuli|apparatus|sample\b|preregistration|pre-registration)",
            re.I,
        ),
        "methods",
    ),
    (re.compile(r"^results?\b", re.I), "results_discussion"),
    (re.compile(r"^(?:general\s+)?(?:discussion|conclusions?)\b", re.I), "results_discussion"),
]
CODE_WORD_PATTERN = re.compile(r"\b(code|software|scripts?|syntax)\b", re.IGNORECASE)
MAX_HEADING_CHARS = 70

ARTICLES_SCHEMA: dict[str, Any] = {
    "preprint_id": pl.String,
    "guid": pl.String,
    "primary_file_id": pl.String,
    "file_type": pl.String,
    "n_pages": pl.Int64,
    "n_chars": pl.Int64,
    "n_headings": pl.Int64,
    "fetch_ok": pl.Boolean,
    "error": pl.String,
    "n_github_hits": pl.Int64,
    "n_osf_hits": pl.Int64,
    "scan_seconds": pl.Float64,
}
HITS_SCHEMA: dict[str, Any] = {
    "preprint_id": pl.String,
    "url": pl.String,
    "host": pl.String,
    "section": pl.String,
    "origin": pl.String,
    "context": pl.String,
}

###############################################################################
# Step 1: metadata harvest from the OSF API

# Local copy: this file loads by path, so it cannot import new_source_utils at the top
_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        _thread_local.session = session
    return _thread_local.session


def _get_with_retry(url: str, params: dict[str, Any] | None = None, tries: int = 6) -> Any:
    delay = 5.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            response = _session().get(url, params=params, timeout=FETCH_TIMEOUT_SECONDS)
        except requests.RequestException as e:
            last = e
        else:
            if response.status_code == 404:
                return None
            if response.status_code in (429, 500, 502, 503, 504):
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else delay
                last = requests.HTTPError(f"HTTP {response.status_code}")
                time.sleep(wait)
                delay = min(delay * 2, 300)
                continue
            response.raise_for_status()
            return response
        time.sleep(delay)
        delay = min(delay * 2, 300)
    raise last or RuntimeError(f"failed: {url}")


def _list_params(page: int) -> dict[str, Any]:
    return {
        "filter[provider]": PROVIDER,
        "page[size]": PAGE_SIZE,
        "page": page,
        "sort": "date_created",
        "fields[preprints]": LIST_FIELDS,
    }


def _fetch_page(page: int, cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "pages" / f"page-{page:05d}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    response = _get_with_retry(OSF_API, _list_params(page))
    data = response.json() if response is not None else {"data": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data).encode()))
    tmp.replace(path)
    return data


# Local copy of new_source_utils.clean_doi, for the same reason as the session above
def _strip_doi(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", value.strip().lower()) or None


def _record_row(record: dict[str, Any]) -> dict[str, Any]:
    attrs = record.get("attributes", {})
    links = record.get("links", {})
    primary = record.get("relationships", {}).get("primary_file", {}).get("data") or {}
    preprint_id = record["id"]
    return {
        "preprint_id": preprint_id,
        "guid": preprint_id.split("_v")[0],
        "version": attrs.get("version"),
        "is_latest_version": attrs.get("is_latest_version"),
        "title": attrs.get("title"),
        "abstract": attrs.get("description"),
        "published_doi": _strip_doi(attrs.get("doi")),
        "preprint_doi": _strip_doi(links.get("preprint_doi")),
        "date_published": attrs.get("date_published"),
        "date_withdrawn": attrs.get("date_withdrawn"),
        "reviews_state": attrs.get("reviews_state"),
        "has_data_links": attrs.get("has_data_links"),
        "data_links": [str(x) for x in (attrs.get("data_links") or [])],
        "primary_file_id": primary.get("id"),
    }


def harvest(cache_dir: Path, workers: int = 6) -> pl.DataFrame:
    """List every PsyArXiv preprint version through the OSF API (pages cached)."""
    first = _fetch_page(1, cache_dir)
    total = int(first["links"]["meta"]["total"])
    n_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"OSF lists {total} PsyArXiv preprint versions over {n_pages} pages")

    done = [0]
    lock = threading.Lock()

    def _one(page: int) -> list[dict[str, Any]]:
        data = _fetch_page(page, cache_dir)
        with lock:
            done[0] += 1
            if done[0] % 25 == 0:
                print(f"  pages fetched: {done[0]}/{n_pages}", flush=True)
        return [_record_row(r) for r in data.get("data", [])]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        pages = list(executor.map(_one, range(1, n_pages + 1)))
    df = pl.DataFrame([row for page in pages for row in page], infer_schema_length=None)
    df = df.unique(subset=["preprint_id"], keep="first", maintain_order=True)
    print(f"Unique preprint versions harvested: {len(df)}")
    return df


def scan_frame(metadata: pl.DataFrame, seed: int = DEFAULT_SEED) -> pl.DataFrame:
    """Latest accepted, not withdrawn versions with a primary file, in seeded random order."""
    frame = metadata.filter(
        pl.col("is_latest_version").fill_null(True)
        & (pl.col("reviews_state") == "accepted")
        & pl.col("date_withdrawn").is_null()
        & pl.col("primary_file_id").is_not_null()
    ).sort("preprint_id")
    order = list(range(len(frame)))
    random.Random(seed).shuffle(order)
    return frame[order]


###############################################################################
# Step 2: download one primary file and reduce it to lines and links


def _file_type(data: bytes) -> str:
    if data[:5] == b"%PDF-" or b"%PDF-" in data[:1024]:
        return "pdf"
    if data[:2] == b"PK":
        try:
            with zipfile.ZipFile(BytesIO(data)) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            return "zip_bad"
        if "word/document.xml" in names:
            return "docx"
        if "content.xml" in names:
            return "odt"
        return "zip_other"
    if data[:5] == b"{\\rtf":
        return "rtf"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "doc_ole"
    head = data[:512].lower()
    if b"<html" in head or b"<!doctype html" in head:
        return "html"
    return "other"


class _PoliteLimiter:
    """One request per interval across all threads; a 429 pauses everyone."""

    def __init__(self, interval: float, pause: float) -> None:
        self.interval = interval
        self.pause = pause
        self.next_time = 0.0
        self.lock = threading.Lock()

    def wait_turn(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_time)
            self.next_time = slot + self.interval
        time.sleep(max(0.0, slot - time.monotonic()))

    def throttled(self) -> None:
        with self.lock:
            self.next_time = max(self.next_time, time.monotonic() + self.pause)


# osf.io/download answered 429 after ~100 requests a minute on 2026-12-22, so stay under that
DOWNLOAD_LIMITER = _PoliteLimiter(interval=0.75, pause=90.0)


def download_file(file_id: str, tries: int = 8) -> bytes | None:
    """Download an OSF file through its public download URL, within OSF's rate limit."""
    response: requests.Response | None = None
    for _ in range(tries):
        DOWNLOAD_LIMITER.wait_turn()
        try:
            response = _session().get(
                OSF_DOWNLOAD.format(file_id=file_id), timeout=FETCH_TIMEOUT_SECONDS
            )
        except requests.RequestException:
            time.sleep(10)
            continue
        if response.status_code == 429:
            DOWNLOAD_LIMITER.throttled()
            continue
        if response.status_code in (404, 410):
            return None
        if response.status_code >= 500:
            time.sleep(10)
            continue
        response.raise_for_status()
        break
    else:
        raise RuntimeError(f"download failed after {tries} tries")
    if response is None:
        return None
    if len(response.content) > MAX_FILE_BYTES:
        raise ValueError(f"file too large: {len(response.content)} bytes")
    return response.content


Line = dict[str, Any]
Link = dict[str, Any]


def _pdf_lines_and_links(data: bytes) -> tuple[list[Line], list[Link], int]:
    # pymupdf is installed only on the remote scan machine, not in rs-graph's deps
    pymupdf = importlib.import_module("pymupdf")

    lines: list[Line] = []
    links: list[Link] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        n_pages = doc.page_count
        for page_no, page in enumerate(doc):
            page_lines: list[Line] = []
            text_dict = page.get_text("dict", sort=True)
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    row = {
                        "text": text,
                        "page": page_no,
                        "bbox": tuple(line.get("bbox", (0, 0, 0, 0))),
                        "bold": any(int(s.get("flags", 0)) & 16 for s in spans),
                        "size": max((float(s.get("size", 0)) for s in spans), default=0.0),
                        "style_heading": False,
                    }
                    page_lines.append(row)
            first_index = len(lines)
            lines.extend(page_lines)
            for link in page.get_links():
                uri = link.get("uri")
                if not uri or not URL_PATTERN.search(uri):
                    continue
                rect = link.get("from")
                line_index = _line_for_rect(page_lines, rect)
                links.append(
                    {
                        "url": uri,
                        "line_index": first_index + line_index
                        if line_index is not None
                        else None,
                        "origin": "pdf_annotation",
                    }
                )
    return lines, links, n_pages


def _line_for_rect(page_lines: list[Line], rect: Any) -> int | None:
    if rect is None or not page_lines:
        return None
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    cy = (y0 + y1) / 2
    best: tuple[float, int] | None = None
    for i, line in enumerate(page_lines):
        lx0, ly0, lx1, ly1 = line["bbox"]
        if ly0 - 2 <= cy <= ly1 + 2 and lx0 - 5 <= (x0 + x1) / 2 <= lx1 + 5:
            return i
        distance = abs((ly0 + ly1) / 2 - cy)
        if best is None or distance < best[0]:
            best = (distance, i)
    return best[1] if best else None


W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
INSTR_HYPERLINK = re.compile(r'HYPERLINK\s+"([^"]+)"')


def _docx_lines_and_links(data: bytes) -> tuple[list[Line], list[Link], int]:
    from lxml import etree

    with zipfile.ZipFile(BytesIO(data)) as z:
        rels: dict[str, str] = {}
        if "word/_rels/document.xml.rels" in z.namelist():
            rel_root = etree.fromstring(z.read("word/_rels/document.xml.rels"))
            for rel in rel_root:
                if rel.get("TargetMode") == "External" and rel.get("Id"):
                    rels[rel.get("Id", "")] = rel.get("Target", "")
        parts = [
            "word/document.xml",
            *sorted(n for n in z.namelist() if re.match(r"word/(foot|end)notes\.xml$", n)),
        ]
        lines: list[Line] = []
        links: list[Link] = []
        parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
        for part in parts:
            root = etree.fromstring(z.read(part), parser)
            if root is None:
                continue
            is_note = "notes" in part
            for para in root.iter(f"{W_NS}p"):
                text = "".join(t.text or "" for t in para.iter(f"{W_NS}t")).strip()
                style = para.find(f"{W_NS}pPr/{W_NS}pStyle")
                style_name = (style.get(f"{W_NS}val") or "") if style is not None else ""
                line_index = len(lines)
                lines.append(
                    {
                        "text": text,
                        "page": 0,
                        "bbox": (0, 0, 0, 0),
                        "bold": False,
                        "size": 0.0,
                        "style_heading": "heading" in style_name.lower()
                        or style_name.lower() == "title",
                        "forced_section": "footnote" if is_note else None,
                    }
                )
                targets = [
                    rels.get(h.get(f"{R_NS}id", ""), "") for h in para.iter(f"{W_NS}hyperlink")
                ]
                targets += [
                    m.group(1)
                    for instr in para.iter(f"{W_NS}instrText")
                    for m in INSTR_HYPERLINK.finditer(instr.text or "")
                ]
                for target in targets:
                    if target and URL_PATTERN.search(target):
                        links.append(
                            {"url": target, "line_index": line_index, "origin": "docx_link"}
                        )
    return lines, links, 0


def _heading_section(line: Line) -> str | None:
    text = line["text"].strip()
    if not text or len(text) > MAX_HEADING_CHARS:
        return None
    core = HEADING_PREFIX.sub("", text, count=1).strip()
    if not core or (core.endswith(".") and len(core.split()) > 6):
        return None
    for pattern, section in HEADING_RULES:
        if pattern.match(core):
            # Long lines need heading styling, so a sentence starting "Results" is no heading
            if len(core.split()) > 6 and not (line["bold"] or line["style_heading"]):
                return None
            if section == "availability":
                return (
                    "code_availability"
                    if CODE_WORD_PATTERN.search(core)
                    else ("data_availability")
                )
            return section
    return None


def assign_sections(lines: list[Line]) -> tuple[list[str], int]:
    """Give each line the section of the last heading above it; before any: front matter."""
    sections: list[str] = []
    current = "front_matter"
    n_headings = 0
    for line in lines:
        heading = _heading_section(line)
        if heading is not None:
            n_headings += 1
            # Once in the references only later back-matter headings move us on
            if current != "reference_list" or heading in (
                "appendix_supplement",
                "code_availability",
                "data_availability",
                "author_note_declarations",
            ):
                current = heading
        sections.append(line.get("forced_section") or current)
    return sections, n_headings


def _joined_text(lines: list[Line]) -> tuple[str, list[int]]:
    """Join lines, closing line breaks inside URLs, and return each line's start offset."""
    pieces: list[str] = []
    starts: list[int] = []
    offset = 0
    for i, line in enumerate(lines):
        if i > 0:
            prev = lines[i - 1]["text"]
            sep = "" if URL_JOIN_PATTERN.search(prev) and _tail_is_url(prev) else " "
            pieces.append(sep)
            offset += len(sep)
        starts.append(offset)
        pieces.append(line["text"])
        offset += len(line["text"])
    return "".join(pieces), starts


def _tail_is_url(text: str) -> bool:
    tail = text.rsplit(" ", 1)[-1].lower()
    return "github" in tail or "osf.io" in tail


def _host(url: str) -> str:
    return "osf" if "osf.io" in url.lower() else "github"


def _clean_url(url: str) -> str:
    return url.strip().rstrip(TRAILING_PUNCTUATION)


def extract_links(lines: list[Line], links: list[Link]) -> list[dict[str, str]]:
    """Find GitHub and OSF URLs in text and link annotations, with section and context."""
    sections, _ = assign_sections(lines)
    text, starts = _joined_text(lines)
    hits: dict[tuple[str, str], dict[str, str]] = {}

    def _add(url: str, line_index: int | None, origin: str, offset: int | None) -> None:
        url = _clean_url(url)
        if not URL_PATTERN.match(url) and not URL_PATTERN.search(url):
            return
        section = sections[line_index] if line_index is not None and sections else "unknown"
        if offset is None and line_index is not None:
            offset = starts[line_index]
        start = max(0, (offset or 0) - CONTEXT_CHARS // 2)
        context = text[start : start + CONTEXT_CHARS]
        key = (url.lower().rstrip("/"), section)
        if key not in hits:
            hits[key] = {
                "url": url,
                "host": _host(url),
                "section": section,
                "origin": origin,
                "context": context,
            }

    for match in URL_PATTERN.finditer(text):
        offset = match.start()
        line_index = max(0, _bisect_right(starts, offset) - 1)
        _add(match.group(0), line_index, "text", offset)
    for link in links:
        found = URL_PATTERN.search(link["url"])
        if found:
            _add(found.group(0), link["line_index"], link["origin"], None)
    return list(hits.values())


def _bisect_right(values: list[int], x: int) -> int:
    lo, hi = 0, len(values)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < values[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _own_osf_link(url: str, guid: str) -> bool:
    return bool(re.search(rf"osf\.io/(?:preprints/psyarxiv/)?{re.escape(guid)}\b", url, re.I))


def scan_one(
    row: dict[str, Any], cache_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Download, parse and extract links for one preprint; cache the extracted result."""
    started = time.perf_counter()
    file_id = row["primary_file_id"]
    article: dict[str, Any] = {
        "preprint_id": row["preprint_id"],
        "guid": row["guid"],
        "primary_file_id": file_id,
        "file_type": None,
        "n_pages": None,
        "n_chars": None,
        "n_headings": None,
        "fetch_ok": False,
        "error": None,
        "n_github_hits": 0,
        "n_osf_hits": 0,
        "scan_seconds": None,
    }
    path = cache_dir / "extracted" / f"{file_id}.json.gz"
    if path.exists():
        cached = json.loads(gzip.decompress(path.read_bytes()))
        return cached["article"], cached["hits"]

    hits: list[dict[str, Any]] = []
    try:
        data = download_file(file_id)
        if data is None:
            article["error"] = "not_found"
        else:
            article["fetch_ok"] = True
            kind = _file_type(data)
            article["file_type"] = kind
            if kind in ("pdf", "docx"):
                parse: Callable[[bytes], tuple[list[Line], list[Link], int]] = (
                    _pdf_lines_and_links if kind == "pdf" else _docx_lines_and_links
                )
                lines, links, n_pages = parse(data)
                _, n_headings = assign_sections(lines)
                article["n_pages"] = n_pages
                article["n_chars"] = sum(len(line["text"]) for line in lines)
                article["n_headings"] = n_headings
                hits = [
                    {"preprint_id": row["preprint_id"], **hit}
                    for hit in extract_links(lines, links)
                    if not (hit["host"] == "osf" and _own_osf_link(hit["url"], row["guid"]))
                ]
    except Exception as e:
        article["error"] = f"{type(e).__name__}: {e}"[:500]
        traceback.print_exc()

    for link in row.get("data_links") or []:
        found = URL_PATTERN.search(link)
        if found:
            hits.append(
                {
                    "preprint_id": row["preprint_id"],
                    "url": _clean_url(found.group(0)),
                    "host": _host(found.group(0)),
                    "section": "osf_data_links_field",
                    "origin": "osf_metadata",
                    "context": f"OSF submission form data link: {link}"[:CONTEXT_CHARS],
                }
            )
    article["n_github_hits"] = sum(1 for h in hits if h["host"] == "github")
    article["n_osf_hits"] = sum(1 for h in hits if h["host"] == "osf")
    article["scan_seconds"] = round(time.perf_counter() - started, 2)

    if article["fetch_ok"] or article["error"] == "not_found":
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps({"article": article, "hits": hits}).encode()))
        tmp.replace(path)
    return article, hits


def scan(
    frame: pl.DataFrame,
    cache_dir: Path,
    workers: int = 12,
    target_linking: int | None = None,
    max_scan: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scan preprints in frame order until enough have a GitHub link or max_scan is reached."""
    rows = frame.to_dicts()[: max_scan or None]
    articles: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    linking = 0
    started = time.perf_counter()

    def _chunks() -> Iterator[list[dict[str, Any]]]:
        size = workers * 20
        for i in range(0, len(rows), size):
            yield rows[i : i + size]

    for chunk in _chunks():
        # A fresh pool per chunk, so a hung download or parse is abandoned, not waited on
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = {executor.submit(scan_one, row, cache_dir): row for row in chunk}
        done, not_done = wait(futures, timeout=CHUNK_TIMEOUT_SECONDS)
        executor.shutdown(wait=False, cancel_futures=True)
        for future in done:
            article, article_hits = future.result()
            articles.append(article)
            hits.extend(article_hits)
            linking += article["n_github_hits"] > 0
        for future in not_done:
            row = futures[future]
            articles.append(
                {
                    **dict.fromkeys(ARTICLES_SCHEMA),
                    "preprint_id": row["preprint_id"],
                    "guid": row["guid"],
                    "primary_file_id": row["primary_file_id"],
                    "fetch_ok": False,
                    "error": "timeout",
                    "n_github_hits": 0,
                    "n_osf_hits": 0,
                }
            )
        elapsed = time.perf_counter() - started
        print(
            f"  scanned {len(articles)}; with GitHub link {linking}; "
            f"{len(articles) / max(elapsed, 1e-9):.2f}/s",
            flush=True,
        )
        if target_linking is not None and linking >= target_linking:
            break
    return (
        pl.DataFrame(articles, schema=ARTICLES_SCHEMA),
        pl.DataFrame(hits, schema=HITS_SCHEMA),
    )


###############################################################################
# Step 3 (local): parse repos, sample, pairs, dedup


def parse_hits(hits: pl.DataFrame) -> pl.DataFrame:
    """Parse GitHub hits to owner/repo with rs_graph's code host parser."""
    from ...utils import code_host_parsing

    rows: list[dict[str, Any]] = []
    for hit in hits.filter(pl.col("host") == "github").to_dicts():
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
        rows.append(
            {
                **hit,
                "parse_status": status,
                "repo_owner": owner if ok else None,
                "repo_name": name if ok else None,
                "repo_identifier": f"{owner}/{name}".lower() if ok else None,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def drop_existing(pairs: pl.DataFrame, rs_graph_full_dir: str) -> pl.DataFrame:
    """Drop pairs already in RS-Graph under the preprint DOI or the published DOI."""
    full = Path(rs_graph_full_dir)
    documents = pl.read_parquet(full / "document.parquet", columns=["id", "doi"])
    repositories = pl.read_parquet(full / "repository.parquet", columns=["id", "owner", "name"])
    links = pl.read_parquet(
        full / "document_repository_link.parquet", columns=["document_id", "repository_id"]
    )
    existing = (
        links.join(
            documents.select(
                pl.col("id").alias("document_id"), pl.col("doi").str.to_lowercase()
            ),
            on="document_id",
        )
        .join(
            repositories.select(
                pl.col("id").alias("repository_id"),
                (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_id"),
            ),
            on="repository_id",
        )
        .select((pl.col("doi") + " " + pl.col("repo_id")).alias("key"))["key"]
    )
    existing_set = set(existing.to_list())
    doc_dois = set(documents["doi"].str.to_lowercase().drop_nulls().to_list())
    repo_ids = set(
        repositories.select((pl.col("owner") + "/" + pl.col("name")).str.to_lowercase())
        .to_series()
        .to_list()
    )

    def _in_existing(row: dict[str, Any]) -> bool:
        return any(
            f"{doi} {row['repo_identifier']}" in existing_set
            for doi in _doi_variants(row["preprint_doi"], row["published_doi"])
        )

    flags = [_in_existing(r) for r in pairs.to_dicts()]
    kept = pairs.with_columns(pl.Series("already_in_rs_graph", flags)).filter(
        ~pl.col("already_in_rs_graph")
    )
    print(f"RS-Graph existing pairs: {len(existing_set)}; dropped {len(pairs) - len(kept)}")
    return kept.with_columns(
        pl.struct("preprint_doi", "published_doi")
        .map_elements(
            lambda s: any(
                d in doc_dois for d in _doi_variants(s["preprint_doi"], s["published_doi"])
            ),
            return_dtype=pl.Boolean,
        )
        .alias("paper_in_rs_graph"),
        pl.col("repo_identifier").is_in(list(repo_ids)).alias("repo_in_rs_graph"),
    )


def _doi_variants(preprint_doi: str | None, published_doi: str | None) -> list[str]:
    out: list[str] = []
    if preprint_doi:
        out += [preprint_doi, re.sub(r"_v\d+$", "", preprint_doi)]
    if published_doi:
        out.append(published_doi)
    return list(dict.fromkeys(out))


def build_pairs(
    metadata: pl.DataFrame,
    articles: pl.DataFrame,
    parsed: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str = DEFAULT_RS_GRAPH_FULL_DIR,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample preprints with a parsed GitHub repo and form one row per (preprint, repo)."""
    ok = parsed.filter(pl.col("parse_status") == "ok")
    eligible = articles.filter(pl.col("preprint_id").is_in(ok["preprint_id"].implode())).sort(
        "preprint_id"
    )
    sampled = eligible.sample(n=min(sample_size, len(eligible)), seed=seed, shuffle=True)
    meta = metadata.select("preprint_id", "preprint_doi", "published_doi", "title")
    pairs = (
        ok.join(sampled.select("preprint_id"), on="preprint_id")
        .join(meta, on="preprint_id")
        .group_by("preprint_id", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("preprint_doi").first(),
            pl.col("published_doi").first(),
            pl.col("title").first(),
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
        )
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
    )
    kept = drop_existing(pairs, rs_graph_full_dir)
    stats = {
        "eligible_articles": len(eligible),
        "sampled_articles": len(sampled),
        "candidate_pairs": len(pairs),
        "dropped_existing": len(pairs) - len(kept),
    }
    return kept, stats


###############################################################################
# Step 4 (local): OpenAlex and GitHub enrichment, then ARMM inputs


def enrich(
    pairs: pl.DataFrame,
    open_alex_tokens_file: str,
    github_tokens_file: str,
    cache_dir: Path,
) -> tuple[pl.DataFrame, dict[PairKey, Any]]:
    """Fetch OpenAlex (preprint DOI, then published DOI) and GitHub data; build ARMM inputs."""
    from ... import types
    from . import utils as nsu

    rows = pairs.to_dicts()
    dois = sorted(
        {d for r in rows for d in _doi_variants(r["preprint_doi"], r["published_doi"])}
    )
    articles = nsu.fetch_articles(dois, open_alex_tokens_file, cache_dir)
    repos = nsu.fetch_repos(
        sorted({(r["repo_owner"], r["repo_name"]) for r in rows}), github_tokens_file, cache_dir
    )

    armm_inputs: dict[PairKey, Any] = {}
    out: list[dict[str, Any]] = []
    for row in rows:
        key = (row["preprint_id"], row["repo_identifier"])
        record: dict[str, Any] = {**row, "openalex_doi_used": None, "error_step": None}
        article_result: Any = None
        for doi in _doi_variants(row["preprint_doi"], row["published_doi"]):
            candidate = articles.get(doi)
            if candidate is not None and not isinstance(candidate, types.ErrorResult):
                article_result, record["openalex_doi_used"] = candidate, doi
                break
        repo_result = repos[row["repo_identifier"]]
        if article_result is None:
            record["error_step"] = "open-alex-article"
        elif isinstance(repo_result, types.ErrorResult):
            record["error_step"] = repo_result.step
        else:
            # Kept local: the error is stored as a truncated message in error_step
            try:
                armm_inputs[key] = nsu.build_armm_input(article_result, repo_result)
                fields = nsu.enriched_fields({"arxiv_id": ""}, article_result, repo_result)
                fields.pop("readme_mentions_arxiv_id", None)
                record.update(fields)
            except Exception as e:
                record["error_step"] = f"build-model-inputs: {e}"[:200]
        record["enrichment_ok"] = key in armm_inputs
        out.append(record)
    enriched = pl.DataFrame(out, infer_schema_length=None)
    print(f"Enriched ok: {len(armm_inputs)} of {len(rows)}")
    return enriched, armm_inputs


###############################################################################
# Step 5: ARMM strings on the Mac, scoring on EC2 from a Hugging Face cache (offline)


ARMM_HF_MODEL = "evamxb/binary-article-repo-em-clf-optimized"


def armm_input_texts(armm_inputs: dict[PairKey, Any]) -> list[dict[str, str]]:
    """On the Mac: format each pair's ARMM input string exactly as sci_soft_models does."""
    from rs_graph.sources.armm_inferred import utils as nsu

    return [
        {"preprint_id": key[0], "repo_identifier": key[1], "text": nsu.armm_input_text(pair)}
        for key, pair in armm_inputs.items()
    ]


def score_armm_texts(texts: list[dict[str, str]]) -> list[dict[str, Any]]:
    """On EC2: run the ARMM pipeline offline over prepared strings; label and score each."""
    transformers = importlib.import_module("transformers")
    torch = importlib.import_module("torch")

    clf = transformers.pipeline(
        "text-classification",
        model=ARMM_HF_MODEL,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
    )
    out: list[dict[str, Any]] = []
    for start in range(0, len(texts), ARMM_BATCH_SIZE):
        batch = texts[start : start + ARMM_BATCH_SIZE]
        for item, result in zip(batch, clf([t["text"] for t in batch]), strict=True):
            out.append(
                {
                    "preprint_id": item["preprint_id"],
                    "repo_identifier": item["repo_identifier"],
                    "label": result["label"],
                    "score": float(result["score"]),
                }
            )
        print(f"  ARMM scored {len(out)}/{len(texts)}", flush=True)
    return out


def scores_by_key(results: list[dict[str, Any]]) -> dict[PairKey, dict[str, Any]]:
    """Turn pipeline output into the shape add_scores takes: a confidence only for matches."""
    return {
        (r["preprint_id"], r["repo_identifier"]): {
            "label": r["label"],
            "confidence": r["score"] if r["label"] == "match" else None,
            "no_match_score": r["score"] if r["label"] != "match" else None,
            "model_version": ARMM_HF_MODEL,
        }
        for r in results
    }


def add_scores(enriched: pl.DataFrame, scores: dict[PairKey, dict[str, Any]]) -> pl.DataFrame:
    """Join ARMM scores onto the enriched pairs and flag the 0.9994 filter."""
    rows = []
    for row in enriched.to_dicts():
        score = scores.get((row["preprint_id"], row["repo_identifier"]))
        confidence = score["confidence"] if score else None
        rows.append(
            {
                **row,
                "armm_label": score["label"] if score else None,
                "armm_confidence": confidence,
                "armm_model_version": score.get("model_version") if score else None,
                "pass_09994": confidence is not None and confidence >= ARMM_THRESHOLD,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def with_primary_doi(pairs: pl.DataFrame) -> pl.DataFrame:
    """Add primary_doi (published if present, else preprint) and alternate_doi (preprint)."""
    has_published = pl.col("published_doi").is_not_null() & (pl.col("published_doi") != "")
    return pairs.with_columns(
        pl.when(has_published)
        .then(pl.col("published_doi"))
        .otherwise(pl.col("preprint_doi"))
        .alias("primary_doi"),
        pl.when(has_published).then(pl.col("preprint_doi")).alias("alternate_doi"),
    )


###############################################################################
# Step 6 (local): annotation sheets for Eva

# Body sections of the PDF and DOCX heading classifier, for sheet 3
BODY_SECTIONS = ("abstract", "footnote", "introduction", "methods", "results_discussion")


def _sheet_row(row: dict[str, Any], pair_id: str) -> dict[str, Any]:
    primary = row["primary_doi"]
    published = row.get("publication_date")
    contexts = [c.replace("\n", " ") for c in (row.get("contexts") or [])]
    return {
        "pair_id": pair_id,
        "doi": primary,
        "alternate_doi": row.get("alternate_doi") or "",
        "doi_url": f"https://doi.org/{primary}" if primary else "",
        "article_url": f"https://osf.io/preprints/{PROVIDER}/{row['preprint_id']}",
        "title": row.get("title") or row.get("openalex_title") or "",
        "year": str(published)[:4] if published else "",
        "repo_url": row["repo_url"],
        "original_link_url": row["url"],
        "link_sections": "; ".join(row.get("sections") or []),
        "link_context": " | ".join(c[:300] for c in contexts[:2]),
        "label": "",
        "notes": "",
    }


def make_annotation_sheets(
    scored_pairs_path: str | Path,
    review_dir: str | Path,
    seed: int = DEFAULT_SEED,
    hits: pl.DataFrame | None = None,
) -> dict[str, dict[str, int]]:
    """Write Eva's three blind 40-row sheets (labels: own code / used or cited / unclear).

    Sheet 1: random pairs >= 0.9994, any section, github.com and github.io links.
    Sheet 2: pairs with an availability-group link (code/data availability statement or the
    OSF data-links field), 20 at 0.999-0.9994 and 20 at 0.99-0.999. A short band is taken
    whole and not filled from other bands.
    Sheet 3: the same two bands for body-section links outside availability; `hits` (the
    per-link table) supplies their URLs and contexts.
    """
    from rs_graph.sources.armm_inferred import annotation_sheet as annotation_sheets

    review_dir = Path(review_dir)
    scored = with_primary_doi(pl.read_parquet(scored_pairs_path)).filter(
        pl.col("enrichment_ok") & (pl.col("armm_label") == "match")
    )
    sort_by = ("preprint_id", "repo_identifier")
    specs = {
        "sheet1-general": annotation_sheets.SheetSpec(
            stem="sheet1-general-40",
            bands=(annotation_sheets.Band("0.9994-1.0", ARMM_THRESHOLD, 1.01, 40),),
            pool=None,
            sort_by=sort_by,
            shuffle_draw=True,
            mix=True,
        ),
        "sheet2-availability": annotation_sheets.SheetSpec(
            stem="sheet2-availability-40",
            bands=annotation_sheets.NEAR_MISS_BANDS,
            pool=annotation_sheets.AVAILABILITY_POOL,
            sort_by=sort_by,
            shuffle_draw=True,
            mix=True,
        ),
        "sheet3-body": annotation_sheets.SheetSpec(
            stem="sheet3-body-40",
            bands=annotation_sheets.NEAR_MISS_BANDS,
            pool=annotation_sheets.body_link_pool(BODY_SECTIONS),
            sort_by=sort_by,
            shuffle_draw=True,
            mix=True,
        ),
    }
    counts: dict[str, dict[str, int]] = {}
    for sheet, spec in specs.items():
        drawn, drawn_counts = annotation_sheets.draw_sheet(scored, spec, seed)
        counts[sheet] = {band.label: drawn_counts[band.label] for band in spec.bands}
        if sheet == "sheet3-body":
            counts[sheet].update(
                {f"{b.label}_pool": drawn_counts[f"{b.label}_pool"] for b in spec.bands}
            )
            drawn = annotation_sheets.attach_body_hits(
                drawn, hits, ("preprint_id",), BODY_SECTIONS
            )
        rows = drawn.to_dicts()
        prefix = {"sheet1-general": "g", "sheet2-availability": "a", "sheet3-body": "b"}[sheet]
        sheet_rows, key_rows = [], []
        for i, row in enumerate(rows, start=1):
            pair_id = f"{PROVIDER}-{prefix}{i:03d}"
            sheet_rows.append(_sheet_row(row, pair_id))
            key_rows.append(
                {
                    "pair_id": pair_id,
                    "preprint_id": row["preprint_id"],
                    "repo_identifier": row["repo_identifier"],
                    "confidence": row["armm_confidence"],
                    "band": row["band"],
                }
            )
        annotation_sheets.write_sheet(
            pl.DataFrame(sheet_rows), pl.DataFrame(key_rows), review_dir, PROVIDER, spec.stem
        )
    return counts


###############################################################################


def get_dataset(
    scored_pairs_path: str = "outputs/psyarxiv-github-pairs-scored.parquet",
    **kwargs: Any,
) -> Any:
    """Return the scored sample's pairs at ARMM confidence >= 0.9994 (sample only)."""
    from ... import types

    scored = with_primary_doi(pl.read_parquet(scored_pairs_path))
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["primary_doi"],
            paper_extra_data={
                "armm_confidence": row["armm_confidence"],
                "armm_model_version": row["armm_model_version"],
                "osf_preprint_id": row["preprint_id"],
                "primary_doi": row["primary_doi"],
                "alternate_doi": row["alternate_doi"],
            },
        )
        for row in scored.filter(pl.col("pass_09994")).to_dicts()
    ]
    return types.SuccessAndErroredResultsLists(successful_results=pairs, errored_results=[])
