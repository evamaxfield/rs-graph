#!/usr/bin/env python

"""GitHub links in SocArXiv preprint files (OSF API), prepared for ARMM scoring."""

from __future__ import annotations

import gzip
import io
import json
import multiprocessing
import random
import re
import statistics
import threading
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import backoff
import polars as pl
import requests
from tqdm import tqdm

# Scan functions use only the imports above so they run on a bare machine without the
# rs-graph package; rs-graph, sci_soft_models and new_source_utils load lazily below

###############################################################################

SOURCE_NAME = "socarxiv-github"
PROVIDER = "socarxiv"
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 20261222
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
ARMM_THRESHOLD = 0.9994
ARMM_BATCH_SIZE = 64
OSF_API = "https://api.osf.io/v2/preprints/"
OSF_DOWNLOAD = "https://osf.io/download/{file_id}/"
OSF_FILES = "https://files.osf.io/v1/resources/{preprint_id}/providers/osfstorage/{file_id}"
PAGE_SIZE = 100
MAX_WORKERS = 4
REQUESTS_PER_SECOND = 1.0
PAUSE_AFTER_429_SECONDS = 20
TIMEOUT_SECONDS = 120
MAX_FILE_BYTES = 150 * 1024 * 1024
CONTEXT_CHARS = 300
USER_AGENT = "rs-graph-research-scan (academic research; polite, <=4 concurrent)"
AVAILABILITY_SECTIONS = ("availability_statement", "submission_data_links")

PairKey = tuple[str, str]

GITHUB_URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)/[^\s<>\"'\])}]*",
    re.IGNORECASE,
)
TRAILING_PUNCTUATION = ".,;:)]}'\"\u201d\u2019>"
NUMBERING = re.compile(r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*\.?|[A-Z]\.)\s+")
REFERENCES_HEADING = re.compile(
    r"^(references?(\s+cited)?|bibliography|works\s+cited|literature(\s+cited)?"
    r"|reference\s+list|sources\s+cited|cited\s+works|notes\s+and\s+references)\s*:?$",
    re.IGNORECASE,
)
ENDNOTES_HEADING = re.compile(r"^(end\s*notes|notes)\s*:?$", re.IGNORECASE)
APPENDIX_HEADING = re.compile(
    r"^((online\s+|supporting\s+)?appendi(x|ces)\b|supporting\s+information|tables?\s*:?$"
    r"|figures?\s*:?$|tables\s+and\s+figures)",
    re.IGNORECASE,
)
ABSTRACT_HEADING = re.compile(r"^(abstract|summary)\s*:?$", re.IGNORECASE)
INTRO_HEADING = re.compile(r"^(introduction|background|overview)\b", re.IGNORECASE)
AVAILABILITY_TEXT = (
    r"((data|code|software|materials?|replication|analysis\s+scripts?)"
    r"(\s*(,|and|&)\s*(data|code|software|materials?|scripts?))*"
    r"\s+(availability|accessibility|sharing|statement)"
    r"|availability\s+of\s+(data|code|materials?)"
    r"|replication\s+(materials?|package|files|data|code|archive|repository)"
    r"|open\s+(practices|science|materials|data)(\s+statement)?"
    r"|reproducibility(\s+statement)?|supplementa(l|ry)\s+materials?"
    r"|data\s+and\s+code|transparency(\s+statement)?|data\s+statement|code\s+statement)"
)
AVAILABILITY_HEADING = re.compile(r"^" + AVAILABILITY_TEXT + r"\b", re.IGNORECASE)
AVAILABILITY_LEADIN = re.compile(
    r"^[\s*†‡§¶0-9]*" + AVAILABILITY_TEXT + "\\s*[:.\u2014\u2013-]", re.IGNORECASE
)
AVAILABILITY_LANGUAGE = re.compile(
    r"\b(code|data|replication|materials?|scripts?|software|analys[ie]s)\b[^.]{0,80}"
    r"\b(available|can\s+be\s+found|accessible|posted|deposited|hosted|archived|shared)\b"
    r"|\b(available|can\s+be\s+found|accessible|posted|deposited|hosted)\b[^.]{0,40}"
    r"\b(code|data|replication|materials?|scripts?)\b",
    re.IGNORECASE,
)
NOTE_MARKER = re.compile(r"^\d{1,3}\s+\S")
YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
FRONT_MAX_PARAGRAPHS = 40
EXTRACT_TIMEOUT_SECONDS = 300

PREPRINTS_SCHEMA: dict[str, Any] = {
    "preprint_id": pl.String,
    "preprint_guid": pl.String,
    "version": pl.Int64,
    "preprint_doi": pl.String,
    "published_doi": pl.String,
    "title": pl.String,
    "date_published": pl.String,
    "has_data_links": pl.String,
    "n_data_links": pl.Int64,
    "primary_file_id": pl.String,
    "file_name": pl.String,
    "file_type": pl.String,
    "file_bytes": pl.Int64,
    "fetch_status": pl.String,
    "extract_error": pl.String,
    "n_pages": pl.Int64,
    "n_text_chars": pl.Int64,
    "n_github_hits": pl.Int64,
    "n_github_hits_file": pl.Int64,
    "seconds": pl.Float64,
}
HITS_SCHEMA: dict[str, Any] = {
    "preprint_id": pl.String,
    "preprint_doi": pl.String,
    "published_doi": pl.String,
    "file_type": pl.String,
    "url": pl.String,
    "section": pl.String,
    "origin": pl.String,
    "page": pl.Int64,
    "availability_language": pl.Boolean,
    "context": pl.String,
}

###############################################################################
# Step 1: list preprints

# Local copy: this file loads by path, so it cannot import new_source_utils at the top
_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        _thread_local.session = session
    return _thread_local.session


class RetryableHTTPError(requests.RequestException):
    """A 429 or 5xx response worth retrying."""


class RateLimiter:
    """Space requests across all threads and pause everyone after a 429."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.n_429 = 0

    def wait(self) -> None:
        """Block until this thread's request slot."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def pause(self, seconds: float) -> None:
        """Push every thread's next slot back after a 429."""
        with self.lock:
            self.n_429 += 1
            self.next_at = max(self.next_at, time.monotonic() + seconds)


LIMITER = RateLimiter(REQUESTS_PER_SECOND)


def set_rate(per_second: float) -> None:
    """Change the shared request rate to OSF."""
    LIMITER.interval = 1.0 / per_second


def _raise_retryable(response: requests.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        retry_after = response.headers.get("Retry-After")
        wait = int(retry_after) if retry_after and retry_after.isdigit() else 0
        if response.status_code == 429:
            LIMITER.pause(min(max(wait, PAUSE_AFTER_429_SECONDS), 300))
        raise RetryableHTTPError(f"HTTP {response.status_code} for {response.url}")


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=10, max_value=120)
def _get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    LIMITER.wait()
    response = _session().get(url, params=params, timeout=TIMEOUT_SECONDS)
    _raise_retryable(response)
    response.raise_for_status()
    return response.json()


def _page_params(page: int) -> dict[str, Any]:
    return {"filter[provider]": PROVIDER, "page[size]": PAGE_SIZE, "page": page}


def _fetch_page(page: int, cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "listing" / f"page-{page:05d}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    data = _get_json(OSF_API, _page_params(page))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_bytes(gzip.compress(json.dumps(data).encode()))
    tmp_path.replace(path)
    return data


# Local copy of new_source_utils.clean_doi (also strips "doi:"), for the same reason
def _clean_doi(doi: Any) -> str | None:
    if not isinstance(doi, str):
        return None
    cleaned = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi.strip().lower())
    return cleaned or None


def _flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    attrs = record.get("attributes") or {}
    rels = record.get("relationships") or {}
    links = record.get("links") or {}
    primary = (rels.get("primary_file") or {}).get("data") or {}
    preprint_id = record["id"]
    return {
        "preprint_id": preprint_id,
        "preprint_guid": preprint_id.split("_v")[0],
        "version": attrs.get("version"),
        "is_latest_version": attrs.get("is_latest_version"),
        "date_withdrawn": attrs.get("date_withdrawn"),
        "is_published": attrs.get("is_published"),
        "reviews_state": attrs.get("reviews_state"),
        "preprint_doi": _clean_doi(links.get("preprint_doi")),
        "published_doi": _clean_doi(attrs.get("doi")),
        "title": attrs.get("title"),
        "description": attrs.get("description"),
        "date_published": attrs.get("date_published"),
        "has_data_links": attrs.get("has_data_links"),
        "data_links": [str(x) for x in attrs.get("data_links") or []],
        "primary_file_id": primary.get("id"),
    }


def list_preprints(cache_dir: Path, max_pages: int | None = None) -> list[dict[str, Any]]:
    """List every SocArXiv preprint record (all versions), cached page by page."""
    first = _fetch_page(1, cache_dir)
    total = first["links"]["meta"]["total"]
    n_pages = -(-total // PAGE_SIZE)
    if max_pages is not None:
        n_pages = min(n_pages, max_pages)
    print(f"OSF lists {total} {PROVIDER} preprint records over {n_pages} pages")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        pages = [
            first,
            *list(
                tqdm(
                    executor.map(lambda p: _fetch_page(p, cache_dir), range(2, n_pages + 1)),
                    total=n_pages - 1,
                    desc="Listing preprints",
                )
            ),
        ]
    records: dict[str, dict[str, Any]] = {}
    for page in pages:
        for record in page.get("data") or []:
            records[record["id"]] = _flatten_record(record)
    print(f"Unique preprint records listed: {len(records)}")
    return list(records.values())


def latest_preprints(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the latest, non-withdrawn version of each preprint."""
    best: dict[str, dict[str, Any]] = {}
    for record in records:
        if not record["is_latest_version"] or record["date_withdrawn"]:
            continue
        guid = record["preprint_guid"]
        if guid not in best or (record["version"] or 0) > (best[guid]["version"] or 0):
            best[guid] = record
    print(f"Latest, non-withdrawn preprints: {len(best)}")
    return sorted(best.values(), key=lambda r: r["preprint_id"])


###############################################################################
# Step 2: download the primary file


def _filename(response: requests.Response) -> str | None:
    disposition = response.headers.get("Content-Disposition") or ""
    match = re.search(r"filename\*=UTF-8''([^;]+)", disposition, re.IGNORECASE)
    if match:
        return unquote(match.group(1))
    match = re.search(r'filename="?([^";]+)"?', disposition, re.IGNORECASE)
    return match.group(1) if match else None


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=10, max_value=120)
def download_primary_file(
    file_id: str, preprint_id: str | None = None
) -> tuple[bytes | None, str | None, str]:
    """Download a preprint's primary file; return bytes, file name and a status."""
    # links.download (osf.io/download/<id>/) redirects to this file-server URL; going
    # straight there halves the requests to osf.io, which throttles with 429s
    url = (
        OSF_FILES.format(preprint_id=preprint_id, file_id=file_id)
        if preprint_id
        else OSF_DOWNLOAD.format(file_id=file_id)
    )
    LIMITER.wait()
    with _session().get(url, timeout=TIMEOUT_SECONDS, stream=True) as response:
        if response.status_code in (401, 403, 404, 410):
            return None, None, f"http_{response.status_code}"
        _raise_retryable(response)
        response.raise_for_status()
        name = _filename(response)
        buffer = io.BytesIO()
        for chunk in response.iter_content(chunk_size=1 << 20):
            buffer.write(chunk)
            if buffer.tell() > MAX_FILE_BYTES:
                return None, name, "too_large"
    return buffer.getvalue(), name, "ok"


def file_type_of(data: bytes, name: str | None) -> str:
    """Classify a file by its magic bytes, then by its name."""
    if data[:1024].lstrip().startswith(b"%PDF") or b"%PDF-" in data[:1024]:
        return "pdf"
    if data[:2] == b"PK":
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except zipfile.BadZipFile:
            return "zip_bad"
        if "word/document.xml" in names:
            return "docx"
        if "content.xml" in names:
            return "odt"
        return "zip_other"
    suffix = (name or "").rpartition(".")[2].lower() if name and "." in name else ""
    return suffix or "unknown"


###############################################################################
# Step 3: text units and sections


@dataclass
class Unit:
    """A paragraph-like piece of a document with what is needed to place it."""

    text: str
    page: int | None
    index: int
    heading_like: bool = False
    larger: bool = False
    footnote_like: bool = False
    fixed_section: str | None = None
    links: list[str] = field(default_factory=list)
    section: str = "body"


def _heading_text(text: str) -> str:
    return NUMBERING.sub("", text.strip()).strip().rstrip(".:").strip()


def _heading_label(text: str) -> str:
    core = _heading_text(text)
    if REFERENCES_HEADING.match(core):
        return "references"
    if ENDNOTES_HEADING.match(core):
        return "endnotes"
    if AVAILABILITY_HEADING.match(core):
        return "availability_statement"
    if APPENDIX_HEADING.match(core):
        return "appendix"
    if ABSTRACT_HEADING.match(core):
        return "abstract"
    if INTRO_HEADING.match(core):
        return "intro"
    return "other"


def _next_state(state: str, unit: Unit) -> str:
    label = _heading_label(unit.text)
    if label == "intro":
        return "body"
    if label == "other":
        keep = state in ("references", "endnotes") and not unit.larger
        return state if keep else "body"
    return label


def _body_section(state: str, unit: Unit) -> str:
    section = state
    if unit.footnote_like and state not in ("references", "endnotes"):
        section = "footnote"
    elif state == "references" and NOTE_MARKER.match(unit.text):
        # Footnotes printed after the reference list: a note number and no year
        if unit.footnote_like or not YEAR_PATTERN.search(unit.text):
            section = "footnote"
    if section != "references" and AVAILABILITY_LEADIN.match(unit.text):
        section = "availability_statement"
    return section


def assign_sections(units: list[Unit]) -> None:
    """Walk units in reading order and set each one's section from the headings seen."""
    state = "abstract"
    in_front = True
    for unit in units:
        if unit.fixed_section:
            unit.section = unit.fixed_section
            continue
        past_front = (unit.page is not None and unit.page > 0) or (
            unit.page is None and unit.index >= FRONT_MAX_PARAGRAPHS
        )
        if in_front and past_front:
            in_front = False
            state = "body" if state == "abstract" else state
        if unit.heading_like:
            state = _next_state(state, unit)
            in_front = in_front and state == "abstract"
            unit.section = state
        else:
            unit.section = _body_section(state, unit)


def _looks_like_heading(text: str) -> bool:
    words = text.split()
    return 0 < len(words) <= 14 and len(text) <= 120


###############################################################################
# Step 3a: PDF


def _join_lines(lines: list[str]) -> str:
    """Join a block's lines, closing line breaks that split a GitHub URL."""
    out = ""
    for line in (raw.rstrip() for raw in lines):
        if not out:
            out = line
            continue
        tail = out.rsplit(None, 1)[-1] if out.strip() else ""
        nxt = line.lstrip()
        url_tail = "github" in tail.lower() and not out.endswith(" ")
        joins = nxt and (
            (url_tail and tail[-1] in "/-_~=")
            or (url_tail and tail[-1] == "." and nxt[0].isalnum() and nxt[0].islower())
            or re.search(r"https?://(www\.)?$", tail, re.IGNORECASE)
        )
        out = out + nxt if joins else f"{out} {nxt}"
    return out


def _block_entry(
    block: dict[str, Any], page_no: int, height: float, char_sizes: dict[float, int]
) -> dict[str, Any] | None:
    lines: list[str] = []
    sizes: list[tuple[float, int]] = []
    bold = True
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        lines.append("".join(s.get("text", "") for s in spans))
        for s in spans:
            n = len(s.get("text", "").strip())
            if n:
                size = round(float(s.get("size", 0)) * 2) / 2
                sizes.append((size, n))
                char_sizes[size] = char_sizes.get(size, 0) + n
                bold = bold and bool(s.get("flags", 0) & 16)
    text = _join_lines(lines).strip()
    if not text:
        return None
    weighted = [size for size, n in sizes for _ in range(min(n, 50))]
    return {
        "page": page_no,
        "bbox": tuple(block["bbox"]),
        "text": text,
        "size": statistics.median(weighted) if weighted else 0.0,
        "bold": bold and bool(sizes),
        "top": block["bbox"][1] / height,
        "links": [],
    }


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float]:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area = width * height if width > 0 and height > 0 else 0.0
    return area, -abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)


def _attach_links(page: Any, page_no: int, height: float, blocks: list[dict[str, Any]]) -> None:
    """Attach each GitHub link annotation to the text block it overlaps most."""
    for link in page.get_links():
        uri = link.get("uri")
        if not uri or "github" not in uri.lower():
            continue
        rect = link["from"]
        bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
        target = max(blocks, key=lambda blk, r=bbox: _overlap(blk["bbox"], r), default=None)
        if target is not None:
            target["links"].append(uri)
            continue
        blocks.append(
            {
                "page": page_no,
                "bbox": bbox,
                "text": page.get_textbox(rect).strip(),
                "size": 0.0,
                "bold": False,
                "top": rect.y0 / height,
                "links": [uri],
            }
        )


def _pdf_unit(index: int, b: dict[str, Any], body_size: float) -> Unit:
    larger = b["size"] >= body_size + 0.75
    short_label = _heading_label(b["text"]) not in ("other", "intro") and len(b["text"]) <= 40
    heading_like = _looks_like_heading(b["text"]) and (
        larger
        or b["bold"]
        or bool(NUMBERING.match(b["text"]))
        or b["text"].isupper()
        or short_label
    )
    footnote_like = (
        0 < b["size"] <= body_size - 1.0 and b["top"] >= 0.55 and len(b["text"]) >= 15
    )
    return Unit(
        text=b["text"],
        page=b["page"],
        index=index,
        heading_like=heading_like,
        larger=larger,
        footnote_like=footnote_like,
        links=b["links"],
    )


def _pdf_units(data: bytes) -> tuple[list[Unit], int, str]:
    import fitz  # pymupdf; only needed where the scan runs

    raw: list[dict[str, Any]] = []
    char_sizes: dict[float, int] = {}
    with fitz.open(stream=data, filetype="pdf") as doc:
        n_pages = doc.page_count
        for page_no, page in enumerate(doc):
            height = page.rect.height or 1.0
            blocks = [
                entry
                for block in page.get_text("dict").get("blocks", [])
                if block.get("type") == 0
                and (entry := _block_entry(block, page_no, height, char_sizes))
            ]
            _attach_links(page, page_no, height, blocks)
            raw.extend(blocks)

    body_size = max(char_sizes, key=lambda s: char_sizes[s]) if char_sizes else 0.0
    units = [_pdf_unit(index, b, body_size) for index, b in enumerate(raw)]
    return units, n_pages, "\n".join(b["text"] for b in raw)


###############################################################################
# Step 3b: Word (.docx)

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _docx_rels(z: zipfile.ZipFile, part: str) -> dict[str, str]:
    rels_path = f"word/_rels/{part}.rels"
    if rels_path not in z.namelist():
        return {}
    root = ET.fromstring(z.read(rels_path))
    return {
        rel.get("Id", ""): rel.get("Target", "")
        for rel in root
        if rel.get("TargetMode") == "External"
    }


def _docx_paragraphs(z: zipfile.ZipFile, part: str) -> list[tuple[str, bool, list[str]]]:
    path = f"word/{part}"
    if path not in z.namelist():
        return []
    rels = _docx_rels(z, part)
    root = ET.fromstring(z.read(path))
    out: list[tuple[str, bool, list[str]]] = []
    for p in root.iter(f"{W_NS}p"):
        text = "".join(t.text or "" for t in p.iter(f"{W_NS}t")).strip()
        style_el = p.find(f"{W_NS}pPr/{W_NS}pStyle")
        style = (style_el.get(f"{W_NS}val") or "") if style_el is not None else ""
        runs = [
            r for r in p.iter(f"{W_NS}r") if "".join(t.text or "" for t in r.iter(f"{W_NS}t"))
        ]
        all_bold = bool(runs) and all(r.find(f"{W_NS}rPr/{W_NS}b") is not None for r in runs)
        is_heading = style.lower().startswith(("heading", "title")) or (
            all_bold and _looks_like_heading(text)
        )
        links = [
            rels[h.get(f"{R_NS}id", "")]
            for h in p.iter(f"{W_NS}hyperlink")
            if h.get(f"{R_NS}id", "") in rels
        ]
        for instr in p.iter(f"{W_NS}instrText"):
            match = re.search(r'HYPERLINK\s+"([^"]+)"', instr.text or "")
            if match:
                links.append(match.group(1))
        links = [link for link in links if "github" in link.lower()]
        if text or links:
            out.append((text, is_heading, links))
    return out


def _docx_units(data: bytes) -> tuple[list[Unit], int, str]:
    z = zipfile.ZipFile(io.BytesIO(data))
    units: list[Unit] = []
    for text, is_heading, links in _docx_paragraphs(z, "document.xml"):
        units.append(
            Unit(text=text, page=None, index=len(units), heading_like=is_heading, links=links)
        )
    for part, section in (("footnotes.xml", "footnote"), ("endnotes.xml", "endnotes")):
        for text, _, links in _docx_paragraphs(z, part):
            units.append(
                Unit(text=text, page=None, index=len(units), fixed_section=section, links=links)
            )
    return units, 0, "\n".join(u.text for u in units)


###############################################################################
# Step 4: GitHub links in units


def _urls_in(text: str | None) -> list[str]:
    if not text or "github" not in text.lower():
        return []
    urls = (m.group(0).rstrip(TRAILING_PUNCTUATION) for m in GITHUB_URL_PATTERN.finditer(text))
    return [url for url in urls if "/" in url.split("github", 1)[1]]


def _norm_url(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower()).rstrip("/")


def _context(text: str, url: str) -> str:
    text = " ".join(text.split())
    core = _norm_url(url)[:40]
    index = text.lower().find(core)
    start = max(0, index - CONTEXT_CHARS // 2) if index >= 0 else 0
    return text[start : start + CONTEXT_CHARS]


def links_from_units(units: list[Unit]) -> list[dict[str, Any]]:
    """Find GitHub URLs in unit text and link annotations, one hit per (URL, section)."""
    hits: dict[tuple[str, str], dict[str, Any]] = {}
    for unit in units:
        found = [(url, "text") for url in _urls_in(unit.text)]
        annotated = [url for url in unit.links if _urls_in(url)]
        # Drop text URLs cut short by a line break when an annotation has the full URL
        found = [
            (url, origin)
            for url, origin in found
            if not any(
                _norm_url(a).startswith(_norm_url(url)) and _norm_url(a) != _norm_url(url)
                for a in annotated
            )
        ]
        found += [(url, "annotation") for url in annotated]
        for url, origin in found:
            key = (_norm_url(url), unit.section)
            if key in hits:
                if origin not in hits[key]["origin"].split("+"):
                    hits[key]["origin"] += f"+{origin}"
                if origin == "annotation":
                    hits[key]["url"] = url
                continue
            context = _context(unit.text, url)
            hits[key] = {
                "url": url,
                "section": unit.section,
                "origin": origin,
                "page": unit.page,
                "availability_language": bool(AVAILABILITY_LANGUAGE.search(context)),
                "context": context,
            }
    return list(hits.values())


def extract_github_links(data: bytes, file_type: str) -> tuple[list[dict[str, Any]], int, str]:
    """Return GitHub hits with sections, the page count and the extracted text."""
    if file_type == "pdf":
        units, n_pages, text = _pdf_units(data)
    elif file_type == "docx":
        units, n_pages, text = _docx_units(data)
    else:
        raise ValueError(f"unsupported file type {file_type}")
    assign_sections(units)
    return links_from_units(units), n_pages, text


def metadata_hits(record: dict[str, Any]) -> list[dict[str, Any]]:
    """GitHub URLs in the submission form's data links."""
    hits: dict[str, dict[str, Any]] = {}
    for value in record.get("data_links") or []:
        for url in _urls_in(value) or ([value] if "github" in value.lower() else []):
            hits.setdefault(
                _norm_url(url),
                {
                    "url": url,
                    "section": "submission_data_links",
                    "origin": "metadata",
                    "page": None,
                    "availability_language": True,
                    "context": value[:CONTEXT_CHARS],
                },
            )
    return list(hits.values())


###############################################################################
# Step 5: scan


def _scan_one(
    record: dict[str, Any], cache_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    start = time.perf_counter()
    preprint_id = record["preprint_id"]
    result_path = cache_dir / "extracted" / f"{preprint_id}.json.gz"
    if result_path.exists():
        cached = json.loads(gzip.decompress(result_path.read_bytes()))
        return cached["preprint"], cached["hits"]

    row: dict[str, Any] = {key: record.get(key) for key in PREPRINTS_SCHEMA if key in record}
    row.update(
        n_data_links=len(record.get("data_links") or []),
        file_name=None,
        file_type=None,
        file_bytes=None,
        fetch_status="no_primary_file",
        extract_error=None,
        n_pages=None,
        n_text_chars=None,
    )
    file_hits: list[dict[str, Any]] = []
    if record.get("primary_file_id"):
        try:
            data, name, status = download_primary_file(record["primary_file_id"], preprint_id)
            if status.startswith("http_4"):
                data, name, status = download_primary_file(record["primary_file_id"])
        except requests.RequestException as e:
            data, name, status = None, None, f"error: {type(e).__name__}"
        row.update(file_name=name, fetch_status=status)
        if data is not None:
            file_type = file_type_of(data, name)
            row.update(file_type=file_type, file_bytes=len(data))
            if file_type in ("pdf", "docx"):
                try:
                    file_hits, n_pages, text = _extract(data, file_type)
                    row.update(n_pages=n_pages, n_text_chars=len(text))
                    text_path = cache_dir / "text" / f"{preprint_id}.txt.gz"
                    text_path.parent.mkdir(parents=True, exist_ok=True)
                    text_path.write_bytes(gzip.compress(text.encode("utf-8", "replace")))
                except Exception as e:
                    row["extract_error"] = f"{type(e).__name__}: {e}"[:500]
            else:
                row["extract_error"] = "skipped_file_type"

    hits = [
        {
            "preprint_id": preprint_id,
            "preprint_doi": record.get("preprint_doi"),
            "published_doi": record.get("published_doi"),
            "file_type": row["file_type"] if hit["origin"] != "metadata" else "metadata",
            **hit,
        }
        for hit in file_hits + metadata_hits(record)
    ]
    row["n_github_hits_file"] = len(file_hits)
    row["n_github_hits"] = len(hits)
    row["seconds"] = round(time.perf_counter() - start, 3)

    if row["fetch_status"].startswith("error"):
        return row, hits  # not cached, so a rerun retries it
    result_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = result_path.with_suffix(".tmp")
    tmp_path.write_bytes(gzip.compress(json.dumps({"preprint": row, "hits": hits}).encode()))
    tmp_path.replace(result_path)
    return row, hits


_EXTRACT_POOL: ProcessPoolExecutor | None = None


def _extract(data: bytes, file_type: str) -> tuple[list[dict[str, Any]], int, str]:
    if _EXTRACT_POOL is None:
        return extract_github_links(data, file_type)
    future = _EXTRACT_POOL.submit(extract_github_links, data, file_type)
    return future.result(timeout=EXTRACT_TIMEOUT_SECONDS)


def scan(
    records: list[dict[str, Any]],
    cache_dir: Path,
    workers: int = MAX_WORKERS,
    extract_processes: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Download and search every given preprint; return a preprint table and a hit table.

    With extract_processes > 0, PDF parsing runs in a process pool (fork start method)
    while at most `workers` downloads run at once.
    """
    global _EXTRACT_POOL
    if extract_processes > 0:
        _EXTRACT_POOL = ProcessPoolExecutor(
            max_workers=extract_processes, mp_context=multiprocessing.get_context("fork")
        )

    def _safe(record: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            return _scan_one(record, cache_dir)
        except Exception as e:
            row = {k: record.get(k) for k in PREPRINTS_SCHEMA if k in record}
            row.update(
                fetch_status="scan_error", extract_error=f"{type(e).__name__}: {e}"[:500]
            )
            print(traceback.format_exc())
            return row, []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            tqdm(executor.map(_safe, records), total=len(records), desc="Scanning preprints")
        )
    if _EXTRACT_POOL is not None:
        _EXTRACT_POOL.shutdown(cancel_futures=True)
        _EXTRACT_POOL = None
    preprints_df = pl.DataFrame([r for r, _ in results], schema=PREPRINTS_SCHEMA)
    hits_df = pl.DataFrame([h for _, hits in results for h in hits], schema=HITS_SCHEMA)
    print(f"Preprints scanned: {len(preprints_df)}; hits: {len(hits_df)}")
    print(preprints_df.group_by("fetch_status", "file_type").len().sort("len", descending=True))
    return preprints_df, hits_df


def load_scan_cache(cache_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rebuild the preprint and hit tables from per-preprint results (e.g. a partial scan)."""
    rows: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for path in sorted((Path(cache_dir) / "extracted").glob("*.json.gz")):
        cached = json.loads(gzip.decompress(path.read_bytes()))
        rows.append(cached["preprint"])
        hits.extend(cached["hits"])
    preprints_df = pl.DataFrame(rows, schema=PREPRINTS_SCHEMA)
    hits_df = pl.DataFrame(hits, schema=HITS_SCHEMA)
    print(f"Preprints in scan cache: {len(preprints_df)}; hits: {len(hits_df)}")
    return preprints_df, hits_df


###############################################################################
# Step 6: parse links (needs the rs-graph package)


def parse_links(hits_df: pl.DataFrame) -> pl.DataFrame:
    """Run each URL through the code host parser and record how it went."""
    from ..utils import code_host_parsing

    rows: list[dict[str, Any]] = []
    for hit in hits_df.to_dicts():
        url = re.split(r"[?#]", hit["url"])[0]
        if not re.match(r"^https?://", url, re.IGNORECASE):
            url = f"https://{url}"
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
    schema = {
        **HITS_SCHEMA,
        "parse_status": pl.String,
        "repo_owner": pl.String,
        "repo_name": pl.String,
        "repo_identifier": pl.String,
    }
    return pl.DataFrame(rows, schema=schema)


###############################################################################
# Step 7: sample and build pairs


def _unversioned(doi: str | None) -> str | None:
    return re.sub(r"_v\d+$", "", doi) if doi else None


def build_pairs(
    preprints_df: pl.DataFrame,
    parsed_hits_df: pl.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    rs_graph_full_dir: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Form (preprint DOI, repo) pairs, flag pairs already in RS-Graph, sample preprints."""
    from . import new_source_utils as nsu

    ok_hits = parsed_hits_df.filter(
        (pl.col("parse_status") == "ok") & pl.col("preprint_doi").is_not_null()
    )
    pairs = (
        ok_hits.group_by("preprint_doi", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("preprint_id").first(),
            pl.col("published_doi").first(),
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("url").first(),
            pl.col("file_type").unique().sort().alias("file_types"),
            pl.col("section").unique().sort().alias("sections"),
            pl.col("origin").unique().sort().alias("origins"),
            pl.len().alias("n_mentions"),
            pl.col("context").alias("contexts"),
            pl.col("section")
            .is_in(list(AVAILABILITY_SECTIONS))
            .any()
            .alias("in_availability_statement"),
            pl.col("availability_language").any().alias("any_availability_language"),
        )
        .with_columns(
            pl.col("preprint_doi").alias("doi"),
            ("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"),
        )
    )
    print(f"Candidate (preprint DOI, repo) pairs, whole source: {len(pairs)}")

    # Check the versioned preprint DOI, the unversioned one and the published DOI
    variants = pl.concat(
        [
            pairs.select(
                pl.col("doi").alias("pair_doi"),
                pl.col("repo_identifier"),
                expr.alias("doi"),
            ).filter(pl.col("doi").is_not_null())
            for expr in (
                pl.col("doi"),
                pl.col("doi").map_elements(_unversioned, return_dtype=pl.String),
                pl.col("published_doi"),
            )
        ]
    ).unique()
    kept_variants = nsu.drop_existing_rs_graph_pairs(
        variants, rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR
    )
    dropped = (
        variants.join(
            kept_variants.select("doi", "pair_doi", "repo_identifier"),
            on=["doi", "pair_doi", "repo_identifier"],
            how="anti",
        )
        .select("pair_doi", "repo_identifier")
        .unique()
    )
    paper_flags = (
        kept_variants.group_by("pair_doi", "repo_identifier")
        .agg(
            pl.col("paper_in_rs_graph").any(),
            pl.col("repo_in_rs_graph").any(),
        )
        .rename({"pair_doi": "doi"})
    )
    existing = pairs.join(
        dropped.rename({"pair_doi": "doi"}), on=["doi", "repo_identifier"], how="semi"
    )
    new_pairs = pairs.join(
        dropped.rename({"pair_doi": "doi"}), on=["doi", "repo_identifier"], how="anti"
    ).join(paper_flags, on=["doi", "repo_identifier"], how="left")
    print(f"Already in RS-Graph (any DOI form): {len(existing)}; new pairs: {len(new_pairs)}")

    linking = sorted(set(new_pairs["preprint_id"].to_list()))
    sampled_ids = sorted(random.Random(seed).sample(linking, min(sample_size, len(linking))))
    sampled = new_pairs.filter(pl.col("preprint_id").is_in(sampled_ids))
    stats = {
        "preprints_with_parsed_repo": ok_hits["preprint_id"].n_unique(),
        "candidate_pairs": len(pairs),
        "dropped_existing": len(existing),
        "new_pairs": len(new_pairs),
        "linking_preprints_new_pairs": len(linking),
        "sampled_preprints": len(sampled_ids),
        "sampled_pairs": len(sampled),
    }
    print(stats)
    return new_pairs, sampled, stats


###############################################################################
# Step 8: OpenAlex and GitHub enrichment (needs rs-graph and its tokens)


def enrich(
    pairs: pl.DataFrame,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    cache_dir: str | Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, list[Any]]:
    """Fetch OpenAlex and GitHub data; return enriched pairs, the ARMM input table, errors."""
    from .. import types
    from . import new_source_utils as nsu

    cache_path = Path(cache_dir) if cache_dir else Path("cache")
    pair_rows = pairs.to_dicts()

    # Try the versioned preprint DOI, then the unversioned one, then the published DOI
    candidates = {
        row["doi"]: [
            d
            for d in dict.fromkeys(
                [row["doi"], _unversioned(row["doi"]), row.get("published_doi")]
            )
            if d
        ]
        for row in pair_rows
    }
    articles: dict[str, Any] = {}
    remaining = dict(candidates)
    for attempt in range(3):
        todo = {
            doi: options[attempt]
            for doi, options in remaining.items()
            if len(options) > attempt
        }
        if not todo:
            break
        fetched = nsu.fetch_articles(
            sorted(set(todo.values())), open_alex_tokens_file, cache_path
        )
        for doi, lookup in todo.items():
            result = fetched[lookup]
            if not isinstance(result, types.ErrorResult) or doi not in articles:
                articles[doi] = (lookup, result)
        remaining = {
            doi: options
            for doi, options in remaining.items()
            if isinstance(articles[doi][1], types.ErrorResult)
        }

    repos = nsu.fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in pair_rows}),
        github_tokens_file,
        cache_path,
    )

    errors: dict[PairKey, Any] = {}
    out_rows: list[dict[str, Any]] = []
    armm_rows: list[dict[str, Any]] = []
    for row in pair_rows:
        key = (row["doi"], row["repo_identifier"])
        lookup_doi, article_result = articles[row["doi"]]
        repo_result = repos[row["repo_identifier"]]
        out: dict[str, Any] = {**row, "openalex_lookup_doi": lookup_doi}
        if isinstance(article_result, types.ErrorResult):
            errors[key] = article_result
        elif isinstance(repo_result, types.ErrorResult):
            errors[key] = repo_result
        else:
            # Kept local: _armm_row runs inside the same try as the model inputs
            try:
                armm = nsu.build_armm_input(article_result, repo_result)
                fields = nsu.enriched_fields({"arxiv_id": "\x00"}, article_result, repo_result)
                fields.pop("readme_mentions_arxiv_id", None)
                out.update(fields)
                armm_rows.append(_armm_row(key, armm))
            except Exception as e:
                errors[key] = types.ErrorResult(
                    source=SOURCE_NAME,
                    step="build-model-inputs",
                    identifier=f"{key[0]} {key[1]}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
        error = errors.get(key)
        out["enrichment_ok"] = error is None
        out["error_step"] = error.step if error else None
        out["error_message"] = error.error[:300] if error else None
        out_rows.append(out)
    print(f"Enriched ok: {len(armm_rows)}; enrichment errors: {len(errors)}")
    enriched = pl.DataFrame(out_rows, infer_schema_length=None)
    armm_table = pl.DataFrame(armm_rows, infer_schema_length=None)
    return enriched, armm_table, list(errors.values())


def _armm_row(key: PairKey, armm: Any) -> dict[str, Any]:
    article = armm.article_details
    repo = armm.repository_details
    return {
        "doi": key[0],
        "repo_identifier": key[1],
        "article_title": article.title,
        "article_doi": article.doi,
        "article_publication_date": str(article.publication_date)
        if article.publication_date
        else None,
        "article_abstract_content": article.abstract_content,
        **{
            f"repo_{name}": (
                str(value)
                if name in ("creation_datetime", "last_pushed_datetime") and value is not None
                else value
            )
            for name, value in vars(repo).items()
        },
    }


###############################################################################
# Step 9: ARMM scoring (needs sci_soft_models and the model weights)


def _armm_pairs(rows: list[dict[str, Any]]) -> list[Any]:
    from sci_soft_models import binary_article_repo_em as armm_mod

    return [
        armm_mod.InferenceReadyArticleRepositoryPair(
            article_details=armm_mod.ArticleDetails(
                title=r["article_title"],
                doi=r["article_doi"],
                publication_date=r["article_publication_date"],
                abstract_content=r["article_abstract_content"],
            ),
            repository_details=armm_mod.RepositoryDetails(
                **{
                    k.removeprefix("repo_"): v
                    for k, v in r.items()
                    if k.startswith("repo_") and k != "repo_identifier"
                }
            ),
        )
        for r in rows
    ]


def armm_input_strings(armm_table: pl.DataFrame) -> pl.DataFrame:
    """Render each pair as the exact ARMM input string (model_choice="optimized")."""
    from sci_soft_models.binary_article_repo_em import main as armm_main

    rows = armm_table.to_dicts()
    texts = [
        armm_main._prepare_input(p.article_details, p.repository_details, "optimized")
        for p in _armm_pairs(rows)
    ]
    return armm_table.select("doi", "repo_identifier").with_columns(pl.Series("text", texts))


def apply_armm_scores(raw_scores: pl.DataFrame) -> pl.DataFrame:
    """Turn raw pipeline labels and scores into the same columns score_armm_table returns."""
    from sci_soft_models import binary_article_repo_em as armm_mod

    details = armm_mod.get_model_details("optimized")
    is_match = pl.col("raw_label") == "match"
    return raw_scores.select(
        "doi",
        "repo_identifier",
        pl.when(is_match)
        .then(pl.lit("match"))
        .otherwise(pl.lit("no-match"))
        .alias("armm_label"),
        pl.when(is_match).then(pl.col("raw_score")).alias("armm_confidence"),
        pl.lit(details.name).alias("armm_model_name"),
        pl.lit(details.version).alias("armm_model_version"),
        (is_match & (pl.col("raw_score") >= ARMM_THRESHOLD)).alias("pass_09994"),
        "raw_label",
        "raw_score",
    )


def score_armm_table(armm_table: pl.DataFrame) -> pl.DataFrame:
    """Score an ARMM input table; return doi, repo_identifier, label, confidence, model."""
    from sci_soft_models import binary_article_repo_em as armm_mod

    from ..enrichment import entity_matching

    model = entity_matching._get_article_repo_model()
    rows = armm_table.to_dicts()
    inputs = _armm_pairs(rows)
    matched: dict[int, Any] = {}
    for start in tqdm(range(0, len(inputs), ARMM_BATCH_SIZE), desc="ARMM batches"):
        batch = inputs[start : start + ARMM_BATCH_SIZE]
        id_to_index = {id(p.article_details): start + i for i, p in enumerate(batch)}
        for result in armm_mod.match_articles_and_repositories(
            inference_ready_article_repository_pairs=batch,
            model_choice="optimized",
            loaded_binary_article_repo_em_model=model,
            skip_pairs_with_missing_or_short_readme=False,
        ):
            matched[id_to_index[id(result.article_details)]] = result

    details = armm_mod.get_model_details("optimized")
    out = []
    for i, r in enumerate(rows):
        result = matched.get(i)
        confidence = result.confidence if result else None
        out.append(
            {
                "doi": r["doi"],
                "repo_identifier": r["repo_identifier"],
                "armm_label": "match" if result else "no-match",
                "armm_confidence": confidence,
                "armm_model_name": details.name,
                "armm_model_version": details.version,
                "pass_09994": confidence is not None and confidence >= ARMM_THRESHOLD,
            }
        )
    return pl.DataFrame(out)


###############################################################################


def get_dataset(
    scanned_preprints_file: str = "outputs/socarxiv-scanned-preprints.parquet",
    hits_file: str = "outputs/socarxiv-github-hits.parquet",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    rs_graph_full_dir: str | None = None,
    cache_dir: str | None = None,
    **kwargs: Any,
) -> Any:
    """Return every sampled pair the ARMM matches at confidence >= 0.9994."""
    from .. import types

    preprints = pl.read_parquet(scanned_preprints_file)
    parsed = parse_links(pl.read_parquet(hits_file))
    _, sampled, _ = build_pairs(preprints, parsed, sample_size, seed, rs_graph_full_dir)
    enriched, armm_table, errors = enrich(
        sampled, github_tokens_file, open_alex_tokens_file, cache_dir
    )
    scored = enriched.join(score_armm_table(armm_table), on=["doi", "repo_identifier"])
    pairs = [
        types.BasicRepositoryDocumentPair(
            source=SOURCE_NAME,
            repo_url=row["repo_url"],
            paper_doi=row["doi"],
            paper_extra_data={
                "armm_confidence": row["armm_confidence"],
                "armm_model_name": row["armm_model_name"],
                "armm_model_version": row["armm_model_version"],
                "preprint_id": row["preprint_id"],
                "published_doi": row["published_doi"],
            },
        )
        for row in scored.filter(pl.col("pass_09994")).to_dicts()
    ]
    print(f"Total matched at >= {ARMM_THRESHOLD}: {len(pairs)}")
    print(f"Total errored: {len(errors)}")
    return types.SuccessAndErroredResultsLists(
        successful_results=pairs,
        errored_results=errors,
    )
