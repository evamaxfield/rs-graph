"""Read a paper's text and hyperlinks from JATS XML, LaTeX, PDF or DOCX, and fetch helpers.

Every reader returns a `Paper`: the plain text, the GitHub hyperlink targets with the text
around
each, and the DOI the paper gives for itself. The helpers here cover HTTP with retries, a rate
limiter, atomic writes, and `Reader`, which gives ranged and whole-object access to S3 either
through boto3 or through presigned URLs.
"""

from __future__ import annotations

import gzip
import importlib
import io
import json
import re
import tarfile
import threading
import time
import unicodedata
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import backoff
import requests
from lxml import etree

from . import links

###############################################################################

USER_AGENT = "rs-graph-research-client (https://github.com/evamaxfield/rs-graph)"
HTTP_TIMEOUT_SECONDS = 60
S3_POOL_CONNECTIONS = 10
DOI_PREFIX_PATTERN = r"^(https?://(dx\.)?doi\.org/|doi:\s*)"
# A line that ends a link with one of these continues the link on the next line
LINK_CUT_ENDINGS = ("/", "_", "-", "~", "=")
LINE_NUMBER_PATTERN = re.compile(r"^\s*\d{1,4}\s*$")
MAX_MEMBER_BYTES = 200_000_000
TEXT_SUFFIXES = (".tex", ".ltx", ".latex", ".bbl")

Element = etree._Element
Hyperlink = tuple[str, str]
_THREAD_LOCAL = threading.local()

###############################################################################
# The result of reading one paper


@dataclass
class Paper:
    """A paper read to text: `hrefs` and `platform_links` are (url, context) pairs."""

    text: str
    hrefs: list[Hyperlink] = field(default_factory=list)
    doi: str | None = None
    platform_links: list[Hyperlink] = field(default_factory=list)


###############################################################################
# Small helpers


def clean_doi(value: Any) -> str | None:
    """Lowercase a DOI and strip any doi.org URL or "doi:" prefix; None when nothing is left."""
    if not isinstance(value, str):
        return None
    cleaned = re.sub(DOI_PREFIX_PATTERN, "", value.strip().lower())
    return cleaned or None


def safe_name(key: str) -> str:
    """Return a string safe to use as a file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def write_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a .tmp file beside the target, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def context_around(text: str, needle: str, width: int = links.CONTEXT_CHARS) -> str:
    """Return `width` characters of text around the first copy of `needle` (or the start)."""
    flat = " ".join(text.split())
    core = re.sub(r"^https?://(www\.)?", "", needle.lower())[:60]
    index = flat.lower().find(core)
    start = max(0, index + len(core) // 2 - width // 2) if index >= 0 else 0
    return flat[start : start + width]


def ends_in_cut_link(line: str) -> bool:
    """Return True when the line ends in a GitHub link cut over the line break."""
    tokens = line.split()
    tail = tokens[-1].lower() if tokens else ""
    if not tail.endswith(LINK_CUT_ENDINGS):
        return False
    return "github" in tail or re.fullmatch(r"https?://(www\.)?", tail) is not None


def join_lines(lines: list[str], separator: str = " ") -> str:
    """Join text lines, gluing a link cut over a line break back together."""
    pieces: list[str] = []
    for i, line in enumerate(lines):
        if i > 0:
            pieces.append("" if ends_in_cut_link(lines[i - 1]) else separator)
        pieces.append(line)
    return "".join(pieces)


###############################################################################
# HTTP


def thread_session() -> requests.Session:
    """Return this thread's requests session, creating it on first use."""
    if not hasattr(_THREAD_LOCAL, "session"):
        _THREAD_LOCAL.session = requests.Session()
        _THREAD_LOCAL.session.headers["User-Agent"] = USER_AGENT
    return _THREAD_LOCAL.session


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=3)
def http_get(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
    """GET with retries; return None for a missing or non-public URL (403, 404), else raise."""
    response = thread_session().get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
    if response.status_code in (403, 404):
        return None
    response.raise_for_status()
    return response


class RateLimiter:
    """Space requests across all threads, and push everyone back after a 429."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        """Block until this thread's request slot."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def pause(self, seconds: float) -> None:
        """Push every thread's next slot back, after a 429."""
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


###############################################################################
# Per-source published-DOI lookups: raw responses kept on disk and in the response table

RESPONSE_ERRORS = (requests.RequestException, RuntimeError, ValueError, etree.XMLSyntaxError)


def response_row(
    api: str,
    key: str,
    ok: bool,
    error: str | None,
    retrieved_at: str,
    response: Any,
) -> dict[str, Any]:
    """Return one row of the API-response table."""
    return {
        "api": api,
        "key": key,
        "ok": ok,
        "error": error,
        "retrieved_at": retrieved_at,
        "response_json": json.dumps(response) if response is not None else None,
    }


def cached_lookup(
    api: str,
    key: str,
    folder: Path,
    fetch: Callable[[], Any],
    responses: list[dict[str, Any]],
) -> tuple[bool, Any]:
    """Return (ok, raw response) from the on-disk copy or `fetch()`; errors are never cached."""
    path = folder / f"{safe_name(key)}.json"
    if path.exists():
        retrieved = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(
            timespec="seconds"
        )
        data = json.loads(path.read_text())
        responses.append(response_row(api, key, True, None, retrieved, data))
        return True, data
    now = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        data = fetch()
    except RESPONSE_ERRORS as error:
        responses.append(response_row(api, key, False, str(error)[:300], now, None))
        return False, None
    write_atomic(path, json.dumps(data).encode())
    responses.append(response_row(api, key, True, None, now, data))
    return True, data


def run_lookups(
    rows: list[dict[str, Any]],
    one: Callable[[dict[str, Any]], tuple[bool, str | None]],
    workers: int,
    desc: str,
) -> dict[str, str | None]:
    """Run `one(row) -> (ok, published DOI)` over rows; keep only the rows that succeeded."""
    from tqdm import tqdm

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(executor.map(one, rows), total=len(rows), desc=desc))
    return {row["article_id"]: doi for row, (ok, doi) in zip(rows, results, strict=True) if ok}


def osf_published_dois(
    rows: list[dict[str, Any]],
    cache: Path,
    responses: list[dict[str, Any]],
    provider: str,
) -> dict[str, str | None]:
    """Return each OSF preprint's published (article) DOI, fetching 50 records a request."""
    limiter = RateLimiter(1)
    folder = cache / "published_doi" / f"osf_{provider}"
    ids = sorted({r["article_id"] for r in rows})
    todo = [i for i in ids if not (folder / f"{safe_name(i)}.json").exists()]
    records: dict[str, dict[str, Any] | None] = {}
    for start in range(0, len(todo), OSF_BATCH):
        batch = todo[start : start + OSF_BATCH]
        try:
            page = osf_get_json(
                "https://api.osf.io/v2/preprints/",
                limiter,
                {"filter[id]": ",".join(batch), "page[size]": 100},
            )
        except RESPONSE_ERRORS as error:
            now = datetime.now(UTC).isoformat(timespec="seconds")
            responses.extend(
                response_row(f"osf_{provider}", i, False, str(error)[:300], now, None)
                for i in batch
            )
            continue
        latest: dict[str, dict[str, Any]] = {}
        for record in page.get("data", []):
            guid, _, version = record["id"].partition("_v")
            if guid not in latest or int(version or 0) > int(
                latest[guid]["id"].partition("_v")[2] or 0
            ):
                latest[guid] = record
        records.update({i: latest.get(i) for i in batch})
    result: dict[str, str | None] = {}
    for guid in ids:
        if guid in todo and guid not in records:
            continue
        ok, data = cached_lookup(
            f"osf_{provider}", guid, folder, lambda guid=guid: records[guid], responses
        )
        if ok:
            result[guid] = clean_doi(((data or {}).get("attributes") or {}).get("doi"))
    return result


def jats_published_article_refs(xml: bytes) -> list[tuple[str, str]]:
    """Return (id type, id) for each published-article link in a JATS preprint record."""
    if b"published-article" not in xml:
        return []
    refs: list[tuple[str, str]] = []
    for el in etree.fromstring(xml, parser=etree.XMLParser(recover=True)).iter():
        if not isinstance(el.tag, str) or etree.QName(el).localname != "related-article":
            continue
        if el.get("related-article-type") != "published-article":
            continue
        href = next((v for k, v in el.attrib.items() if k.endswith("href")), None)
        if href:
            refs.append(((el.get("ext-link-type") or "").lower(), href.strip()))
    return refs


OSF_BATCH = 50
OSF_DOWNLOAD = "https://osf.io/download/{file_id}/"
OSF_FILES = "https://files.osf.io/v1/resources/{preprint_id}/providers/osfstorage/{file_id}"
OSF_TIMEOUT_SECONDS = 120
OSF_MAX_FILE_BYTES = 80_000_000


def download_osf_file(
    file_id: str, limiter: RateLimiter, preprint_id: str | None = None, tries: int = 8
) -> bytes | None:
    """Download an OSF file within OSF's rate limit; None when it is gone or not public."""
    # files.osf.io is where osf.io/download redirects, so going there halves the requests
    url = (
        OSF_FILES.format(preprint_id=preprint_id, file_id=file_id)
        if preprint_id
        else OSF_DOWNLOAD.format(file_id=file_id)
    )
    for _ in range(tries):
        limiter.wait()
        try:
            response = thread_session().get(url, timeout=OSF_TIMEOUT_SECONDS)
        except requests.RequestException:
            time.sleep(10)
            continue
        if response.status_code == 429:
            limiter.pause(90.0)
            continue
        if response.status_code in (401, 403, 404, 410):
            return None
        if response.status_code >= 500:
            time.sleep(10)
            continue
        response.raise_for_status()
        if len(response.content) > OSF_MAX_FILE_BYTES:
            raise ValueError(f"file too large: {len(response.content)} bytes")
        return response.content
    raise RuntimeError(f"download failed after {tries} tries")


def osf_get_json(
    url: str, limiter: RateLimiter, params: dict[str, Any] | None = None, tries: int = 6
) -> dict[str, Any]:
    """GET one OSF API page as JSON, pausing on 429 and retrying server errors."""
    for _ in range(tries):
        limiter.wait()
        try:
            response = thread_session().get(url, params=params, timeout=OSF_TIMEOUT_SECONDS)
        except requests.RequestException:
            time.sleep(5)
            continue
        if response.status_code == 429:
            limiter.pause(90.0)
        elif response.status_code >= 500:
            time.sleep(5)
        else:
            response.raise_for_status()
            return response.json()
    raise RuntimeError(f"OSF request failed after {tries} tries: {url}")


def osf_platform_links(links_in_form: list[str], label: str) -> list[Hyperlink]:
    """Return (url, context) for each GitHub URL in a platform record's own link fields."""
    found: list[Hyperlink] = []
    for value in links_in_form or []:
        found.extend(
            (url, f"{label}: {value}"[: links.CONTEXT_CHARS])
            for url in links.find_github_urls(value)
        )
    return found


###############################################################################
# S3, by boto3 or by presigned URL


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of an object, filled by a `get_range(start, end)` callable."""

    def __init__(self, get_range: Any, size: int) -> None:
        self._get_range = get_range
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        """Report that reading is supported."""
        return True

    def seekable(self) -> bool:
        """Report that seeking is supported."""
        return True

    def tell(self) -> int:
        """Return the current offset."""
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to an offset, as io does."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        """Fill the buffer with one ranged read."""
        if self._pos >= self._size:
            return 0
        end = min(self._pos + len(buffer), self._size) - 1
        data = self._get_range(self._pos, end)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


class Reader:
    """Read requester-pays S3 objects with boto3, or with presigned URLs keyed "bucket/key"."""

    def __init__(self, presigned: dict[str, str] | None = None) -> None:
        self.presigned = presigned

    def _boto_client(self) -> Any:
        import boto3
        from botocore.config import Config

        if not hasattr(_THREAD_LOCAL, "s3"):
            config = Config(
                max_pool_connections=S3_POOL_CONNECTIONS,
                retries={"max_attempts": 10, "mode": "adaptive"},
            )
            _THREAD_LOCAL.s3 = boto3.client("s3", region_name="us-east-1", config=config)
        return _THREAD_LOCAL.s3

    def _headers(self, url: str) -> dict[str, str]:
        """Return the header a requester-pays URL was signed with, which must be sent too."""
        signed = parse_qs(urlparse(url).query).get("X-Amz-SignedHeaders", [""])[0]
        return {"x-amz-request-payer": "requester"} if "x-amz-request-payer" in signed else {}

    def _get_range(self, bucket: str, key: str, start: int, end: int) -> bytes:
        if self.presigned is not None:
            url = self.presigned[f"{bucket}/{key}"]
            response = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}", **self._headers(url)},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.content
        result = self._boto_client().get_object(
            Bucket=bucket, Key=key, Range=f"bytes={start}-{end}", RequestPayer="requester"
        )
        return result["Body"].read()

    def open_range(self, bucket: str, key: str, size: int, block_bytes: int = 1 << 18) -> Any:
        """Return a buffered, seekable file over one object, read by ranged GETs."""
        raw = _RangeFile(lambda start, end: self._get_range(bucket, key, start, end), size)
        return io.BufferedReader(raw, buffer_size=block_bytes)

    def download(self, bucket: str, key: str, dest: Path) -> None:
        """Download one whole object to `dest`."""
        tmp = dest.with_suffix(".part")
        if self.presigned is not None:
            url = self.presigned[f"{bucket}/{key}"]
            with requests.get(
                url, headers=self._headers(url), stream=True, timeout=HTTP_TIMEOUT_SECONDS
            ) as response:
                response.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1 << 22):
                        f.write(chunk)
        else:
            self._boto_client().download_file(
                bucket, key, str(tmp), ExtraArgs={"RequestPayer": "requester"}
            )
        tmp.replace(dest)


###############################################################################
# JATS XML (PMC, bioRxiv, medRxiv, Europe PMC)


def _is_href(attribute_name: str) -> bool:
    return attribute_name.lower().endswith("href")


def _tag_name(el: Element) -> str:
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def read_jats(xml: bytes) -> Paper | None:
    """Read JATS XML to text, GitHub hyperlinks and the article's DOI; None if unparseable."""
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    try:
        root = etree.fromstring(xml, parser)
    except etree.XMLSyntaxError:
        return None
    if root is None:
        return None
    text = " ".join("".join(root.itertext()).split())
    hrefs: list[Hyperlink] = []
    doi: str | None = None
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if doi is None and _tag_name(el) == "article-id" and el.get("pub-id-type") == "doi":
            doi = clean_doi(el.text)
        for key, value in el.attrib.items():
            if _is_href(key) and "github" in value.lower():
                holder = el.getparent() if el.getparent() is not None else el
                hrefs.append((value, context_around("".join(holder.itertext()), value)))
    return Paper(text=text, hrefs=hrefs, doi=doi)


def read_meca_xml(reader: Reader, bucket: str, key: str, size: int) -> bytes | None:
    """Read the article XML out of one bioRxiv or medRxiv MECA zip with ranged GETs."""
    with zipfile.ZipFile(reader.open_range(bucket, key, size)) as zf:
        names = [n for n in zf.namelist() if re.fullmatch(r"content/[^/]+\.xml", n)]
        digit_names = [n for n in names if re.fullmatch(r"content/\d+\.xml", n)]
        if digit_names or names:
            return zf.read((digit_names or names)[0])
    return None


###############################################################################
# LaTeX source (arXiv)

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


def _clean_latex(raw: str) -> str:
    text = "\n".join(COMMENT_PATTERN.sub("", line) for line in raw.split("\n"))
    for pattern, replacement in LATEX_ESCAPES:
        text = pattern.sub(replacement, text)
    return text


def latex_files(payload: bytes) -> list[tuple[str, str]]:
    """Return the (name, text) LaTeX and .bbl files in one arXiv submission."""
    try:
        data = gzip.decompress(payload)
    except (OSError, EOFError):
        return []
    if data[:4] == b"%PDF":
        return []
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as inner:
            files = []
            for member in inner.getmembers():
                if not member.isfile() or not member.name.lower().endswith(TEXT_SUFFIXES):
                    continue
                handle = inner.extractfile(member)
                if handle is not None:
                    files.append((member.name, handle.read().decode("utf-8", "replace")))
            return files
    except tarfile.TarError:
        pass
    if data[:5] == b"<?xml" or data[:6].lower().startswith(b"<html"):
        return []
    return [("main.tex", data.decode("utf-8", "replace"))]


def read_latex(files: list[tuple[str, str]]) -> Paper:
    """Read LaTeX and .bbl files to one text with comments and escapes removed."""
    texts = [_clean_latex(raw) for _, raw in files if "github" in raw.lower()]
    return Paper(text="\n".join(texts))


###############################################################################
# PDF (PsyArXiv, SocArXiv, EarthArXiv)


def _page_lines(text: str) -> list[str]:
    cleaned = unicodedata.normalize("NFKC", text)
    return [
        line.strip()
        for line in cleaned.split("\n")
        if line.strip() and not LINE_NUMBER_PATTERN.match(line)
    ]


def read_pdf(data: bytes) -> Paper:
    """Read a PDF to text (cut links rejoined) and its GitHub link annotations."""
    pymupdf = importlib.import_module("pymupdf")
    lines: list[str] = []
    hrefs: list[Hyperlink] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0]
            for block in blocks:
                lines.extend(_page_lines(block[4]))
            for link in page.get_links():
                uri = re.sub(r"\s+", "", unicodedata.normalize("NFKC", link.get("uri") or ""))
                rect = link.get("from")
                if "github" not in uri.lower() or rect is None:
                    continue
                holder = next(
                    (b[4] for b in blocks if pymupdf.Rect(b[:4]).intersects(rect)), ""
                )
                hrefs.append((uri, context_around(holder, uri)))
    return Paper(text=join_lines(lines), hrefs=hrefs)


###############################################################################
# DOCX (PsyArXiv, SocArXiv)

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
INSTR_HYPERLINK = re.compile(r'HYPERLINK\s+"([^"]+)"')


def read_docx(data: bytes) -> Paper:
    """Read a Word file to text (body, footnotes, endnotes) and its GitHub hyperlinks."""
    lines: list[str] = []
    hrefs: list[Hyperlink] = []
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        rels: dict[str, str] = {}
        if "word/_rels/document.xml.rels" in names:
            rel_root = etree.fromstring(z.read("word/_rels/document.xml.rels"), parser)
            rels = {
                rel.get("Id", ""): rel.get("Target", "")
                for rel in rel_root
                if rel.get("TargetMode") == "External"
            }
        parts = [
            "word/document.xml",
            *sorted(n for n in names if re.match(r"word/(foot|end)notes\.xml$", n)),
        ]
        for part in parts:
            root = etree.fromstring(z.read(part), parser)
            if root is None:
                continue
            for para in root.iter(f"{W_NS}p"):
                text = "".join(t.text or "" for t in para.iter(f"{W_NS}t")).strip()
                if text:
                    lines.append(text)
                targets = [
                    rels.get(h.get(f"{R_NS}id", ""), "") for h in para.iter(f"{W_NS}hyperlink")
                ]
                targets += [
                    m.group(1)
                    for instr in para.iter(f"{W_NS}instrText")
                    for m in INSTR_HYPERLINK.finditer(instr.text or "")
                ]
                hrefs.extend(
                    (target, context_around(text, target))
                    for target in targets
                    if "github" in target.lower()
                )
    return Paper(text=join_lines(lines), hrefs=hrefs)


def read_pdf_or_docx(data: bytes) -> Paper | None:
    """Read a PDF or Word file by its magic bytes; None for any other kind of file."""
    if b"%PDF-" in data[:1024]:
        return read_pdf(data)
    if data[:2] == b"PK":
        try:
            return read_docx(data)
        except (zipfile.BadZipFile, KeyError):
            return None
    return None
