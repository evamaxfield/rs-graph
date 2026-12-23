"""EarthArXiv: the PDF of each preprint, from the Janeway API, plus supplementary-file links.

Supplementary-file links are platform metadata and are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-eartharxiv/.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, links, pipeline

###############################################################################

SOURCE_NAME = "eartharxiv"
API_URL = "https://eartharxiv.org/api/preprints/"
SITE_URL = "https://eartharxiv.org"
API_PAGE_SIZE = 500
MAX_PDF_BYTES = 150 * 1024 * 1024


def _pdf_urls(record: dict[str, Any]) -> list[str]:
    """Return the PDF URLs, highest download ID (taken as the current version) first."""
    found: list[tuple[int, str]] = []
    for f in record.get("files") or []:
        match = re.search(r"/download/(\d+)/?$", f.get("download_url") or "")
        if f.get("mime_type") == "application/pdf" and match:
            found.append((int(match.group(1)), f"{SITE_URL}{f['download_url']}"))
    return [url for _, url in sorted(found, reverse=True)]


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return every EarthArXiv preprint from the API, with its PDF and supplementary URLs."""
    rows: list[dict[str, Any]] = []
    url: str | None = f"{API_URL}?limit={API_PAGE_SIZE}&offset=0"
    while url:
        response = documents.http_get(url)
        assert response is not None
        data = response.json()
        rows.extend(
            {
                "article_id": str(r["pk"]),
                "source_doi": documents.clean_doi(r.get("preprint_doi")),
                "pdf_urls": _pdf_urls(r),
                "supplementary_urls": [
                    s.get("url") or "" for s in r.get("supplementary_files") or []
                ],
            }
            for r in data["results"]
        )
        url = data.get("next")
        time.sleep(1)
    return pl.DataFrame(rows)


def fetch(row: dict[str, Any], reader: documents.Reader) -> bytes | None:
    """Fetch the current PDF; a newer file version that is not public yet falls back."""
    for pdf_url in row.get("pdf_urls") or []:
        response = documents.http_get(pdf_url)
        if response is not None and len(response.content) <= MAX_PDF_BYTES:
            return response.content
    return None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the PDF; the supplementary-file links are added either way."""
    paper = documents.read_pdf(data) if data else documents.Paper(text="")
    paper.platform_links = [
        (url, f"supplementary file: {value}"[: links.CONTEXT_CHARS])
        for value in row.get("supplementary_urls") or []
        for url in links.find_github_urls(value)
    ]
    return paper


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Read the published DOI each preprint's Janeway API record carries (`doi`)."""
    folder = cache / "published_doi" / "janeway_api"
    wanted = {r["article_id"] for r in rows}
    result: dict[str, str | None] = {}
    if all((folder / f"{pk}.json").exists() for pk in wanted):
        records: dict[str, dict[str, Any]] = {}
    else:
        records = {}
        url: str | None = f"{API_URL}?limit={API_PAGE_SIZE}&offset=0"
        while url:
            response = documents.http_get(url)
            assert response is not None
            data = response.json()
            records.update({str(r["pk"]): r for r in data["results"] if str(r["pk"]) in wanted})
            url = data.get("next")
            time.sleep(1)
    for pk in sorted(wanted):
        if pk not in records and not (folder / f"{pk}.json").exists():
            continue
        ok, record = documents.cached_lookup(
            "janeway_api",
            pk,
            folder,
            lambda pk=pk: {k: v for k, v in records[pk].items() if k in ("pk", "doi")},
            responses,
        )
        if ok:
            result[pk] = documents.clean_doi(record.get("doi"))
    return result


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-eartharxiv",
    article_url="https://eartharxiv.org/repository/view/{article_id}/",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=4,
    published_dois=published_dois,
)
