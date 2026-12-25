"""EarthArXiv: the PDF of each preprint, from the Janeway API, plus supplementary-file links.

EarthArXiv runs on Janeway, whose API lists every preprint with its PDF files and any
supplementary files. The current PDF is read for GitHub links, and the URLs of supplementary
files are also searched (a link there is the author's own deposit). The published DOI is the
`doi` field of the same API record. Supplementary-file links are platform metadata and are
marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-eartharxiv/.
"""

from __future__ import annotations

import functools
import json
import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch, links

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


def article_row(record: dict[str, Any]) -> dict[str, Any]:
    """Return one frame row from an API record: its IDs, PDF URLs and supplementary URLs.

    `api_published_doi` is the record's `doi` field, the DOI of the published article. It is
    kept in the frame so the published-DOI lookup needs no second pass over the API.
    """
    return {
        "article_id": str(record["pk"]),
        "source_doi": documents.clean_doi(record.get("preprint_doi")),
        "api_published_doi": documents.clean_doi(record.get("doi")),
        "pdf_urls": _pdf_urls(record),
        "supplementary_urls": [
            s.get("url") or "" for s in record.get("supplementary_files") or []
        ],
    }


def _all_api_records() -> list[dict[str, Any]]:
    """Page through the whole preprint API and return every record."""
    records: list[dict[str, Any]] = []
    url: str | None = f"{API_URL}?limit={API_PAGE_SIZE}&offset=0"
    while url:
        response = http_fetch.get_with_retries(url)
        assert response is not None
        data = response.json()
        records.extend(data["results"])
        url = data.get("next")
        time.sleep(1)
    return records


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return every EarthArXiv preprint, with its PDF and supplementary URLs.

    The saved copy of the API (cache/api_preprints.json) is read first; the API is only paged
    through when there is no saved copy.
    """
    saved_path = cache_dir / "api_preprints.json"
    records = json.loads(saved_path.read_text()) if saved_path.exists() else _all_api_records()
    return pl.DataFrame([article_row(record) for record in records])


def fetch(row: dict[str, Any]) -> bytes | None:
    """Fetch the current PDF; a newer file version that is not public yet falls back."""
    for pdf_url in row.get("pdf_urls") or []:
        response = http_fetch.get_with_retries(pdf_url)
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
    """Read the published DOI each preprint's Janeway API record carries (`doi`).

    The frame holds that field (`api_published_doi`), so no API call is made here; the answer
    is still saved in the cache and the response table like every other lookup.
    """

    def record_published_doi(row: dict[str, Any]) -> api_cache.LookupResult:
        pk = row["article_id"]

        def read_from_frame() -> dict[str, Any]:
            if "api_published_doi" not in row:
                raise ValueError("the frame has no api_published_doi column")
            return {"pk": pk, "doi": row["api_published_doi"]}

        ok, record = api_cache.cached_api_call(
            "janeway_api",
            pk,
            cache / "published_doi" / "janeway_api",
            read_from_frame,
            responses,
        )
        return api_cache.LookupResult(ok, documents.clean_doi(record["doi"]) if ok else None)

    return api_cache.run_lookups(rows, record_published_doi, 1, "EarthArXiv published DOIs")


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-eartharxiv",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=4,
    published_dois=published_dois,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
