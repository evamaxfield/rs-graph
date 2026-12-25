"""The Open Science Framework (OSF), which hosts PsyArXiv and SocArXiv: listing, downloads and
published-DOI lookups.

OSF serves files and a JSON API, both with a strict rate limit (osf.io/download answered 429
after about 100 requests a minute). Both sources use one `DOWNLOAD_LIMITER` here, so they stay
under the limit together when they share a process.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, http_fetch, links

###############################################################################

OSF_API = "https://api.osf.io/v2/preprints/"
OSF_DOWNLOAD = "https://osf.io/download/{file_id}/"
OSF_FILES = "https://files.osf.io/v1/resources/{preprint_id}/providers/osfstorage/{file_id}"
PAGE_SIZE = 100
# The most preprint IDs one `filter[id]` lookup takes
LOOKUP_BATCH = 50
LIST_FIELDS = (
    "title,description,doi,data_links,has_data_links,version,is_latest_version,"
    "date_published,date_withdrawn,reviews_state,primary_file"
)
TIMEOUT_SECONDS = 120
MAX_FILE_BYTES = 80_000_000
RATE_LIMIT_PAUSE_SECONDS = 90.0
VERSION_SUFFIX_PATTERN = re.compile(r"_v\d+$")

# One download a second, shared by every OSF source in the process
DOWNLOAD_LIMITER = http_fetch.RateLimiter(per_second=1.0)

###############################################################################


def strip_version(osf_id: str) -> str:
    """Return an OSF preprint ID or DOI without its version suffix (`_v2`)."""
    return VERSION_SUFFIX_PATTERN.sub("", osf_id)


def get_json(
    url: str,
    limiter: http_fetch.RateLimiter,
    params: dict[str, Any] | None = None,
    tries: int = 6,
) -> dict[str, Any]:
    """GET one OSF API page as JSON, pausing on 429 and retrying server errors."""
    response = http_fetch.get_with_retries(
        url,
        params,
        limiter=limiter,
        not_public_statuses=(),
        tries=tries,
        rate_limit_wait_seconds=RATE_LIMIT_PAUSE_SECONDS,
        timeout=TIMEOUT_SECONDS,
    )
    assert response is not None
    return response.json()


def download_file(file_id: str, preprint_id: str | None = None, tries: int = 8) -> bytes | None:
    """Download an OSF file within OSF's rate limit; None when it is gone or not public.

    With a `preprint_id` the file comes from files.osf.io, where osf.io/download redirects, so
    going there directly halves the requests.
    """
    url = (
        OSF_FILES.format(preprint_id=preprint_id, file_id=file_id)
        if preprint_id
        else OSF_DOWNLOAD.format(file_id=file_id)
    )
    response = http_fetch.get_with_retries(
        url,
        limiter=DOWNLOAD_LIMITER,
        not_public_statuses=(401, 403, 404, 410),
        tries=tries,
        error_wait_seconds=10.0,
        rate_limit_wait_seconds=RATE_LIMIT_PAUSE_SECONDS,
        timeout=TIMEOUT_SECONDS,
    )
    if response is None:
        return None
    if len(response.content) > MAX_FILE_BYTES:
        raise ValueError(f"file too large: {len(response.content)} bytes")
    return response.content


def list_preprints(provider: str, require_accepted: bool) -> pl.DataFrame:
    """List an OSF provider's latest, non-withdrawn preprints that have a primary file."""
    limiter = http_fetch.RateLimiter(1.0)
    params = {
        "filter[provider]": provider,
        "page[size]": PAGE_SIZE,
        "fields[preprints]": LIST_FIELDS,
    }
    first = get_json(OSF_API, limiter, {**params, "page": 1})
    n_pages = -(-int(first["links"]["meta"]["total"]) // PAGE_SIZE)
    pages = [first] + [
        get_json(OSF_API, limiter, {**params, "page": page}) for page in range(2, n_pages + 1)
    ]
    rows: dict[str, dict[str, Any]] = {}
    for record in (r for page in pages for r in page.get("data", [])):
        attributes = record.get("attributes", {})
        primary = (
            record.get("relationships", {}).get("primary_file", {}).get("data") or {}
        ).get("id")
        if (
            attributes.get("is_latest_version") is False
            or attributes.get("date_withdrawn")
            or not primary
            or (require_accepted and attributes.get("reviews_state") != "accepted")
        ):
            continue
        guid = strip_version(record["id"])
        preprint_doi = documents.clean_doi(record.get("links", {}).get("preprint_doi"))
        rows[guid] = {
            "article_id": guid,
            "source_doi": strip_version(preprint_doi) if preprint_doi else None,
            "preprint_id": record["id"],
            "primary_file_id": primary,
            "data_links": [str(x) for x in attributes.get("data_links") or []],
        }
    return pl.DataFrame(list(rows.values()))


def read_primary_file(data: bytes | None, data_links: list[str], label: str) -> documents.Paper:
    """Read a preprint's primary file (PDF or Word) and add its OSF data links.

    A file that cannot be read (a .doc, an .odt, an HTML page) raises, so the article is
    recorded as a failed fetch and does not count as a paper with no links.
    """
    paper = documents.Paper(text="")
    if data:
        read_paper = documents.read_pdf_or_docx(data)
        if read_paper is None:
            raise ValueError("unreadable_file: not a PDF or a .docx")
        paper = read_paper
    # Data links are the preprint server's own metadata, not part of the paper
    paper.platform_links = [
        (url, f"{label}: {value}"[: links.CONTEXT_CHARS])
        for value in data_links
        for url in links.find_github_urls(value)
    ]
    return paper


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]], provider: str
) -> dict[str, str | None]:
    """Return each OSF preprint's published (article) DOI, looking up 50 records a request."""
    limiter = http_fetch.RateLimiter(1)

    def fetch_batch(batch: list[str]) -> list[dict[str, Any] | None]:
        page = get_json(
            OSF_API, limiter, {"filter[id]": ",".join(batch), "page[size]": PAGE_SIZE}
        )
        # A preprint ID has one record per version (`abc12_v2`); keep the highest version
        latest: dict[str, dict[str, Any]] = {}
        for record in page.get("data", []):
            guid, _, version = record["id"].partition("_v")
            if guid not in latest or int(version or 0) > int(
                latest[guid]["id"].partition("_v")[2] or 0
            ):
                latest[guid] = record
        return [latest.get(guid) for guid in batch]

    records = api_cache.cached_batch_call(
        f"osf_{provider}",
        sorted({r["article_id"] for r in rows}),
        cache / "published_doi" / f"osf_{provider}",
        fetch_batch,
        responses,
        LOOKUP_BATCH,
    )
    return {
        guid: documents.clean_doi(((record or {}).get("attributes") or {}).get("doi"))
        for guid, record in records.items()
    }
