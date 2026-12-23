"""PsyArXiv: the primary file (PDF or Word) of each preprint, from OSF, plus OSF's data links.

PsyArXiv is hosted on the Open Science Framework (OSF). Its API lists the latest accepted
preprints, each with a primary file, which is downloaded from OSF within OSF's rate limit and
read as a PDF or Word file. Each preprint's `data_links` field is read as well. The published
DOI is the `doi` attribute of the OSF preprint record. OSF data links are platform metadata and
are marked `link_origin = platform_metadata`.
Outputs and run scripts live in research/rs-graph-psyarxiv/.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch, links
from .http_fetch import ObjectUrls

###############################################################################

SOURCE_NAME = "psyarxiv"
PROVIDER = "psyarxiv"
OSF_API = "https://api.osf.io/v2/preprints/"
PAGE_SIZE = 100
LIST_FIELDS = (
    "title,description,doi,data_links,has_data_links,version,is_latest_version,"
    "date_published,date_withdrawn,reviews_state,primary_file"
)
# osf.io/download answered 429 after ~100 requests a minute, so stay under that
LIMITER = http_fetch.RateLimiter(per_second=1 / 0.75)
OSF_VERSION_SUFFIX_PATTERN = re.compile(r"_v\d+$")


def strip_osf_version(osf_id: str) -> str:
    """Return an OSF preprint ID or DOI without its version suffix (`_v2`)."""
    return OSF_VERSION_SUFFIX_PATTERN.sub("", osf_id)


def list_osf_preprints(
    provider: str, limiter: http_fetch.RateLimiter, require_accepted: bool
) -> pl.DataFrame:
    """List an OSF provider's latest, non-withdrawn preprints that have a primary file."""
    params = {
        "filter[provider]": provider,
        "page[size]": PAGE_SIZE,
        "fields[preprints]": LIST_FIELDS,
    }
    first = http_fetch.osf_get_json(OSF_API, limiter, {**params, "page": 1})
    n_pages = -(-int(first["links"]["meta"]["total"]) // PAGE_SIZE)
    pages = [first] + [
        http_fetch.osf_get_json(OSF_API, limiter, {**params, "page": page})
        for page in range(2, n_pages + 1)
    ]
    rows: dict[str, dict[str, Any]] = {}
    for record in (r for page in pages for r in page.get("data", [])):
        attrs = record.get("attributes", {})
        primary = (
            record.get("relationships", {}).get("primary_file", {}).get("data") or {}
        ).get("id")
        if (
            attrs.get("is_latest_version") is False
            or attrs.get("date_withdrawn")
            or not primary
            or (require_accepted and attrs.get("reviews_state") != "accepted")
        ):
            continue
        guid = strip_osf_version(record["id"])
        preprint_doi = documents.clean_doi(record.get("links", {}).get("preprint_doi"))
        rows[guid] = {
            "article_id": guid,
            "source_doi": strip_osf_version(preprint_doi) if preprint_doi else None,
            "preprint_id": record["id"],
            "primary_file_id": primary,
            "data_links": [str(x) for x in attrs.get("data_links") or []],
        }
    return pl.DataFrame(list(rows.values()))


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List the PsyArXiv preprints to read."""
    return list_osf_preprints(PROVIDER, http_fetch.RateLimiter(10), require_accepted=True)


def fetch(row: dict[str, Any], object_urls: ObjectUrls) -> bytes | None:
    """Download the preprint's primary file."""
    return http_fetch.download_osf_file(row["primary_file_id"], LIMITER)


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the primary file (PDF or Word); the OSF data links are added either way."""
    paper = (documents.read_pdf_or_docx(data) if data else None) or documents.Paper(text="")
    paper.platform_links = osf_platform_links(row.get("data_links") or [], "OSF data link")
    return paper


def osf_platform_links(data_links: list[str], label: str) -> list[documents.LinkWithContext]:
    """Return (url, context) for each GitHub URL in a platform record's own link fields."""
    found: list[documents.LinkWithContext] = []
    for value in data_links:
        found.extend(
            (url, f"{label}: {value}"[: links.CONTEXT_CHARS])
            for url in links.find_github_urls(value)
        )
    return found


def osf_published_dois(
    rows: list[dict[str, Any]],
    cache: Path,
    responses: list[dict[str, Any]],
    provider: str,
) -> dict[str, str | None]:
    """Return each OSF preprint's published (article) DOI, fetching 50 records a request."""
    limiter = http_fetch.RateLimiter(1)
    folder = cache / "published_doi" / f"osf_{provider}"
    ids = sorted({r["article_id"] for r in rows})
    uncached_ids = [i for i in ids if not (folder / f"{api_cache.safe_name(i)}.json").exists()]
    records: dict[str, dict[str, Any] | None] = {}
    for start in range(0, len(uncached_ids), http_fetch.OSF_BATCH):
        batch = uncached_ids[start : start + http_fetch.OSF_BATCH]
        try:
            page = http_fetch.osf_get_json(
                OSF_API, limiter, {"filter[id]": ",".join(batch), "page[size]": PAGE_SIZE}
            )
        except api_cache.LOOKUP_ERRORS as error:
            now = api_cache.utc_timestamp()
            responses.extend(
                api_cache.response_row(
                    f"osf_{provider}", i, False, api_cache.error_text(error), now, None
                )
                for i in batch
            )
            continue
        # A preprint ID has one record per version (`abc12_v2`); keep the highest version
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
        # A batch that failed above is left out, so it reads as "not looked up"
        if guid in uncached_ids and guid not in records:
            continue
        ok, data = api_cache.cached_api_call(
            f"osf_{provider}", guid, folder, lambda guid=guid: records[guid], responses
        )
        if ok:
            result[guid] = documents.clean_doi(
                ((data or {}).get("attributes") or {}).get("doi")
            )
    return result


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up each preprint's published DOI in the OSF API."""
    return osf_published_dois(rows, cache, responses, SOURCE_NAME)


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-psyarxiv",
    article_url="https://osf.io/preprints/psyarxiv/{article_id}",
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=12,
    published_dois=published_dois,
)
