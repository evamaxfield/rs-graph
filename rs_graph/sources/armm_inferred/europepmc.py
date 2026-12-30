"""Europe PMC: full-text XML of preprints only Europe PMC holds (SRC:PPR), from its bulk files.

Europe PMC's REST API lists preprints (`SRC:PPR`) with full text. Their JATS XML is read from
Europe PMC's bulk `.xml.gz` files (downloaded once), and the few preprints missing from those
files fall back to the REST API. Preprints that have a PMCID are the `pmc` source instead. The
published DOI comes from the "Preprint of" comment-correction link on the preprint record,
which names the published article's record. Outputs and run scripts live in
research/rs-graph-europepmc/.
"""

from __future__ import annotations

import dataclasses
import functools
import gzip
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
from lxml import etree

from . import api_cache, documents, extract, http_fetch

###############################################################################

SOURCE_NAME = "europepmc"
DATA_FOLDER = "rs-graph-europepmc"
REST_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PREPRINT_QUERY = "SRC:PPR AND HAS_FT:Y"
SEARCH_PAGE_SIZE = 1000
BULK_URL = "https://ftp.ebi.ac.uk/pub/databases/pmc/preprints/"
# Pinned to the dump first downloaded into this folder (with curl, see the README); a newer
# dump goes in a new folder name
BULK_FOLDER = extract.DATA_ROOT / DATA_FOLDER / "cache" / "preprints-fulltext"
BULK_FILE_NAME = re.compile(r"PPR(\d+)_PPR(\d+)\.xml\.gz")
# Downloaded last, so its presence marks the dump as complete
BULK_ID_LIST = "pprid.txt.gz"
PUBLISHED_BATCH = 100
# One try on a server error (500): the preprints the dump lacks mostly fail that way
API_NOT_PUBLIC_STATUSES = (403, 404, 500)


def preprint_of(record: dict[str, Any]) -> str | None:
    """Return "SOURCE:ID" of the first "Preprint of" link on a search record (None if none)."""
    corrections = (record.get("commentCorrectionList") or {}).get("commentCorrection", [])
    targets = [c for c in corrections if c.get("type") == "Preprint of" and c.get("id")]
    return f"{targets[0].get('source')}:{targets[0].get('id')}" if targets else None


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """List every Europe PMC preprint that has full text."""
    rows: list[dict[str, Any]] = []
    cursor = "*"
    while True:
        response = http_fetch.get_with_retries(
            f"{REST_BASE_URL}/search",
            {
                "query": PREPRINT_QUERY,
                "format": "json",
                "pageSize": SEARCH_PAGE_SIZE,
                "resultType": "core",
                "cursorMark": cursor,
            },
        )
        data = response.json() if response is not None else {}
        results = (data.get("resultList") or {}).get("result", [])
        rows.extend(
            {
                "article_id": r.get("id"),
                "source_doi": documents.clean_doi(r.get("doi")),
                "preprint_of": preprint_of(r),
            }
            for r in results
        )
        next_cursor = data.get("nextCursorMark")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    frame = pl.DataFrame(
        rows,
        schema={"article_id": pl.String, "source_doi": pl.String, "preprint_of": pl.String},
    ).unique("article_id", maintain_order=True)
    # Sorted by ID so a chunk falls in one bulk file, which then stops reading early
    return frame.sort(pl.col("article_id").str.extract(r"(\d+)", 1).cast(pl.Int64))


def fetch(row: dict[str, Any]) -> bytes | None:
    """Fetch one preprint's full-text XML from the REST API."""
    response = http_fetch.get_with_retries(
        f"{REST_BASE_URL}/{row['article_id']}/fullTextXML",
        not_public_statuses=API_NOT_PUBLIC_STATUSES,
    )
    return response.content if response is not None and response.content.strip() else None


def read(row: dict[str, Any], data: bytes | None) -> documents.Paper | None:
    """Read the article XML to text and links."""
    return documents.read_jats(data) if data else None


###############################################################################
# The bulk files


@functools.cache
def bulk_files() -> list[tuple[int, int, Path]]:
    """Return each local bulk file as (first ID, last ID, path), downloading the dump once."""
    if not (BULK_FOLDER / BULK_ID_LIST).exists():
        listing = http_fetch.get_with_retries(BULK_URL, not_public_statuses=())
        assert listing is not None
        names = sorted({m[0] for m in BULK_FILE_NAME.finditer(listing.text)})
        for name in [*names, BULK_ID_LIST]:
            if (BULK_FOLDER / name).exists():
                continue
            response = http_fetch.get_with_retries(f"{BULK_URL}{name}", not_public_statuses=())
            assert response is not None
            # A cut-off download must raise here, not leave a bad file to fail a chunk later
            expected = int(response.headers.get("Content-Length", len(response.content)))
            if len(response.content) != expected:
                raise OSError(f"{name}: got {len(response.content)} of {expected} bytes")
            api_cache.write_atomic(BULK_FOLDER / name, response.content)
    matches = [(BULK_FILE_NAME.fullmatch(p.name), p) for p in BULK_FOLDER.glob("PPR*.xml.gz")]
    return sorted((int(m[1]), int(m[2]), p) for m, p in matches if m is not None)


def bulk_file_for(article_id: str, files: list[tuple[int, int, Path]]) -> Path | None:
    """Return the bulk file whose ID range holds the preprint (None if between files)."""
    number = int(article_id.removeprefix("PPR"))
    return next((path for first, last, path in files if first <= number <= last), None)


def scan_bulk_file(
    path: Path, wanted: dict[str, dict[str, Any]]
) -> tuple[list[extract.PaperResult], list[dict[str, Any]]]:
    """Stream one bulk file and read the wanted preprints ({PPR ID: frame row}).

    Returns the results, and the wanted frame rows the file did not hold.
    """
    wanted = dict(wanted)
    results: list[extract.PaperResult] = []
    with gzip.open(path, "rb") as handle:
        for _, article in etree.iterparse(
            handle,
            events=("end",),
            tag="{*}article",
            recover=True,
            resolve_entities=False,
            huge_tree=True,
        ):
            id_element = article.find(".//{*}article-id[@pub-id-type='archive']")
            row = wanted.pop(id_element.text or "", None) if id_element is not None else None
            if row is not None:
                # The same bytes the API's fullTextXML serves, so `read_jats` reads them alike
                paper = documents.read_jats(etree.tostring(article))
                results.append((row, paper, None if paper is not None else "unreadable"))
            # Drop what was read so memory stays flat across a file of 1-2 GB
            article.clear()
            while article.getprevious() is not None:
                del article.getparent()[0]
            if not wanted:
                break
    return results, list(wanted.values())


def read_in_bulk(rows: list[dict[str, Any]], workers: int) -> Iterator[extract.PaperResult]:
    """Read a chunk's preprints from the bulk files; the ones they lack go to the REST API."""
    files = bulk_files()
    wanted_by_file: dict[Path, dict[str, dict[str, Any]]] = {}
    leftovers: list[dict[str, Any]] = []
    for row in rows:
        path = bulk_file_for(row["article_id"], files)
        if path is None:
            leftovers.append(row)
        else:
            wanted_by_file.setdefault(path, {})[row["article_id"]] = row
    for path, wanted in wanted_by_file.items():
        results, missing = scan_bulk_file(path, wanted)
        yield from results
        leftovers.extend(missing)
    yield from extract.iter_papers(API_SOURCE, leftovers, workers)


###############################################################################
# The published DOI


def _published_records(keys: list[str]) -> list[dict[str, Any] | None]:
    """Return each "SOURCE:ID" key's published record DOI as {"doi": ...}, None if not found."""
    terms = []
    for key in keys:
        source, record_id = key.split(":", 1)
        terms.append(f"(EXT_ID:{record_id} AND SRC:{source})")
    response = http_fetch.get_with_retries(
        f"{REST_BASE_URL}/search",
        {
            "query": " OR ".join(terms),
            "format": "json",
            "resultType": "lite",
            "pageSize": SEARCH_PAGE_SIZE,
        },
        not_public_statuses=(),
    )
    assert response is not None
    results = (response.json().get("resultList") or {}).get("result", [])
    # Same shape as the core records already cached under this folder, so they are reused
    found = {f"{r.get('source')}:{r.get('id')}": {"doi": r.get("doi")} for r in results}
    return [found.get(key) for key in keys]


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Read each preprint's published DOI from the record its "Preprint of" link names.

    A "Preprint of" comment correction is Europe PMC's record that this preprint was
    published as another article, given as that article's source (such as MED or PMC) and ID.
    The frame keeps it as `preprint_of`; the published records are looked up in batches.
    """
    answers = api_cache.cached_batch_call(
        "europepmc_published",
        sorted({row["preprint_of"] for row in rows if row["preprint_of"]}),
        cache / "published_doi" / "europepmc_published",
        _published_records,
        responses,
        PUBLISHED_BATCH,
    )
    # No link means "no published DOI"; a link whose batch failed is left out ("not looked up")
    dois: dict[str, str | None] = {}
    for row in rows:
        link = row["preprint_of"]
        if not link:
            dois[row["article_id"]] = None
        elif link in answers:
            dois[row["article_id"]] = documents.clean_doi((answers[link] or {}).get("doi"))
    return dois


API_SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder=DATA_FOLDER,
    list_articles=list_articles,
    fetch=fetch,
    read=read,
    workers=16,
    published_dois=published_dois,
)

# Reads the bulk files first and the REST API only for preprints they lack
SOURCE = dataclasses.replace(API_SOURCE, fetch=None, read=None, read_in_bulk=read_in_bulk)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
