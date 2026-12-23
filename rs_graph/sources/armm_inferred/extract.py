"""Step 2, runs anywhere: fetch each paper, read it to text, and find every GitHub link with
its context. Writes the links and fetch tables.

A source answers only "what are the articles, and how do I get each one's text and links?" by
filling in a `Source`. This module drives those functions. It is imported on the fetch servers
as well as on the orchestrator and the Mac, so it must not import anything the fetch servers
lack (no sqlmodel, pyalex or sci-soft-models): the later steps live in `enrich.py`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

from . import api_cache, documents, links

###############################################################################

# The folder that holds one `rs-graph-<source>` data folder per source. It is the folder
# beside rs-graph/ (found from this file, so it works from any working directory); the
# orchestrator sets RSG_DATA_ROOT to its own disk.
DATA_ROOT = Path(os.environ.get("RSG_DATA_ROOT") or Path(__file__).resolve().parents[4])
# The sub-folder of `outputs/` a run writes to: the 1,000-article sample uses the default, the
# full run sets RSG_OUTPUTS_NAME to `armm-inferred-full`.
OUTPUTS_NAME = os.environ.get("RSG_OUTPUTS_NAME", "armm-inferred")

LINKS_SCHEMA: dict[str, Any] = {
    "article_id": pl.String,
    "raw_url": pl.String,
    "context": pl.String,
    "link_origin": pl.String,
    # The cleaned columns below stay empty here and are filled by `enrich.reclean_links`
    "repo_owner": pl.String,
    "repo_name": pl.String,
    "repo_identifier": pl.String,
    "clean_status": pl.String,
}
FETCH_SCHEMA: dict[str, Any] = {
    "article_id": pl.String,
    "fetch_ok": pl.Boolean,
    "error": pl.String,
    "paper_doi": pl.String,
    "n_chars": pl.Int64,
    "n_links": pl.Int64,
    # JSON list of [id type, id]: the "published as" links a JATS preprint record carries
    "published_article_refs": pl.String,
}
RESPONSES_SCHEMA: dict[str, Any] = {
    "api": pl.String,
    "key": pl.String,
    "ok": pl.Boolean,
    # True when the API said for certain there is no answer (cached; see `api_cache`)
    "negative": pl.Boolean,
    "error": pl.String,
    "retrieved_at": pl.String,
    "response_json": pl.String,
}

# (frame row, the paper read from it or None, the error text or None)
PaperResult = tuple[dict[str, Any], documents.Paper | None, str | None]


@dataclass(frozen=True)
class Source:
    """One source: how to list its articles, fetch each one and read it to text and links.

    `article_url` is a format string over `article_id` and `source_doi`. `list_articles` returns
    the full-run frame (article_id, source_doi and the fetch keys). `fetch` returns the document
    bytes for a frame row (None when there are none) and `read` turns them into a Paper. `read`
    runs even without bytes, so a source can still return the links its platform records. A
    source that fetches in bulk (arXiv's tars) sets `read_in_bulk` instead of `fetch`/`read`.
    """

    name: str
    data_folder: str
    article_url: str
    list_articles: Callable[[Path], pl.DataFrame]
    fetch: Callable[[dict[str, Any]], bytes | None] | None = None
    read: Callable[[dict[str, Any], bytes | None], documents.Paper | None] | None = None
    # "full_text", or "abstract" when only the abstract is available (a lower bound on links)
    text_scope: str = "full_text"
    workers: int = 16
    read_in_bulk: Callable[[list[dict[str, Any]], int], Iterator[PaperResult]] | None = None
    # Optional per-source published-DOI lookup, preferred over Semantic Scholar:
    # (frame rows, cache folder, response rows to append) -> {article_id: DOI}
    published_dois: (
        Callable[[list[dict[str, Any]], Path, list[dict[str, Any]]], dict[str, str | None]]
        | None
    ) = None
    # How many articles one shard holds in a full run (the unit saved, skipped and retried)
    shard_size: int = 50_000

    def __post_init__(self) -> None:
        """Check that the source reads either one article at a time or in bulk, not both."""
        one_by_one = self.fetch is not None and self.read is not None
        if one_by_one == (self.read_in_bulk is not None):
            raise ValueError(
                f"{self.name}: give either fetch and read, or read_in_bulk, and not both"
            )

    def outputs_dir(self) -> Path:
        """Return the folder this source's output tables go in."""
        return DATA_ROOT / self.data_folder / "outputs" / OUTPUTS_NAME

    def cache_dir(self) -> Path:
        """Return the folder this source's API caches go in."""
        return DATA_ROOT / self.data_folder / "cache" / OUTPUTS_NAME

    def path(self, table_name: str) -> Path:
        """Return the parquet path for one of this source's tables."""
        return self.outputs_dir() / f"{self.name}-{table_name}.parquet"


###############################################################################


def url_dedupe_key(url: str) -> str:
    """Return a URL lowercased without scheme, `www.` or trailing slash, to compare links."""
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower()).rstrip("/")


def _fetch_and_read(source: Source, row: dict[str, Any]) -> PaperResult:
    """Fetch and read one article; failures become an error text, never an exception."""
    assert source.fetch is not None and source.read is not None
    data: bytes | None = None
    error: str | None = None
    try:
        data = source.fetch(row)
        if data is None:
            error = "fetch_failed"
    except Exception as e:
        error = api_cache.error_text(e)
    # `read` runs even without bytes, so a source can still return its platform-recorded links
    try:
        paper = source.read(row, data)
    except Exception as e:
        paper, error = None, api_cache.error_text(e)
    if paper is None and error is None:
        error = "unreadable"
    return row, paper, error


def iter_papers(
    source: Source, rows: list[dict[str, Any]], workers: int
) -> Iterator[PaperResult]:
    """Yield (row, paper, error) for every frame row, fetching with the source's workers."""
    if source.read_in_bulk is not None:
        yield from source.read_in_bulk(rows, workers)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from tqdm(
            executor.map(lambda row: _fetch_and_read(source, row), rows),
            total=len(rows),
            desc=f"Fetching {source.name}",
            mininterval=30,
        )


def paper_link_rows(article_id: str, paper: documents.Paper) -> list[dict[str, Any]]:
    """Find every GitHub link in a paper and return one raw row per link (not yet cleaned)."""
    # Links typed in the text, each with the text around it
    found: list[tuple[str, str, str]] = [
        (url, context, "text")
        for url, context in links.find_github_urls_with_context(paper.text)
    ]
    text_keys = {url_dedupe_key(url) for url, _, _ in found}

    # Real hyperlinks (JATS href, PDF annotation, Word link). The target is the full URL even
    # when the visible text is shortened, so keep those the text did not already show
    hyperlinks = [
        (urls[0], context, "hyperlink")
        for target, context in paper.hyperlinks
        if (urls := links.find_github_urls(target)) and url_dedupe_key(urls[0]) not in text_keys
    ]
    # A link in the text cut short by a line break is dropped when a hyperlink has it in full
    hyperlink_keys = {url_dedupe_key(url) for url, _, _ in hyperlinks}
    found = [
        item
        for item in found
        if not any(
            key != url_dedupe_key(item[0]) and key.startswith(url_dedupe_key(item[0]))
            for key in hyperlink_keys
        )
    ]
    found += hyperlinks

    # Links the preprint server records itself (for example OSF data links)
    for target, context in paper.platform_links:
        found.extend(
            (url, context, "platform_metadata") for url in links.find_github_urls(target)
        )

    return [
        {
            "article_id": article_id,
            "raw_url": url,
            "context": context,
            "link_origin": origin,
            "repo_owner": None,
            "repo_name": None,
            "repo_identifier": None,
            "clean_status": None,
        }
        for url, context, origin in found
    ]


def extract_links(
    source: Source, frame: pl.DataFrame, workers: int | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Fetch and read every framed article; return the links, fetch and linking-article tables.

    The third table holds the frame rows of the articles that have at least one link. For most
    sources that is a slice of `frame`; for arXiv, whose frame rows are whole tars, it is one
    row per paper found, which is how the papers get their rows.
    """
    link_rows: list[dict[str, Any]] = []
    fetch_rows: list[dict[str, Any]] = []
    linking_rows: list[dict[str, Any]] = []
    for row, paper, error in iter_papers(source, frame.to_dicts(), workers or source.workers):
        article_id = str(row["article_id"])
        rows = paper_link_rows(article_id, paper) if paper is not None else []
        link_rows.extend(rows)
        if rows:
            linking_rows.append({**row, "article_id": article_id})
        fetch_rows.append(
            {
                "article_id": article_id,
                "fetch_ok": error is None,
                "error": error,
                "paper_doi": paper.doi if paper is not None else None,
                "n_chars": len(paper.text) if paper is not None else None,
                "n_links": len(rows),
                "published_article_refs": (
                    json.dumps(paper.published_article_refs)
                    if paper is not None and paper.published_article_refs
                    else None
                ),
            }
        )
    return (
        pl.DataFrame(link_rows, schema=LINKS_SCHEMA),
        pl.DataFrame(fetch_rows, schema=FETCH_SCHEMA),
        pl.DataFrame(linking_rows, infer_schema_length=None),
    )


def lookup_rows(frame: pl.DataFrame, fetch_df: pl.DataFrame) -> list[dict[str, Any]]:
    """Return the frame rows a published-DOI lookup needs: the frame plus what the fetch found.

    A source's lookup may need the DOI the paper gives for itself (when the frame has none) or
    something read from the paper (PMC's "published as" link), so each row carries the fetch
    table's columns too. Rows with no DOI have no pairs and are left out.
    """
    extra_columns = [c for c in fetch_df.columns if c not in frame.columns]
    return (
        frame.join(fetch_df.select("article_id", *extra_columns), on="article_id", how="left")
        .with_columns(pl.coalesce("source_doi", "paper_doi").alias("source_doi"))
        .filter(pl.col("source_doi").is_not_null())
        .to_dicts()
    )
