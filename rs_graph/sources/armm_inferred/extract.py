"""Find every GitHub link in a source's papers and write them as a parquet of
`paper_doi`, `alternate_dois` and `github_link`, the input of the ARMM inferred source pipeline
(`rs_graph/bin/armm_inferred_source_pipeline.py`).

A source answers only "what are the articles, and how do I get each one's text and links?" by
filling in a `Source`. This module drives those functions: it fetches and reads each paper
(on Coiled workers when asked), cleans the links, finds each paper's published DOI and writes
the parquet. Each source module exposes the driver as `extract_github_links`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from prefect import flow
from prefect.futures import wait
from prefect.task_runners import ThreadPoolTaskRunner
from tqdm import tqdm

from ...bin.pipeline_utils import (
    CPU_THREADS_PER_MACHINE,
    _close_coiled_clusters,
    _get_small_cpu_api_cluster,
    _wrap_func_with_coiled_prefect_task,
)
from ...utils import code_host_parsing
from . import api_cache, documents, links, run_layout
from .run_layout import RunFolder

###############################################################################

# The folder that holds one `rs-graph-<source>` data folder per source. It is the folder
# beside rs-graph/, found from this file so it works from any working directory.
DATA_ROOT = Path(__file__).resolve().parents[4]

# Where the sources' published-DOI lookups cache their API answers, shared by every source
PUBLISHED_DOI_CACHE_DIR = DATA_ROOT / "rs-graph-armm-inferred-cache"
# The AWS paper buckets are in us-east-1, so same-region reads are free and fast
S3_COILED_REGION = "us-east-1"
# Fixed seed so a `sample` always keeps the same frame rows
SAMPLE_SEED = 20261222
FETCH_TASK_TIMEOUT_SECONDS = 2 * 3600
# How often to check which running chunks have finished
POLL_SECONDS = 10
# Prefect runs each submitted task in a thread; this bounds the threads of the flow
MAX_IN_FLIGHT_CHUNKS = 128
# Prefect's default thread pool is about the machine's core count, far fewer than the chunks we
# keep running at once on Coiled. (Typed Any because Prefect's overloads reject the generic.)
TASK_RUNNER: Any = ThreadPoolTaskRunner(max_workers=MAX_IN_FLIGHT_CHUNKS)

# The three columns of the parquet `extract_github_links` writes
GITHUB_LINKS_SCHEMA: dict[str, Any] = {
    "paper_doi": pl.String,
    "alternate_dois": pl.List(pl.String),
    "github_link": pl.String,
}

LINKS_SCHEMA: dict[str, Any] = {
    "article_id": pl.String,
    "raw_url": pl.String,
    "context": pl.String,
    "link_origin": pl.String,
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

    `list_articles` returns the full-run frame (article_id, source_doi and the fetch keys).
    `fetch` returns the document bytes for a frame row (None when there are none) and `read`
    turns them into a Paper. `read` runs even without bytes, so a source can still return the
    links its platform records. A source that fetches in bulk (arXiv's tars, Europe PMC's bulk
    files) sets `read_in_bulk` instead of `fetch`/`read`.
    """

    name: str
    data_folder: str
    list_articles: Callable[[Path], pl.DataFrame]
    fetch: Callable[[dict[str, Any]], bytes | None] | None = None
    read: Callable[[dict[str, Any], bytes | None], documents.Paper | None] | None = None
    workers: int = 16
    read_in_bulk: Callable[[list[dict[str, Any]], int], Iterator[PaperResult]] | None = None
    # Optional per-source published-DOI lookup, preferred over Semantic Scholar:
    # (frame rows, cache folder, response rows to append) -> {article_id: DOI}
    published_dois: (
        Callable[[list[dict[str, Any]], Path, list[dict[str, Any]]], dict[str, str | None]]
        | None
    ) = None
    # How many frame rows one chunk holds (the unit saved, skipped and retried on a rerun)
    chunk_size: int = 1000
    # True when the papers are read from the AWS paper buckets, which is the work that moves to
    # Coiled workers in us-east-1; the other sources read from their own servers on the Mac
    reads_from_s3: bool = False

    def __post_init__(self) -> None:
        """Check that the source reads either one article at a time or in bulk, not both."""
        one_by_one = self.fetch is not None and self.read is not None
        if one_by_one == (self.read_in_bulk is not None):
            raise ValueError(
                f"{self.name}: give either fetch and read, or read_in_bulk, and not both"
            )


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

    A source's lookup may need something read from the paper (PMC's "published as" link), so
    each row carries the fetch table's columns too.
    """
    extra_columns = [c for c in fetch_df.columns if c not in frame.columns]
    return frame.join(fetch_df.select("article_id", *extra_columns), on="article_id").to_dicts()


###############################################################################
# Clean links, build one row per (article, repository) and keep each DOI's newest version


def reclean_links(links_df: pl.DataFrame) -> pl.DataFrame:
    """Add each raw URL's cleaned `owner/repo` as `repo_identifier` (None when it is no repo).

    The fetch workers only find raw URLs, so the cleaning happens here. A URL is rejected for
    the reasons in `code_host_parsing.CodeHostParseError` (owner only, reserved path, ...).
    """
    repo_identifiers: list[str | None] = []
    for url in links_df["raw_url"].to_list():
        try:
            owner, repo = code_host_parsing.clean_github_url(url)
            repo_identifiers.append(f"{owner}/{repo}")
        except code_host_parsing.CodeHostParseError:
            repo_identifiers.append(None)
    return links_df.with_columns(
        pl.Series("repo_identifier", repo_identifiers, dtype=pl.String)
    )


def build_pairs(frame: pl.DataFrame, links_df: pl.DataFrame) -> pl.DataFrame:
    """Return one row per (article, cleaned repository), with the article's frame columns."""
    # `last_modified` (bioRxiv, medRxiv) says which package of a DOI is its newest version
    carried_columns = [c for c in ("source_doi", "last_modified") if c in frame.columns]
    return (
        links_df.filter(pl.col("repo_identifier").is_not_null())
        .unique(subset=["article_id", "repo_identifier"], keep="first", maintain_order=True)
        .join(frame.select("article_id", *carried_columns), on="article_id", how="inner")
        .with_columns(("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"))
        .sort("article_id", "repo_identifier")
    )


def fill_source_dois(frame: pl.DataFrame, fetch_df: pl.DataFrame) -> pl.DataFrame:
    """Fill a missing source DOI with the DOI the paper gives for itself (read at fetch)."""
    return (
        frame.join(fetch_df.select("article_id", "paper_doi"), on="article_id", how="left")
        .with_columns(pl.coalesce("source_doi", "paper_doi").alias("source_doi"))
        .drop("paper_doi")
        .filter(pl.col("source_doi").is_not_null())
    )


def keep_latest_version(pairs: pl.DataFrame) -> pl.DataFrame:
    """Keep only the newest package of each (DOI, repository), dropping older versions.

    bioRxiv and medRxiv keep one package per version, and the DOI is only known after the XML is
    read, so every package is read and the older versions are dropped here. Other sources have
    no `last_modified` column and are returned as they are.
    """
    if "last_modified" not in pairs.columns:
        return pairs
    newest = (
        pairs.sort("last_modified", "article_id")
        .group_by("source_doi", "repo_identifier", maintain_order=True)
        .agg(pl.col("article_id").last().alias("_newest_article_id"))
    )
    return (
        pairs.join(newest, on=["source_doi", "repo_identifier"], how="left")
        .filter(pl.col("article_id") == pl.col("_newest_article_id"))
        .drop("_newest_article_id")
    )


def build_github_links_table(
    pairs: pl.DataFrame, published_doi_by_article: dict[str, str | None]
) -> pl.DataFrame:
    """Return the `paper_doi`, `alternate_dois`, `github_link` table for the pairs.

    A preprint and its published article have different DOIs, so a paper whose published DOI
    was found gets that as `paper_doi` and keeps the preprint DOI as an alternate. Otherwise
    the source's own DOI is the `paper_doi`. A (DOI, repository) pair appears once.
    """
    rows = []
    for pair in pairs.iter_rows(named=True):
        published_doi = documents.clean_doi(published_doi_by_article.get(pair["article_id"]))
        has_published_doi = published_doi is not None and published_doi != pair["source_doi"]
        rows.append(
            {
                "paper_doi": published_doi if has_published_doi else pair["source_doi"],
                "alternate_dois": [pair["source_doi"]] if has_published_doi else [],
                "github_link": pair["repo_url"],
            }
        )
    return pl.DataFrame(rows, schema=GITHUB_LINKS_SCHEMA).unique(
        subset=["paper_doi", "github_link"], keep="first", maintain_order=True
    )


###############################################################################
# Fetch and read every paper, a chunk at a time


def fetch_chunk(source: Source, chunk: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Read one chunk of a source's articles; return its tables, named as in `run_layout`.

    This is the task sent to Coiled workers. It returns dataframes so the client can write the
    chunk to disk the moment it arrives.
    """
    links_df, fetch_df, articles_with_links = extract_links(source, chunk)
    return {
        run_layout.LINKS: links_df,
        run_layout.ARTICLES_WITH_LINKS: articles_with_links,
        run_layout.FETCH: fetch_df,
    }


# The flow carries a Source, which Prefect's parameter validation cannot describe
@flow(log_prints=True, task_runner=TASK_RUNNER, validate_parameters=False)
def _fetch_chunks_flow(
    source: Source,
    folder: RunFolder,
    todo: dict[str, pl.DataFrame],
    use_coiled: bool,
    coiled_region: str,
    fetch_workers: int,
) -> int:
    """Read every chunk in `todo` and write it to the run folder; return how many failed."""
    # Sources that read from their own web servers get one worker, because their rate limits
    # only hold inside one process
    n_workers = fetch_workers if source.reads_from_s3 else 1
    fetch_task = _wrap_func_with_coiled_prefect_task(
        fetch_chunk,
        coiled_func_name=f"armm-fetch-{source.name}",
        coiled_kwargs=_get_small_cpu_api_cluster(
            concurrent_tasks=n_workers,
            threads_per_machine=CPU_THREADS_PER_MACHINE,
            use_coiled=use_coiled,
            # The S3 buckets are in us-east-1
            coiled_region=S3_COILED_REGION if source.reads_from_s3 else coiled_region,
        ),
        timeout_seconds=FETCH_TASK_TIMEOUT_SECONDS,
    )

    # Keep `n_workers` chunks running. Each result is written the moment its chunk finishes, so
    # a disconnect loses just the chunks still running. A chunk that raises is counted and left
    # unwritten, so the next run redoes it.
    waiting = iter(todo.items())
    running: dict[Any, str] = {}
    n_failed = 0
    while True:
        while len(running) < n_workers and (item := next(waiting, None)) is not None:
            name, chunk = item
            running[fetch_task.submit(source=source, chunk=chunk)] = name
        if not running:
            return n_failed
        for future in wait(list(running), timeout=POLL_SECONDS).done:
            name = running.pop(future)
            try:
                folder.write_chunk(run_layout.FETCH_STAGE_TABLES, name, future.result())
            except Exception as error:
                print(f"{name} failed, redone next run: {api_cache.error_text(error)}")
                n_failed += 1


def _read_or_build_frame(source: Source, folder: RunFolder, sample: int | None) -> pl.DataFrame:
    """Return the source's frame (one row per article or tar), saving it on the first run.

    Saved once so every rerun cuts the same chunks, whatever the source listing does later.
    """
    path = folder.path("frame", "frame")
    if path.exists():
        return pl.read_parquet(path)
    frame = source.list_articles(DATA_ROOT / source.data_folder / "cache").with_columns(
        pl.col("article_id").cast(pl.String)
    )
    if sample is not None:
        frame = frame.sample(n=min(sample, len(frame)), seed=SAMPLE_SEED, shuffle=True)
    folder.write_table("frame", "frame", frame)
    return frame


###############################################################################
# The driver every source module exposes


def extract_github_links(
    source: Source,
    output_path: Path | str,
    use_coiled: bool = False,
    sample: int | None = None,
    coiled_region: str = S3_COILED_REGION,
    fetch_workers: int = 64,
) -> None:
    """Write the GitHub links of a source's papers to a parquet at `output_path`.

    The parquet has one row per (paper, repository) with `paper_doi`, `alternate_dois` and
    `github_link` (see `build_github_links_table`). `sample` keeps only that many frame rows
    (a fixed random draw), for a pilot. Finished chunks of papers are saved in a folder beside
    the output (`<output name>-chunks`), so rerunning the same call after an interruption only
    redoes the unfinished chunks. That folder also keeps every raw link with its context.
    """
    output_path = Path(output_path)
    folder = RunFolder(output_path.parent / f"{output_path.stem}-chunks")
    n_removed = folder.remove_unfinished_files()
    print(
        f"{source.name}: removed {n_removed} unfinished files from an earlier interrupted run"
    )

    # Fetch and read every unfinished chunk of papers
    frame = _read_or_build_frame(source, folder, sample)
    chunks = run_layout.split_into_chunks(frame, source.chunk_size)
    finished = folder.finished_chunks(run_layout.FETCH_STAGE_TABLES)
    todo = {name: chunk for name, chunk in chunks.items() if name not in finished}
    print(f"{source.name}: {len(chunks) - len(todo)} of {len(chunks)} chunks already done")
    if todo:
        try:
            n_failed = _fetch_chunks_flow(
                source, folder, todo, use_coiled, coiled_region, fetch_workers
            )
        finally:
            _close_coiled_clusters()
        if n_failed:
            raise RuntimeError(
                f"{source.name}: {n_failed} fetch chunks failed; rerun the same command"
            )

    # Clean the links, keep the newest version of each paper and find published DOIs
    articles_with_links = folder.read_table(run_layout.ARTICLES_WITH_LINKS)
    if articles_with_links.is_empty():
        github_links = pl.DataFrame(schema=GITHUB_LINKS_SCHEMA)
    else:
        fetch_df = folder.read_table(run_layout.FETCH)
        articles = fill_source_dois(articles_with_links, fetch_df)
        pairs = keep_latest_version(
            build_pairs(articles, reclean_links(folder.read_table(run_layout.LINKS)))
        )
        published_doi_by_article: dict[str, str | None] = {}
        if source.published_dois is not None:
            responses: list[dict[str, Any]] = []
            published_doi_by_article = source.published_dois(
                lookup_rows(
                    articles.filter(pl.col("article_id").is_in(pairs["article_id"].implode())),
                    fetch_df,
                ),
                PUBLISHED_DOI_CACHE_DIR,
                responses,
            )
            folder.write_table(
                run_layout.API_RESPONSES,
                "published-dois",
                pl.DataFrame(responses, schema=RESPONSES_SCHEMA),
            )
        github_links = build_github_links_table(pairs, published_doi_by_article)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    github_links.write_parquet(output_path)
    print(f"{source.name}: wrote {len(github_links)} paper-repository rows to {output_path}")
