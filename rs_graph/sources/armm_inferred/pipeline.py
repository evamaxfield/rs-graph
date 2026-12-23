"""The one pipeline every armm_inferred source runs, and the `Source` type that plugs in.

A source answers only "what are the articles, and how do I get each one's text and links?" Every
other step is here: find links in the paper, clean them to `owner/repo`, dedupe, look up
Semantic Scholar, OpenAlex and GitHub, build the ARMM input text, and write parquet.

Stages, run by `run_sample.py`:
- `extract_links` (any machine): fetch and read each paper, write the links and fetch tables.
- `enrich` (the Mac, which holds the tokens and RS-Graph): steps 3-6, writing the pairs, the
  ARMM
  input texts and every API response.
- `finish` (the Mac): merge the ARMM scores into the results table.
"""

from __future__ import annotations

import functools
import itertools
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import requests
from tqdm import tqdm

from . import documents, links

if TYPE_CHECKING:
    from ... import types

###############################################################################

RS_GRAPH_HF_DATASET = "sci-soft-collections/rs-graph-v2-full"
ARMM_THRESHOLD = 0.9994
DEFAULT_SEED = 20261222
DATA_ROOT = Path("..")
OPEN_ALEX_MAX_THREADS = 4
MIN_GITHUB_TOKENS = 3
GITHUB_RETRIES = 3
GITHUB_RETRY_SECONDS = 60
SOURCE_NAMES = (
    "pmc",
    "arxiv",
    "biorxiv",
    "medrxiv",
    "europepmc",
    "psyarxiv",
    "socarxiv",
    "chemrxiv",
    "eartharxiv",
)

LINKS_SCHEMA: dict[str, Any] = {
    "article_id": pl.String,
    "raw_url": pl.String,
    "context": pl.String,
    "link_origin": pl.String,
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
}
RESPONSES_SCHEMA: dict[str, Any] = {
    "api": pl.String,
    "key": pl.String,
    "ok": pl.Boolean,
    "error": pl.String,
    "retrieved_at": pl.String,
    "response_json": pl.String,
}

PaperResult = tuple[dict[str, Any], documents.Paper | None, str | None]


@dataclass(frozen=True)
class Source:
    """One source: how to list its articles, fetch each one and read it to text and links.

    `article_url` is a format string over `article_id` and `source_doi`. `list_articles` returns
    the full-run frame (article_id, source_doi and the fetch keys). `fetch` returns the document
    bytes for a frame row (None when there are none) and `read` turns them into a Paper. `read`
    runs even without bytes, so a source can still return the links its platform records. A
    source that fetches in bulk (arXiv's tars) sets `iter_papers` instead.
    """

    name: str
    data_folder: str
    article_url: str
    list_articles: Callable[[Path], pl.DataFrame]
    fetch: Callable[[dict[str, Any], documents.Reader], bytes | None] | None = None
    read: Callable[[dict[str, Any], bytes | None], documents.Paper | None] | None = None
    text_scope: str = "full_text"
    workers: int = 16
    iter_papers: (
        Callable[[list[dict[str, Any]], documents.Reader, int], Iterator[PaperResult]] | None
    ) = None
    # Optional per-source published-DOI lookup, preferred over Semantic Scholar:
    # (frame rows, armm-inferred cache folder, response rows to append) -> {article_id: DOI}
    published_dois: (
        Callable[[list[dict[str, Any]], Path, list[dict[str, Any]]], dict[str, str | None]]
        | None
    ) = None

    def outputs_dir(self) -> Path:
        """Return the folder this source's round-3 files go in."""
        return DATA_ROOT / self.data_folder / "outputs" / "armm-inferred"

    def cache_dir(self) -> Path:
        """Return the folder this source's API caches go in."""
        return DATA_ROOT / self.data_folder / "cache" / "armm-inferred"

    def path(self, kind: str) -> Path:
        """Return the parquet path for one of this source's tables."""
        return self.outputs_dir() / f"{self.name}-{kind}.parquet"


###############################################################################
# Steps 1-3: fetch and read each paper, find links, clean and dedupe


def _norm(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower()).rstrip("/")


def _read_one(source: Source, row: dict[str, Any], reader: documents.Reader) -> PaperResult:
    assert source.fetch is not None and source.read is not None
    data: bytes | None = None
    error: str | None = None
    try:
        data = source.fetch(row, reader)
        if data is None:
            error = "fetch_failed"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    try:
        paper = source.read(row, data)
    except Exception as e:
        paper, error = None, f"{type(e).__name__}: {e}"[:300]
    if paper is None and error is None:
        error = "unreadable"
    return row, paper, error


def iter_papers(
    source: Source, rows: list[dict[str, Any]], reader: documents.Reader, workers: int
) -> Iterator[PaperResult]:
    """Yield (row, paper, error) for every frame row, fetching with the source's workers."""
    if source.iter_papers is not None:
        yield from source.iter_papers(rows, reader, workers)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from tqdm(
            executor.map(lambda row: _read_one(source, row, reader), rows),
            total=len(rows),
            desc=f"Fetching {source.name}",
            mininterval=30,
        )


def paper_link_rows(article_id: str, paper: documents.Paper) -> list[dict[str, Any]]:
    """Find every GitHub link in a paper and clean each to owner/repo, recording why not."""
    found: list[tuple[str, str, str]] = [
        (url, context, "text") for url, context in links.find_with_context(paper.text)
    ]
    text_keys = {_norm(url) for url, _, _ in found}
    hyperlinks = [
        (urls[0], context, "hyperlink")
        for target, context in paper.hrefs
        if (urls := links.find_github_urls(target)) and _norm(urls[0]) not in text_keys
    ]
    # A link in the text cut short by a line break is dropped when a hyperlink has it in full
    hyperlink_keys = {_norm(url) for url, _, _ in hyperlinks}
    found = [
        item
        for item in found
        if not any(k != _norm(item[0]) and k.startswith(_norm(item[0])) for k in hyperlink_keys)
    ]
    found += hyperlinks
    for target, context in paper.platform_links:
        found.extend(
            (url, context, "platform_metadata") for url in links.find_github_urls(target)
        )

    rows: list[dict[str, Any]] = []
    for url, context, origin in found:
        owner, repo, status = links.clean_link(url)
        rows.append(
            {
                "article_id": article_id,
                "raw_url": url,
                "context": context,
                "link_origin": origin,
                "repo_owner": owner,
                "repo_name": repo,
                "repo_identifier": f"{owner}/{repo}" if owner and repo else None,
                "clean_status": status,
            }
        )
    return rows


def reclean_links(links_df: pl.DataFrame) -> pl.DataFrame:
    """Recompute the cleaned owner, repo and status from each raw URL."""
    cleaned = [links.clean_link(url) for url in links_df["raw_url"].to_list()]
    owners = [c[0] for c in cleaned]
    names = [c[1] for c in cleaned]
    return links_df.with_columns(
        pl.Series("repo_owner", owners, dtype=pl.String),
        pl.Series("repo_name", names, dtype=pl.String),
        pl.Series(
            "repo_identifier",
            [f"{o}/{n}" if o and n else None for o, n in zip(owners, names, strict=True)],
            dtype=pl.String,
        ),
        pl.Series("clean_status", [c[2] for c in cleaned], dtype=pl.String),
    )


def extract_links(
    source: Source, frame: pl.DataFrame, reader: documents.Reader, workers: int | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fetch and read every framed article; return the links table and the fetch table."""
    link_rows: list[dict[str, Any]] = []
    fetch_rows: list[dict[str, Any]] = []
    for row, paper, error in iter_papers(
        source, frame.to_dicts(), reader, workers or source.workers
    ):
        article_id = str(row["article_id"])
        rows = paper_link_rows(article_id, paper) if paper is not None else []
        link_rows.extend(rows)
        fetch_rows.append(
            {
                "article_id": article_id,
                "fetch_ok": error is None,
                "error": error,
                "paper_doi": paper.doi if paper is not None else None,
                "n_chars": len(paper.text) if paper is not None else None,
                "n_links": len(rows),
            }
        )
    return (
        pl.DataFrame(link_rows, schema=LINKS_SCHEMA),
        pl.DataFrame(fetch_rows, schema=FETCH_SCHEMA),
    )


def build_pairs(source: Source, frame: pl.DataFrame, links_df: pl.DataFrame) -> pl.DataFrame:
    """Return one row per (article, cleaned repository), holding every raw link behind it."""
    pairs = (
        links_df.filter(pl.col("clean_status") == "ok")
        .sort("article_id", "repo_identifier", maintain_order=True)
        .group_by("article_id", "repo_identifier", maintain_order=True)
        .agg(
            pl.col("repo_owner").first(),
            pl.col("repo_name").first(),
            pl.col("raw_url").unique(maintain_order=True).alias("raw_urls"),
            pl.col("context").unique(maintain_order=True).alias("contexts"),
            pl.len().alias("n_mentions"),
            pl.when((pl.col("link_origin") != "platform_metadata").any())
            .then(pl.lit("paper"))
            .otherwise(pl.lit("platform_metadata"))
            .alias("link_origin"),
        )
    )
    return (
        pairs.join(frame.select("article_id", "source_doi"), on="article_id", how="inner")
        .with_columns(
            pl.lit(source.name).alias("source"),
            pl.lit(source.text_scope).alias("text_scope"),
            pl.struct("article_id", "source_doi")
            .map_elements(
                lambda a: source.article_url.format(
                    article_id=a["article_id"], source_doi=a["source_doi"]
                ),
                return_dtype=pl.String,
            )
            .alias("article_url"),
            ("https://github.com/" + pl.col("repo_identifier")).alias("repo_url"),
        )
        .sort("article_id", "repo_identifier")
    )


###############################################################################
# Step 4: Semantic Scholar, and the RS-Graph check


def _response_row(
    api: str, key: str, ok: bool, error: str | None, retrieved_at: str, response: Any
) -> dict[str, Any]:
    return {
        "api": api,
        "key": key,
        "ok": ok,
        "error": error,
        "retrieved_at": retrieved_at,
        "response_json": json.dumps(response) if response is not None else None,
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _cached_json(path: Path) -> tuple[Any, str] | None:
    if not path.exists():
        return None
    retrieved = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    return json.loads(path.read_text()), retrieved


def semantic_scholar_external_ids(
    dois: list[str], cache_dir: Path, api_key: str | None, responses: list[dict[str, Any]]
) -> dict[str, dict[str, Any] | None]:
    """Return Semantic Scholar's externalIds per DOI (None when not found), cached on disk.

    A batch that fails is left out of the result, so its DOIs read as failed, not missing.
    """
    from ...bin.alternate_doi_discovery import _doi_to_ss_id
    from ...enrichment import article

    folder = cache_dir / "semantic_scholar"
    found: dict[str, dict[str, Any] | None] = {}
    todo: list[str] = []
    for doi in dois:
        cached = _cached_json(folder / f"{documents.safe_name(doi)}.json")
        if cached is None:
            todo.append(doi)
            continue
        found[doi] = cached[0]
        ok = cached[0] is not None
        responses.append(
            _response_row(
                "semantic_scholar", doi, ok, None if ok else "not_found", cached[1], cached[0]
            )
        )
    for start in range(0, len(todo), article.SEMANTIC_SCHOLAR_BATCH_SIZE):
        chunk = todo[start : start + article.SEMANTIC_SCHOLAR_BATCH_SIZE]
        try:
            papers = article.get_semantic_scholar_papers_batch(
                [_doi_to_ss_id(doi) for doi in chunk], api_key, raise_on_error=True
            )
        except Exception as e:
            responses.extend(
                _response_row("semantic_scholar", doi, False, str(e)[:300], _now(), None)
                for doi in chunk
            )
            continue
        for doi, external_ids in zip(chunk, papers, strict=True):
            found[doi] = external_ids
            documents.write_atomic(
                folder / f"{documents.safe_name(doi)}.json", json.dumps(external_ids).encode()
            )
            ok = external_ids is not None
            responses.append(
                _response_row(
                    "semantic_scholar",
                    doi,
                    ok,
                    None if ok else "not_found",
                    _now(),
                    external_ids,
                )
            )
    return found


def add_dois(
    pairs: pl.DataFrame,
    external_ids: dict[str, dict[str, Any] | None],
    published: dict[str, str | None] | None = None,
) -> pl.DataFrame:
    """Add primary_doi, alternate_doi and where the primary DOI came from.

    The primary DOI is the source's own published-DOI lookup when it finds a different DOI,
    else Semantic Scholar's DOI, else the source DOI. The alternate is the source DOI.
    """
    published = published or {}
    rows = []
    for article_id, source_doi in pairs.select("article_id", "source_doi").unique().iter_rows():
        ids = external_ids.get(source_doi)
        semantic = documents.clean_doi(ids.get("DOI")) if ids else None
        lookup = documents.clean_doi(published.get(article_id))
        if lookup and lookup != source_doi:
            primary, origin = lookup, "source_lookup"
        elif semantic and semantic != source_doi:
            primary, origin = semantic, "semantic_scholar"
        else:
            primary, origin = source_doi, "source_doi"
        rows.append(
            {
                "article_id": article_id,
                "source_doi": source_doi,
                "primary_doi": primary,
                "alternate_doi": source_doi if primary != source_doi else None,
                "doi_source": origin,
                "published_doi": lookup,
                "published_doi_lookup_ok": article_id in published,
                "semantic_scholar_doi": semantic,
                "semantic_scholar_ok": source_doi in external_ids,
                "semantic_scholar_found": ids is not None,
            }
        )
    schema = {
        "article_id": pl.String,
        "source_doi": pl.String,
        "primary_doi": pl.String,
        "alternate_doi": pl.String,
        "doi_source": pl.String,
        "published_doi": pl.String,
        "published_doi_lookup_ok": pl.Boolean,
        "semantic_scholar_doi": pl.String,
        "semantic_scholar_ok": pl.Boolean,
        "semantic_scholar_found": pl.Boolean,
    }
    return pairs.join(
        pl.DataFrame(rows, schema=schema), on=["article_id", "source_doi"], how="left"
    )


@functools.cache
def load_rs_graph_table(table: str) -> pl.DataFrame:
    """Return one RS-Graph table from Hugging Face (cached on disk after the first download)."""
    from datasets import Dataset, load_dataset

    dataset = load_dataset(RS_GRAPH_HF_DATASET, table, split="train")
    assert isinstance(dataset, Dataset)
    return pl.DataFrame(dataset.data.table)


def _normalized_doi(doi: pl.Expr) -> pl.Expr:
    return (
        doi.str.strip_chars().str.to_lowercase().str.replace(documents.DOI_PREFIX_PATTERN, "")
    )


def flag_in_rs_graph(pairs: pl.DataFrame) -> pl.DataFrame:
    """Add `in_rs_graph`: the repository is linked to a document with the pair's primary,
    alternate or Semantic Scholar DOI, in the document or document_alternate_doi tables.
    """
    documents_table = load_rs_graph_table("document").select(
        pl.col("id").alias("document_id"), "doi"
    )
    alternates = load_rs_graph_table("document_alternate_doi").select("document_id", "doi")
    repositories = load_rs_graph_table("repository").select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links_table = load_rs_graph_table("document_repository_link").select(
        "document_id", "repository_id"
    )
    existing = (
        links_table.join(pl.concat([documents_table, alternates]), on="document_id")
        .join(repositories, on="repository_id")
        .select(_normalized_doi(pl.col("doi")).alias("_doi"), "repo_identifier")
        .unique()
        .with_columns(pl.lit(True).alias("_hit"))
    )
    flagged = pairs
    doi_columns = [
        c
        for c in ("primary_doi", "alternate_doi", "semantic_scholar_doi")
        if c in pairs.columns
    ]
    for doi_column in doi_columns:
        flagged = (
            flagged.with_columns(_normalized_doi(pl.col(doi_column)).alias("_doi"))
            .join(existing, on=["_doi", "repo_identifier"], how="left")
            .rename({"_hit": f"_hit_{doi_column}"})
            .drop("_doi")
        )
    hit_columns = [f"_hit_{c}" for c in doi_columns]
    return flagged.with_columns(
        pl.any_horizontal(*[pl.col(c).fill_null(False) for c in hit_columns]).alias(
            "in_rs_graph"
        )
    ).drop(hit_columns)


###############################################################################
# Step 6: OpenAlex and GitHub, with every response kept


def fetch_openalex_works(
    dois: list[str],
    tokens_file: str,
    cache_dir: Path,
    responses: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Fetch the raw OpenAlex work per DOI (threaded, cached on success); failures not kept."""
    from ...bin import pipeline_utils
    from ...enrichment import article

    tokens = pipeline_utils._load_open_alex_tokens(tokens_file)
    token_cycle = itertools.cycle(tokens)
    lock = threading.Lock()
    folder = cache_dir / "openalex_work"

    def _one(doi: str) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
        cached = _cached_json(folder / f"{documents.safe_name(doi)}.json")
        if cached is not None:
            return (
                doi,
                cached[0],
                _response_row("openalex_work", doi, True, None, cached[1], None),
            )
        with lock:
            token = next(token_cycle)
        try:
            work = dict(article.get_open_alex_work_from_doi(open_alex_token=token, doi=doi))
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
            return doi, None, _response_row("openalex_work", doi, False, error, _now(), None)
        documents.write_atomic(
            folder / f"{documents.safe_name(doi)}.json", json.dumps(work).encode()
        )
        return doi, work, _response_row("openalex_work", doi, True, None, _now(), None)

    with ThreadPoolExecutor(max_workers=OPEN_ALEX_MAX_THREADS) as executor:
        results = list(
            tqdm(
                executor.map(_one, dois), total=len(dois), desc="OpenAlex works", mininterval=30
            )
        )
    works: dict[str, dict[str, Any]] = {}
    for doi, work, response in results:
        if work is not None:
            works[doi] = work
            # Cached works are stored whole, so the response row carries them too
            response["response_json"] = json.dumps(work)
        responses.append(response)
    return works


def _github_to_json(models: types.GitHubResultModels) -> dict[str, Any]:
    readme = models.repository_readme_model
    return {
        "repository": models.repository_model.model_dump(mode="json"),
        "readme": readme.model_dump(mode="json") if readme is not None else None,
    }


def _github_from_json(data: dict[str, Any]) -> types.GitHubResultModels:
    from ... import types
    from ...db import models as db_models

    readme = data.get("readme")
    return types.GitHubResultModels(
        code_host_model=db_models.CodeHost(name="github"),
        repository_model=db_models.Repository.model_validate(data["repository"]),
        repository_readme_model=(
            db_models.RepositoryReadme.model_validate(readme) if readme else None
        ),
        repository_language_models=None,
        repository_contributor_details=None,
        repository_file_models=None,
    )


def working_github_tokens(tokens_file: str) -> list[str]:
    """Return the tokens GitHub accepts; stop when fewer than three work."""
    from gh_tokens_loader import load_gh_tokens

    candidates = sorted(load_gh_tokens(tokens_file))
    good = []
    for token in candidates:
        response = requests.get(
            "https://api.github.com/rate_limit",
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        )
        if response.status_code != 401:
            good.append(token)
    print(f"GitHub tokens: {len(good)} working of {len(candidates)} not expired")
    if len(good) < MIN_GITHUB_TOKENS:
        raise RuntimeError(
            "Fewer than three GitHub tokens work: renew them in .github-tokens.yml"
        )
    return good


def fetch_repos(
    repo_identifiers: list[str],
    source_name: str,
    tokens_file: str,
    cache_dir: Path,
    legacy_cache_dir: Path,
    responses: list[dict[str, Any]],
) -> dict[str, types.GitHubResultModels]:
    """Fetch GitHub repository data per "owner/repo": cache, then old pickles, then the API.

    Only successful results are cached; a failure is recorded in the responses and retried on
    the next run.
    """
    import pickle

    from ... import types
    from ...enrichment import github

    tokens = working_github_tokens(tokens_file)
    token_cycle = itertools.cycle(tokens)
    lock = threading.Lock()
    folder = cache_dir / "github_repo"

    def _one(
        identifier: str,
    ) -> tuple[str, types.GitHubResultModels | None, dict[str, Any]]:
        name = documents.safe_name(identifier)
        cached = _cached_json(folder / f"{name}.json")
        if cached is not None:
            models = _github_from_json(cached[0])
            return (
                identifier,
                models,
                _response_row("github_repo", identifier, True, None, cached[1], cached[0]),
            )
        legacy = legacy_cache_dir / f"{name}.pkl"
        if legacy.exists():
            with open(legacy, "rb") as f:
                old = pickle.load(f)
            if not isinstance(old, types.ErrorResult):
                payload = _github_to_json(old)
                documents.write_atomic(folder / f"{name}.json", json.dumps(payload).encode())
                return (
                    identifier,
                    old,
                    _response_row("github_repo", identifier, True, None, _now(), payload),
                )
        owner, repo = identifier.split("/", 1)
        result: types.GitHubResultModels | types.ErrorResult | None = None
        for _ in range(GITHUB_RETRIES):
            with lock:
                token = next(token_cycle)
            result = github.process_github_repo(
                source=source_name,
                repo_parts=types.RepoParts(host="github", owner=owner, name=repo),
                github_api_key=token,
                fetch_repo_data=True,
                fetch_repo_languages=False,
                fetch_repo_readme=True,
                fetch_repo_contributors=False,
                fetch_repo_commits_count=True,
                fetch_repo_files=False,
            )
            limited = isinstance(result, types.ErrorResult) and re.search(
                r"rate limit|403|429", result.error, re.IGNORECASE
            )
            if not limited:
                break
            time.sleep(GITHUB_RETRY_SECONDS)
        if isinstance(result, types.ErrorResult) or result is None:
            error = result.error if result is not None else "no result"
            return (
                identifier,
                None,
                _response_row("github_repo", identifier, False, error[:300], _now(), None),
            )
        payload = _github_to_json(result)
        documents.write_atomic(folder / f"{name}.json", json.dumps(payload).encode())
        return (
            identifier,
            result,
            _response_row("github_repo", identifier, True, None, _now(), payload),
        )

    with ThreadPoolExecutor(max_workers=len(tokens)) as executor:
        results = list(
            tqdm(
                executor.map(_one, repo_identifiers),
                total=len(repo_identifiers),
                desc="GitHub repos",
                mininterval=30,
            )
        )
    repos: dict[str, types.GitHubResultModels] = {}
    for identifier, models, response in results:
        if models is not None:
            repos[identifier] = models
        responses.append(response)
    return repos


###############################################################################
# Step 7 (input side): ARMM text


def armm_input_text(
    article_models: types.OpenAlexResultModels, github_models: types.GitHubResultModels
) -> str:
    """Return the string the optimized ARMM reads for one article-repository pair."""
    from sci_soft_models import binary_article_repo_em
    from sci_soft_models.binary_article_repo_em import main as armm_main

    doc = article_models.document_model
    repo = github_models.repository_model
    readme = github_models.repository_readme_model
    return armm_main._prepare_input(
        article_details=binary_article_repo_em.ArticleDetails(
            title=doc.title,
            doi=doc.doi,
            publication_date=doc.publication_date,
            abstract_content=article_models.document_abstract_model.content,
        ),
        repository_details=binary_article_repo_em.RepositoryDetails(
            owner=repo.owner,
            name=repo.name,
            description=repo.description,
            primary_language=repo.primary_language,
            is_fork=repo.is_fork,
            creation_datetime=repo.creation_datetime,
            last_pushed_datetime=repo.last_pushed_datetime,
            stargazers_count=repo.stargazers_count,
            forks_count=repo.forks_count,
            open_issues_count=repo.open_issues_count,
            commits_count=repo.commits_count,
            size_kb=repo.size_kb,
            topics=repo.topics.split(";") if repo.topics else [],
            readme_content=readme.content if readme else None,
        ),
        model_choice="optimized",
    )


def pair_id(article_id: str, repo_identifier: str) -> str:
    """Return the key that joins a pair to its ARMM input and score."""
    return f"{article_id}|{repo_identifier}"


###############################################################################
# Stages


def _update_summary(source: Source, **counts: Any) -> None:
    path = source.outputs_dir() / f"{source.name}-summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary.update(counts)
    path.write_text(json.dumps(summary, indent=1))


def lookup_published_dois(
    source: Source, frame: pl.DataFrame, pairs: pl.DataFrame, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Run the source's published-DOI hook over the articles that have pairs."""
    if source.published_dois is None:
        return {}
    wanted = set(pairs["article_id"].to_list())
    rows = [r for r in frame.to_dicts() if r["article_id"] in wanted]
    return source.published_dois(rows, source.cache_dir(), responses)


def enrich(
    source: Source,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    semantic_scholar_api_key: str | None = None,
) -> pl.DataFrame:
    """Run steps 3-6 and the ARMM input text; write the pairs and every API response."""
    from ... import types
    from ...enrichment import article

    frame = pl.read_parquet(source.path("frame"))
    links_df = reclean_links(pl.read_parquet(source.path("links")))
    links_df.write_parquet(source.path("links"))
    fetch_df = pl.read_parquet(source.path("fetch"))

    # A paper's own DOI fills a missing source DOI
    frame = (
        frame.join(fetch_df.select("article_id", "paper_doi"), on="article_id", how="left")
        .with_columns(pl.coalesce("source_doi", "paper_doi").alias("source_doi"))
        .drop("paper_doi")
    )
    pairs = build_pairs(source, frame.filter(pl.col("source_doi").is_not_null()), links_df)
    print(f"{source.name}: {len(pairs)} pairs over {pairs['article_id'].n_unique()} articles")

    responses: list[dict[str, Any]] = []
    external_ids = semantic_scholar_external_ids(
        sorted(pairs["source_doi"].unique().to_list()),
        source.cache_dir(),
        semantic_scholar_api_key,
        responses,
    )
    published = lookup_published_dois(source, frame, pairs, responses)
    pairs = flag_in_rs_graph(add_dois(pairs, external_ids, published))
    todo = pairs.filter(~pl.col("in_rs_graph") & pl.col("semantic_scholar_ok"))

    dois = sorted(
        {d for d in [*todo["primary_doi"].to_list(), *todo["alternate_doi"].to_list()] if d}
    )
    works = fetch_openalex_works(dois, open_alex_tokens_file, source.cache_dir(), responses)
    repos = fetch_repos(
        sorted(todo["repo_identifier"].unique().to_list()),
        source.name,
        github_tokens_file,
        source.cache_dir(),
        DATA_ROOT / source.data_folder / "cache" / "repos",
        responses,
    )

    open_alex_token = "unused"
    rows: list[dict[str, Any]] = []
    armm_rows: list[dict[str, str]] = []
    for row in pairs.to_dicts():
        out: dict[str, Any] = {
            **row,
            "openalex_doi_used": None,
            "openalex_ok": False,
            "github_ok": False,
            "title": None,
            "publication_year": None,
            "armm_input_text": None,
            "error": None,
        }
        if row["in_rs_graph"]:
            out["status"] = "already_in_rs_graph"
        elif not row["semantic_scholar_ok"]:
            out["status"] = "semantic_scholar_failed"
        else:
            doi_used = next(
                (d for d in (row["primary_doi"], row["alternate_doi"]) if d in works), None
            )
            repo = repos.get(row["repo_identifier"])
            out["github_ok"] = repo is not None
            models = None
            if doi_used is not None:
                import pyalex

                models = article.process_article(
                    paper_doi=doi_used,
                    source=source.name,
                    open_alex_token=open_alex_token,
                    semantic_scholar_api_key="",
                    fetch_author_details=False,
                    fetch_grant_details=False,
                    existing_pyalex_work=pyalex.Work(works[doi_used]),
                    skip_semantic_scholar=True,
                )
                if isinstance(models, types.ErrorResult):
                    out["error"] = models.error[:300]
                    models = None
            out["openalex_ok"] = models is not None
            out["openalex_doi_used"] = doi_used if models is not None else None
            if models is None:
                out["status"] = "openalex_failed"
            elif repo is None:
                out["status"] = "github_failed"
            else:
                doc = models.document_model
                out["title"] = doc.title
                out["publication_year"] = (
                    doc.publication_date.year if doc.publication_date else None
                )
                out["armm_input_text"] = armm_input_text(models, repo)
                out["status"] = "pending_score"
                armm_rows.append(
                    {
                        "pair_id": pair_id(row["article_id"], row["repo_identifier"]),
                        "text": out["armm_input_text"],
                    }
                )
        rows.append(out)

    enriched = pl.DataFrame(rows, infer_schema_length=None)
    out_dir = source.outputs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched.write_parquet(source.path("enriched"))
    pl.DataFrame(armm_rows, schema={"pair_id": pl.String, "text": pl.String}).write_parquet(
        source.path("armm-inputs")
    )
    pl.DataFrame(responses, schema=RESPONSES_SCHEMA).write_parquet(source.path("api-responses"))
    _update_summary(
        source,
        pairs=len(pairs),
        articles_with_pairs=pairs["article_id"].n_unique(),
        in_rs_graph=int(pairs["in_rs_graph"].sum()),
        to_score=len(armm_rows),
    )
    print(enriched["status"].value_counts().sort("status"))
    return enriched


def finish(
    source: Source, enriched_kind: str = "enriched", results_kind: str = "results"
) -> pl.DataFrame:
    """Merge the ARMM scores into the enriched pairs and write the results table."""
    from sci_soft_models import binary_article_repo_em

    enriched = pl.read_parquet(source.path(enriched_kind))
    scores = pl.read_parquet(source.path("armm-scores")).select(
        "pair_id", pl.col("label").alias("armm_label"), pl.col("score")
    )
    assert scores["armm_label"].is_in(["match", "no-match"]).all()
    details = binary_article_repo_em.get_model_details("optimized")
    results = (
        enriched.with_columns(
            pl.struct("article_id", "repo_identifier")
            .map_elements(
                lambda p: pair_id(p["article_id"], p["repo_identifier"]), return_dtype=pl.String
            )
            .alias("pair_id")
        )
        .join(scores, on="pair_id", how="left")
        .with_columns(
            pl.when(pl.col("armm_label") == "match")
            .then(pl.col("score"))
            .alias("armm_confidence"),
            pl.lit(details.name).alias("armm_model_name"),
            pl.lit(details.version).alias("armm_model_version"),
            pl.when(pl.col("status") == "pending_score")
            .then(
                pl.when(pl.col("armm_label").is_not_null())
                .then(pl.lit("scored"))
                .otherwise(pl.lit("scoring_failed"))
            )
            .otherwise(pl.col("status"))
            .alias("status"),
        )
        .with_columns(
            ((pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD))
            .fill_null(False)
            .alias("pass_09994")
        )
        .select(
            "source",
            "article_id",
            "source_doi",
            "primary_doi",
            "alternate_doi",
            *[
                c
                for c in ("doi_source", "published_doi", "semantic_scholar_doi")
                if c in enriched.columns
            ],
            "article_url",
            "text_scope",
            "repo_owner",
            "repo_name",
            "repo_identifier",
            "repo_url",
            "raw_urls",
            "contexts",
            "n_mentions",
            "link_origin",
            "in_rs_graph",
            "openalex_doi_used",
            "openalex_ok",
            "github_ok",
            "status",
            "error",
            "title",
            "publication_year",
            "armm_input_text",
            "armm_label",
            "armm_confidence",
            "armm_model_name",
            "armm_model_version",
            "pass_09994",
        )
    )
    results.write_parquet(source.path(results_kind))
    if results_kind != "results":
        return results
    _update_summary(
        source,
        scored=int((results["status"] == "scored").sum()),
        matched=int((results["armm_label"] == "match").sum()),
        pass_09994=int(results["pass_09994"].sum()),
    )
    return results


###############################################################################
# Follow-up: per-source published DOIs applied to the existing round-3 enriched pairs

FOLLOW_UP = "published-doi"


def apply_published_dois(
    source: Source, semantic_scholar_api_key: str | None = None
) -> pl.DataFrame:
    """Re-resolve DOIs with the source's lookup, redo the RS-Graph check, write new files.

    Reads the round-3 enriched table and writes `enriched-published-doi` and
    `api-responses-published-doi` beside it; no paper is fetched and nothing is rescored.
    """
    enriched = pl.read_parquet(source.path("enriched"))
    frame = pl.read_parquet(source.path("frame"))
    frame = frame.join(
        enriched.select("article_id", "source_doi").unique("article_id"),
        on="article_id",
        how="left",
        suffix="_pairs",
    ).with_columns(pl.coalesce("source_doi_pairs", "source_doi").alias("source_doi"))
    pairs = enriched.drop(
        [
            c
            for c in (
                "primary_doi",
                "alternate_doi",
                "in_rs_graph",
                "doi_source",
                "published_doi",
                "published_doi_lookup_ok",
                "semantic_scholar_doi",
                "semantic_scholar_ok",
                "semantic_scholar_found",
            )
            if c in enriched.columns
        ]
    )
    responses: list[dict[str, Any]] = []
    external_ids = semantic_scholar_external_ids(
        sorted(pairs["source_doi"].unique().to_list()),
        source.cache_dir(),
        semantic_scholar_api_key,
        [],
    )
    published = lookup_published_dois(source, frame, pairs, responses)
    new = flag_in_rs_graph(add_dois(pairs, external_ids, published))
    old_flags = enriched.select("article_id", "repo_identifier", "in_rs_graph", "status")
    new = new.join(
        old_flags.rename({"in_rs_graph": "in_rs_graph_round3", "status": "status_round3"}),
        on=["article_id", "repo_identifier"],
        how="left",
    ).with_columns(
        pl.when(pl.col("in_rs_graph"))
        .then(pl.lit("already_in_rs_graph"))
        .when(pl.col("status_round3") == "already_in_rs_graph")
        .then(pl.lit("not_scored_after_doi_change"))
        .otherwise(pl.col("status_round3"))
        .alias("status")
    )
    new = new.drop("status_round3")
    new.write_parquet(source.path(f"enriched-{FOLLOW_UP}"))
    pl.DataFrame(responses, schema=RESPONSES_SCHEMA).write_parquet(
        source.path(f"api-responses-{FOLLOW_UP}")
    )
    return new
