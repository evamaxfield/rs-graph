"""Steps 3-6, on the Mac: clean and dedupe links into pairs, resolve each article's DOIs, drop
pairs already in RS-Graph, fetch OpenAlex and GitHub data, build the ARMM input text, and later
merge the ARMM scores back.

These steps call rate-limited APIs with your tokens, so they run in one process on the Mac, one
chunk at a time, and every answer is cached on disk (see `api_cache.py`). Every step is a
function on dataframes:
- `enrich_tables`: steps 3-6 on one chunk's frame, link and fetch tables;
- `merge_scores`: after scoring, join the ARMM scores to the pairs; mark those over the cutoff.
"""

from __future__ import annotations

import functools
import itertools
import pickle
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import backoff
import polars as pl
import pyalex
import requests
from datasets import Dataset, load_dataset
from gh_tokens_loader import load_gh_tokens
from sci_soft_models import binary_article_repo_em
from sci_soft_models.binary_article_repo_em import main as armm_main
from tqdm import tqdm

from ... import types
from ...bin import pipeline_utils
from ...db import models as db_models
from ...enrichment import article, entity_matching, github
from ...utils import code_host_parsing
from ...utils.github_token_names import github_token_name, remember_github_token_names
from ...utils.identifier_normalization import normalize_doi_col
from . import api_cache, documents, extract, http_fetch
from .extract import DATA_ROOT, RESPONSES_SCHEMA, Source

###############################################################################

RS_GRAPH_HF_DATASET = "sci-soft-collections/rs-graph-v2-full"
# The confidence a pair needs for the paper's cutoff
ARMM_THRESHOLD = 0.9994
OPEN_ALEX_THREADS = 16
GITHUB_ATTEMPTS = 3
GITHUB_RETRY_SECONDS = 60
# One cache for every source and run, so a repository linked from two sources is fetched once
DEFAULT_CACHE_DIR = DATA_ROOT / "rs-graph-armm-inferred-cache"
# Fewer working GitHub tokens than this stops the run: the lookups would take too long
MIN_GITHUB_TOKENS = 3
GITHUB_RATE_LIMIT_URL = "https://api.github.com/rate_limit"
# GitHub allows 5,000 requests an hour per token and a repository costs about three requests
# (the repository, its README and its commit count); stay a little under, as other work may
# share a token
GITHUB_REQUESTS_PER_TOKEN_HOUR = 5000
GITHUB_REQUESTS_PER_REPOSITORY = 3
GITHUB_QUOTA_SHARE = 0.9
# `article_id|repo_identifier` joins a pair to its ARMM input and score
PAIR_ID_SEPARATOR = "|"
# GitHub errors that mean "this repository has no data" for good, as opposed to a rate limit,
# a server error or a timeout, which may pass: a missing repo (404) or one blocked for law (451)
DEFINITE_GITHUB_ERROR = re.compile(r"\b404\b|\b451\b|not found|legal reasons", re.IGNORECASE)


@dataclass
class EnrichSettings:
    """Everything `enrich_tables` needs besides the tables: keys, caches and retry choices."""

    github_tokens_file: str = pipeline_utils.DEFAULT_GITHUB_TOKENS_FILE
    open_alex_tokens_file: str = pipeline_utils.DEFAULT_OPEN_ALEX_TOKENS_FILE
    semantic_scholar_api_key: str | None = None
    # Folder for the Semantic Scholar, OpenAlex, GitHub and published-DOI caches
    cache_dir: Path = DEFAULT_CACHE_DIR
    # Per-repository pickles that earlier, pre-standardized runs saved, reused to save API calls
    legacy_repo_cache_dir: Path | None = None
    # Ask again about keys the API said (definitely) have no answer
    retry_negative: bool = False
    # Which pairs RS-Graph already holds; loaded from Hugging Face when None
    rs_graph_check: pl.DataFrame | None = None
    responses: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EnrichResult:
    """What one `enrich_tables` call produced."""

    # One row per pair, with its `status`
    pairs: pl.DataFrame
    # One row (pair_id, text) per pair that is ready to be scored
    armm_inputs: pl.DataFrame
    # Every API call made or read from the cache
    responses: pl.DataFrame


###############################################################################
# Step 3: clean and dedupe links


def clean_github_link(url: str) -> tuple[str | None, str | None, str]:
    """Return (owner, repo, status) for a raw link; status is "ok" or why it was rejected.

    The reasons come from `code_host_parsing.CodeHostParseError`: `owner_only`, `reserved_path`,
    `subdomain`, `invalid_name`, `not_github`, `not_code_host` and `invalid_url`.
    """
    try:
        owner, repo = code_host_parsing.clean_github_url(url)
    except code_host_parsing.CodeHostParseError as error:
        return None, None, error.reason
    return owner, repo, "ok"


def reclean_links(links_df: pl.DataFrame) -> pl.DataFrame:
    """Recompute the cleaned owner, repo and status from each raw URL.

    The fetch servers only find raw URLs, so this fills the cleaned columns here.
    """
    cleaned = [clean_github_link(url) for url in links_df["raw_url"].to_list()]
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
            # A pair counts as "paper" when any of its links is in the paper itself
            pl.when((pl.col("link_origin") != "platform_metadata").any())
            .then(pl.lit("paper"))
            .otherwise(pl.lit("platform_metadata"))
            .alias("link_origin"),
        )
    )
    # `last_modified` (bioRxiv, medRxiv) says which package of a DOI is its newest version
    carried_columns = [c for c in ("source_doi", "last_modified") if c in frame.columns]
    return (
        pairs.join(frame.select("article_id", *carried_columns), on="article_id", how="inner")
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


def fill_source_dois(frame: pl.DataFrame, fetch_df: pl.DataFrame) -> pl.DataFrame:
    """Fill a missing source DOI with the DOI the paper gives for itself (read at fetch)."""
    return (
        frame.join(fetch_df.select("article_id", "paper_doi"), on="article_id", how="left")
        .with_columns(pl.coalesce("source_doi", "paper_doi").alias("source_doi"))
        .drop("paper_doi")
        .filter(pl.col("source_doi").is_not_null())
    )


###############################################################################
# Step 4: Semantic Scholar and the published DOI


def semantic_scholar_external_ids(
    dois: list[str], cache_dir: Path, api_key: str | None, responses: list[dict[str, Any]]
) -> dict[str, dict[str, Any] | None]:
    """Return Semantic Scholar's externalIds per DOI (None when not found), cached on disk.

    A batch that fails is left out of the result, so its DOIs read as failed, not missing.
    """
    return api_cache.cached_batch_call(
        "semantic_scholar",
        dois,
        cache_dir / "semantic_scholar",
        lambda batch: article.get_semantic_scholar_papers_batch(
            [article.semantic_scholar_paper_id(doi) for doi in batch],
            api_key,
            raise_on_error=True,
        ),
        responses,
        article.SEMANTIC_SCHOLAR_BATCH_SIZE,
        catch=(Exception,),
    )


def add_dois(
    pairs: pl.DataFrame,
    semantic_scholar_ids_by_doi: dict[str, dict[str, Any] | None],
    published_doi_by_article: dict[str, str | None] | None = None,
) -> pl.DataFrame:
    """Add primary_doi, alternate_doi and where the primary DOI came from.

    A preprint and its published article have different DOIs, and RS-Graph may know the
    article under either, so each pair carries both. In order of preference, the primary DOI is:
    1. the source's own published-DOI lookup, when it finds a DOI other than the source DOI;
    2. Semantic Scholar's DOI for the paper, when it differs from the source DOI;
    3. the source DOI itself.
    The alternate DOI is always the source DOI (None when the primary already is it).
    """
    published_doi_by_article = published_doi_by_article or {}
    rows = []
    for article_id, source_doi in pairs.select("article_id", "source_doi").unique().iter_rows():
        semantic_scholar_ids = semantic_scholar_ids_by_doi.get(source_doi)
        semantic_scholar_doi = (
            documents.clean_doi(semantic_scholar_ids.get("DOI"))
            if semantic_scholar_ids
            else None
        )
        source_lookup_doi = documents.clean_doi(published_doi_by_article.get(article_id))
        if source_lookup_doi and source_lookup_doi != source_doi:
            primary_doi, doi_origin = source_lookup_doi, "source_lookup"
        elif semantic_scholar_doi and semantic_scholar_doi != source_doi:
            primary_doi, doi_origin = semantic_scholar_doi, "semantic_scholar"
        else:
            primary_doi, doi_origin = source_doi, "source_doi"
        rows.append(
            {
                "article_id": article_id,
                "source_doi": source_doi,
                "primary_doi": primary_doi,
                "alternate_doi": source_doi if primary_doi != source_doi else None,
                "doi_source": doi_origin,
                "published_doi": source_lookup_doi,
                "published_doi_lookup_ok": article_id in published_doi_by_article,
                "semantic_scholar_doi": semantic_scholar_doi,
                "semantic_scholar_ok": source_doi in semantic_scholar_ids_by_doi,
                "semantic_scholar_found": semantic_scholar_ids is not None,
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


def lookup_published_dois(
    source: Source,
    frame: pl.DataFrame,
    fetch_df: pl.DataFrame,
    pairs: pl.DataFrame,
    settings: EnrichSettings,
) -> dict[str, str | None]:
    """Return the published DOI per article from the source's own cached lookup, if any.

    PMC's lookup starts from the "published as" link read at fetch time, which is why each row
    carries the fetch table's columns (see `extract.lookup_rows`).
    """
    if source.published_dois is None:
        return {}
    articles_with_pairs = pairs["article_id"].unique().to_list()
    rows = extract.lookup_rows(
        frame.filter(pl.col("article_id").is_in(articles_with_pairs)), fetch_df
    )
    return source.published_dois(rows, settings.cache_dir, settings.responses)


###############################################################################
# Step 5: is the pair already in RS-Graph?


@functools.cache
def load_rs_graph_table(table: str) -> pl.DataFrame:
    """Return one RS-Graph table from Hugging Face (cached on disk after the first download).

    The release template (`rs_graph/release/templates/load_rs_graph.py`) has the same loader,
    but it must stay standalone because users run it without rs-graph installed.
    """
    dataset = load_dataset(RS_GRAPH_HF_DATASET, table, split="train")
    assert isinstance(dataset, Dataset)
    return pl.DataFrame(dataset.data.table)


def build_rs_graph_check_table() -> pl.DataFrame:
    """Return every (DOI, repository) combination RS-Graph already links.

    RS-Graph may know an article under the DOI in its main document table or one in its
    alternate-DOI table, so both are included. The orchestrator gets this slim table (document
    DOIs, alternate DOIs and linked repository names, all in the public release) instead of the
    whole database, and ingest re-checks against the live database anyway.
    """
    documents_table = load_rs_graph_table("document").select(
        pl.col("id").alias("document_id"), "doi"
    )
    alternate_dois_table = load_rs_graph_table("document_alternate_doi").select(
        "document_id", "doi"
    )
    repositories = load_rs_graph_table("repository").select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links_table = load_rs_graph_table("document_repository_link").select(
        "document_id", "repository_id"
    )
    return (
        links_table.join(pl.concat([documents_table, alternate_dois_table]), on="document_id")
        .join(repositories, on="repository_id")
        .select(normalize_doi_col("doi").alias("doi"), "repo_identifier")
        .unique()
    )


def flag_in_rs_graph(pairs: pl.DataFrame, rs_graph_check: pl.DataFrame) -> pl.DataFrame:
    """Add `in_rs_graph`: the repository is linked to a document with one of the pair's DOIs.

    RS-Graph may hold the article under its preprint DOI, its published DOI, or the DOI Semantic
    Scholar gives, so each of the pair's three DOI columns (primary, alternate, Semantic
    Scholar) is checked against the check table.
    """
    existing_links = rs_graph_check.rename({"doi": "_doi"}).with_columns(
        pl.lit(True).alias("_hit")
    )
    flagged = pairs
    doi_columns = [
        c
        for c in ("primary_doi", "alternate_doi", "semantic_scholar_doi")
        if c in pairs.columns
    ]
    for doi_column in doi_columns:
        flagged = (
            flagged.with_columns(normalize_doi_col(doi_column).alias("_doi"))
            .join(existing_links, on=["_doi", "repo_identifier"], how="left")
            .rename({"_hit": f"_hit_{doi_column}"})
            .drop("_doi")
        )
    hit_columns = [f"_hit_{c}" for c in doi_columns]
    return flagged.with_columns(
        pl.any_horizontal(*[pl.col(c).fill_null(False) for c in hit_columns]).alias(
            "in_rs_graph"
        )
    ).drop(hit_columns)


def resolve_dois_and_flag(
    source: Source,
    frame: pl.DataFrame,
    fetch_df: pl.DataFrame,
    pairs: pl.DataFrame,
    settings: EnrichSettings,
) -> pl.DataFrame:
    """Resolve each pair's DOIs (Semantic Scholar, the source's lookup); flag RS-Graph hits."""
    semantic_scholar_ids_by_doi = semantic_scholar_external_ids(
        sorted(pairs["source_doi"].unique().to_list()),
        settings.cache_dir,
        settings.semantic_scholar_api_key,
        settings.responses,
    )
    published_doi_by_article = lookup_published_dois(source, frame, fetch_df, pairs, settings)
    rs_graph_check = (
        settings.rs_graph_check
        if settings.rs_graph_check is not None
        else build_rs_graph_check_table()
    )
    return flag_in_rs_graph(
        add_dois(pairs, semantic_scholar_ids_by_doi, published_doi_by_article), rs_graph_check
    )


###############################################################################
# Step 6: OpenAlex and GitHub, with every response kept


def fetch_openalex_works(
    dois: list[str], settings: EnrichSettings
) -> dict[str, dict[str, Any]]:
    """Fetch the raw OpenAlex work per DOI (threaded, cached); failures are not returned."""
    if not dois:
        return {}
    # `next` on an itertools.cycle is safe to call from several threads
    open_alex_tokens = itertools.cycle(
        pipeline_utils._load_open_alex_tokens(settings.open_alex_tokens_file)
    )
    folder = settings.cache_dir / "openalex_work"

    def fetch_work_for_doi(doi: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        def fetch_from_openalex() -> dict[str, Any]:
            return dict(
                article.get_open_alex_work_from_doi(
                    open_alex_token=next(open_alex_tokens), doi=doi
                )
            )

        # Each call keeps its own response rows so the final order does not depend on threads
        doi_responses: list[dict[str, Any]] = []
        ok, work = api_cache.cached_api_call(
            "openalex_work",
            doi,
            folder,
            fetch_from_openalex,
            doi_responses,
            catch=(Exception,),
            retry_negative=settings.retry_negative,
        )
        return (work if ok else None), doi_responses

    with ThreadPoolExecutor(max_workers=OPEN_ALEX_THREADS) as executor:
        results = list(
            tqdm(
                executor.map(fetch_work_for_doi, dois),
                total=len(dois),
                desc="OpenAlex works",
                mininterval=30,
            )
        )
    works: dict[str, dict[str, Any]] = {}
    for doi, (work, doi_responses) in zip(dois, results, strict=True):
        if work is not None:
            works[doi] = work
        settings.responses.extend(doi_responses)
    return works


def github_to_json(models: types.GitHubResultModels) -> dict[str, Any]:
    """Turn the GitHub models we use (repository and README) into a JSON-ready dict."""
    readme = models.repository_readme_model
    return {
        "repository": models.repository_model.model_dump(mode="json"),
        "readme": readme.model_dump(mode="json") if readme is not None else None,
    }


def github_from_json(data: dict[str, Any]) -> types.GitHubResultModels:
    """Rebuild the GitHub models from `github_to_json`; the parts we do not fetch are None."""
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


class NotEnoughGitHubTokensError(RuntimeError):
    """Fewer than `MIN_GITHUB_TOKENS` GitHub tokens work."""


def working_github_tokens(tokens_file: str) -> list[str]:
    """Return the tokens GitHub accepts; a token it rejects (401) is named, never shown.

    Raises `NotEnoughGitHubTokensError` when fewer than `MIN_GITHUB_TOKENS` work, so the run
    stops and says why instead of marking every repository as failed.
    """
    remember_github_token_names(tokens_file)
    candidates = sorted(load_gh_tokens(tokens_file))
    working = []
    for token in candidates:
        response = requests.get(
            GITHUB_RATE_LIMIT_URL, headers={"Authorization": f"Bearer {token}"}, timeout=20
        )
        if response.status_code == 401:
            print(f"GitHub token '{github_token_name(token)}' was rejected (401)", flush=True)
        else:
            working.append(token)
    print(f"GitHub tokens: {len(working)} working of {len(candidates)}")
    if len(working) < MIN_GITHUB_TOKENS:
        raise NotEnoughGitHubTokensError(
            f"only {len(working)} GitHub tokens work; renew {tokens_file}"
        )
    return working


def paced_github_tokens(tokens_file: str) -> tuple[int, Callable[[], str]]:
    """Return how many tokens work and a function that hands them out in turn, paced.

    Repositories are paced to what the working tokens allow per hour, so GitHub's limit is not
    hit and then retried over and over.
    """
    tokens = working_github_tokens(tokens_file)
    token_cycle = itertools.cycle(tokens)
    limiter = http_fetch.RateLimiter(
        len(tokens)
        * GITHUB_REQUESTS_PER_TOKEN_HOUR
        * GITHUB_QUOTA_SHARE
        / 3600
        / GITHUB_REQUESTS_PER_REPOSITORY
    )

    def next_token() -> str:
        """Wait for this repository's slot under the hourly limit, then take the next token."""
        limiter.wait()
        return next(token_cycle)

    return len(tokens), next_token


class TemporaryGitHubError(Exception):
    """A GitHub error that may pass (rate limit, server error, timeout), so it is retried."""


def fetch_github_repo(
    identifier: str, source_name: str, next_token: Callable[[], str]
) -> types.GitHubResultModels:
    """Fetch one repository's data and README from GitHub, retrying temporary errors.

    Raises `api_cache.DefiniteFailureError` when the repository is missing or blocked, and
    `TemporaryGitHubError` when every attempt hit an error that may pass.
    """
    owner, repo = identifier.split("/", 1)

    @backoff.on_exception(
        backoff.expo,
        TemporaryGitHubError,
        max_tries=GITHUB_ATTEMPTS,
        factor=GITHUB_RETRY_SECONDS,
        jitter=None,
        logger=None,
    )
    def attempt() -> types.GitHubResultModels:
        # Each attempt takes the next token, so a retry does not reuse a limited one
        result = github.process_github_repo(
            source=source_name,
            repo_parts=types.RepoParts(host="github", owner=owner, name=repo),
            github_api_key=next_token(),
            fetch_repo_data=True,
            fetch_repo_languages=False,
            fetch_repo_readme=True,
            fetch_repo_contributors=False,
            fetch_repo_commits_count=True,
            fetch_repo_files=False,
        )
        if isinstance(result, types.ErrorResult):
            if DEFINITE_GITHUB_ERROR.search(result.error):
                raise api_cache.DefiniteFailureError(result.error)
            raise TemporaryGitHubError(result.error)
        return result

    return attempt()


def read_legacy_pickle(
    identifier: str, legacy_dir: Path | None
) -> api_cache.CachedEntry | None:
    """Return the answer an earlier, pre-cache run saved for a repository, if it has one.

    Those runs pickled either the repository's data or the error GitHub gave. A missing or
    blocked repository counts as a definite failure; any other error is not an answer, so the
    API is asked again.
    """
    path = legacy_dir / f"{api_cache.safe_name(identifier)}.pkl" if legacy_dir else None
    if path is None or not path.exists():
        return None
    # These pickles were written by this project's own earlier runs
    with open(path, "rb") as f:
        legacy_result = pickle.load(f)
    saved_at = api_cache.utc_timestamp()
    if not isinstance(legacy_result, types.ErrorResult):
        return api_cache.CachedEntry(github_to_json(legacy_result), saved_at)
    if DEFINITE_GITHUB_ERROR.search(legacy_result.error):
        reason = api_cache.error_text(api_cache.DefiniteFailureError(legacy_result.error))
        return api_cache.CachedEntry(None, saved_at, reason)
    return None


def fetch_repos(
    repo_identifiers: list[str], source_name: str, settings: EnrichSettings
) -> dict[str, types.GitHubResultModels]:
    """Fetch GitHub repository data per "owner/repo": cache, then old pickles, then the API.

    A repository that is missing or blocked is cached as a negative entry. A temporary failure
    is recorded in the responses and not cached, so the next run tries it again. The GitHub
    tokens are only checked when some repository is not cached.
    """
    folder = settings.cache_dir / "github_repo"
    repos: dict[str, types.GitHubResultModels] = {}

    def take_from_cache(identifier: str) -> bool:
        """Fill `repos` from the cache or old pickles; return False when the API is needed."""
        cached = api_cache.read_cache(folder, identifier)
        if cached is None or (cached.negative_reason is not None and settings.retry_negative):
            cached = read_legacy_pickle(identifier, settings.legacy_repo_cache_dir)
            if cached is not None:
                # Move the answer into the cache, so the pickle is only read once
                api_cache.write_cache(
                    folder,
                    identifier,
                    cached.data
                    if cached.negative_reason is None
                    else {api_cache.NEGATIVE_KEY: cached.negative_reason},
                )
        if cached is None:
            return False
        ok = cached.negative_reason is None
        if ok:
            repos[identifier] = github_from_json(cached.data)
        settings.responses.append(
            api_cache.response_row(
                "github_repo",
                identifier,
                ok,
                cached.negative_reason,
                cached.saved_at,
                cached.data,
                negative=not ok,
            )
        )
        return True

    uncached = [i for i in repo_identifiers if not take_from_cache(i)]
    if not uncached:
        return repos

    # Tokens are only checked when something is uncached
    n_tokens, next_token = paced_github_tokens(settings.github_tokens_file)

    def fetch_uncached(
        identifier: str,
    ) -> tuple[str, types.GitHubResultModels | None, list[dict[str, Any]]]:
        call_responses: list[dict[str, Any]] = []
        ok, payload = api_cache.cached_api_call(
            "github_repo",
            identifier,
            folder,
            lambda: github_to_json(fetch_github_repo(identifier, source_name, next_token)),
            call_responses,
            catch=(TemporaryGitHubError,),
            retry_negative=settings.retry_negative,
        )
        return identifier, (github_from_json(payload) if ok else None), call_responses

    with ThreadPoolExecutor(max_workers=n_tokens) as executor:
        results = list(
            tqdm(
                executor.map(fetch_uncached, uncached),
                total=len(uncached),
                desc="GitHub repos",
                mininterval=30,
            )
        )
    for identifier, models, call_responses in results:
        if models is not None:
            repos[identifier] = models
        settings.responses.extend(call_responses)
    return repos


###############################################################################
# The ARMM input text


def armm_input_text(
    article_models: types.OpenAlexResultModels, github_models: types.GitHubResultModels
) -> str:
    """Return the string the optimized ARMM reads for one article-repository pair.

    `_prepare_input` is private in sci-soft-models; a public wrapper belongs there.
    """
    article_details, repository_details = entity_matching.article_and_repository_details(
        article_models, github_models
    )
    return armm_main._prepare_input(
        article_details=article_details,
        repository_details=repository_details,
        model_choice="optimized",
    )


def pair_id(article_id: str, repo_identifier: str) -> str:
    """Return the key that joins a pair to its ARMM input and score."""
    return f"{article_id}{PAIR_ID_SEPARATOR}{repo_identifier}"


def enrich_pair(
    row: dict[str, Any],
    source_name: str,
    works: dict[str, dict[str, Any]],
    repos: dict[str, types.GitHubResultModels],
) -> dict[str, Any]:
    """Add the OpenAlex and GitHub results, the ARMM input text and the `status` to one pair.

    The status says how far the pair got (see `enrich_tables`).
    """
    enriched_row: dict[str, Any] = {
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
        enriched_row["status"] = "already_in_rs_graph"
        return enriched_row
    if not row["semantic_scholar_ok"]:
        enriched_row["status"] = "semantic_scholar_failed"
        return enriched_row

    # OpenAlex may know the article under its primary or its alternate DOI
    doi_used = next((d for d in (row["primary_doi"], row["alternate_doi"]) if d in works), None)
    repo = repos.get(row["repo_identifier"])
    enriched_row["github_ok"] = repo is not None
    article_models = None
    if doi_used is not None:
        article_models = article.process_article(
            paper_doi=doi_used,
            source=source_name,
            # Every work is already fetched, so no OpenAlex call is made here
            open_alex_token="unused",
            semantic_scholar_api_key="",
            fetch_author_details=False,
            fetch_grant_details=False,
            existing_pyalex_work=pyalex.Work(works[doi_used]),
            skip_semantic_scholar=True,
        )
        if isinstance(article_models, types.ErrorResult):
            enriched_row["error"] = article_models.error[: api_cache.ERROR_TEXT_CHARS]
            article_models = None
    enriched_row["openalex_ok"] = article_models is not None
    enriched_row["openalex_doi_used"] = doi_used if article_models is not None else None
    if article_models is None:
        enriched_row["status"] = "openalex_failed"
    elif repo is None:
        enriched_row["status"] = "github_failed"
    else:
        document = article_models.document_model
        enriched_row["title"] = document.title
        enriched_row["publication_year"] = (
            document.publication_date.year if document.publication_date else None
        )
        enriched_row["armm_input_text"] = armm_input_text(article_models, repo)
        enriched_row["status"] = "pending_score"
    return enriched_row


###############################################################################
# Steps 3-6 together


def enrich_tables(
    source: Source,
    frame: pl.DataFrame,
    links_df: pl.DataFrame,
    fetch_df: pl.DataFrame,
    settings: EnrichSettings,
) -> EnrichResult:
    """Run steps 3-6 on one set of tables: pairs, DOIs, RS-Graph check, OpenAlex, GitHub, text.

    Each pair ends with one `status`, which says how far it got:
    - `already_in_rs_graph`: RS-Graph already links this article and repository;
    - `semantic_scholar_failed`: the Semantic Scholar lookup errored, so the DOI check is
      unreliable and the pair is not used;
    - `openalex_failed`: no OpenAlex record could be made for the article;
    - `github_failed`: no GitHub repository data could be fetched;
    - `pending_score`: everything was fetched and the ARMM input text was built;
    - after `merge_scores`, `pending_score` becomes `scored` or `scoring_failed`, and an older
      version of a bioRxiv or medRxiv preprint becomes `superseded_version`.
    """
    frame = fill_source_dois(frame, fetch_df)
    links_df = reclean_links(links_df)
    pairs = build_pairs(source, frame, links_df)
    print(f"{source.name}: {len(pairs)} pairs over {pairs['article_id'].n_unique()} articles")

    pairs = resolve_dois_and_flag(source, frame, fetch_df, pairs, settings)
    # Only pairs new to RS-Graph, with a trustworthy DOI check, need OpenAlex and GitHub
    pairs_to_enrich = pairs.filter(~pl.col("in_rs_graph") & pl.col("semantic_scholar_ok"))
    dois = sorted(
        {
            d
            for d in [
                *pairs_to_enrich["primary_doi"].to_list(),
                *pairs_to_enrich["alternate_doi"].to_list(),
            ]
            if d
        }
    )
    works = fetch_openalex_works(dois, settings)
    repos = fetch_repos(
        sorted(pairs_to_enrich["repo_identifier"].unique().to_list()),
        source.name,
        settings,
    )

    enriched_rows = [enrich_pair(row, source.name, works, repos) for row in pairs.to_dicts()]
    enriched = pl.DataFrame(enriched_rows, infer_schema_length=None)
    armm_inputs = pl.DataFrame(
        [
            {
                "pair_id": pair_id(r["article_id"], r["repo_identifier"]),
                "text": r["armm_input_text"],
            }
            for r in enriched_rows
            if r["status"] == "pending_score"
        ],
        schema={"pair_id": pl.String, "text": pl.String},
    )
    return EnrichResult(
        pairs=enriched,
        armm_inputs=armm_inputs,
        responses=pl.DataFrame(settings.responses, schema=RESPONSES_SCHEMA),
    )


###############################################################################
# After scoring


def keep_latest_version(pairs: pl.DataFrame) -> pl.DataFrame:
    """Mark all but the newest package of each (DOI, repository) as `superseded_version`.

    bioRxiv and medRxiv keep one package per version, and the DOI is only known after the XML is
    read, so every package is read and the older versions are dropped here. Other sources
    have no
    `last_modified` column and are returned as they are.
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
        .with_columns(
            pl.when(pl.col("article_id") != pl.col("_newest_article_id"))
            .then(pl.lit("superseded_version"))
            .otherwise(pl.col("status"))
            .alias("status")
        )
        .drop("_newest_article_id")
    )


RESULT_COLUMNS = (
    "source",
    "article_id",
    "source_doi",
    "primary_doi",
    "alternate_doi",
    "doi_source",
    "published_doi",
    "semantic_scholar_doi",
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


def merge_scores(enriched: pl.DataFrame, armm_scores: pl.DataFrame) -> pl.DataFrame:
    """Join the ARMM scores (pair_id, label, score) to the pairs; mark those over the cutoff."""
    scores = armm_scores.select("pair_id", pl.col("label").alias("armm_label"), pl.col("score"))
    assert scores["armm_label"].is_in(["match", "no-match"]).all()
    armm_model_details = binary_article_repo_em.get_model_details("optimized")
    results = (
        keep_latest_version(enriched)
        .with_columns(
            pl.concat_str("article_id", "repo_identifier", separator=PAIR_ID_SEPARATOR).alias(
                "pair_id"
            )
        )
        .join(scores, on="pair_id", how="left")
        .with_columns(
            # The confidence that the pair is a real link: the score of a "match" label only
            pl.when(pl.col("armm_label") == "match")
            .then(pl.col("score"))
            .alias("armm_confidence"),
            pl.lit(armm_model_details.name).alias("armm_model_name"),
            pl.lit(armm_model_details.version).alias("armm_model_version"),
            # A pair waiting for a score becomes scored, or scoring_failed if no score came back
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
    )
    return results.select(*[c for c in RESULT_COLUMNS if c in results.columns])
