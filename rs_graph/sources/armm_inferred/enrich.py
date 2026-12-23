"""Steps 2-5, on the Mac: clean and dedupe links into pairs, resolve each article's DOIs, drop
pairs already in RS-Graph, fetch OpenAlex and GitHub data, build the ARMM input, then merge the
ARMM scores back.

This module needs the Mac's environment (RS-Graph tables, API tokens, sci-soft-models), so the
fetch instance never imports it. The stages `run_sample.py` calls are:
- `enrich`: steps 2-4 and the ARMM input texts, writing the pairs and every API response.
- `merge_armm_scores`: after the scoring instance has run, write the results table.
- `apply_published_dois`: redo the DOI step with each source's own published-DOI lookup.
"""

from __future__ import annotations

import functools
import itertools
import json
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
from ...utils.identifier_normalization import normalize_doi_col
from . import api_cache, documents
from .extract import DATA_ROOT, RESPONSES_SCHEMA, Source

###############################################################################

RS_GRAPH_HF_DATASET = "sci-soft-collections/rs-graph-v2-full"
ARMM_THRESHOLD = 0.9994
DEFAULT_SEED = 20261222
OPEN_ALEX_MAX_THREADS = 4
MIN_GITHUB_TOKENS = 3
GITHUB_RETRIES = 3
GITHUB_RETRY_SECONDS = 60
# Output tables written by the published-DOI follow-up are named with this suffix
PUBLISHED_DOI_SUFFIX = "published-doi"
# `article_id|repo_identifier` joins a pair to its ARMM input and score
PAIR_ID_SEPARATOR = "|"

###############################################################################
# Step 2: clean and dedupe links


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

    The fetch instance only finds raw URLs, so this fills the cleaned columns on the Mac.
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
# Step 3: Semantic Scholar and the published DOI


def semantic_scholar_external_ids(
    dois: list[str], cache_dir: Path, api_key: str | None, responses: list[dict[str, Any]]
) -> dict[str, dict[str, Any] | None]:
    """Return Semantic Scholar's externalIds per DOI (None when not found), cached on disk.

    A batch that fails is left out of the result, so its DOIs read as failed, not missing. This
    does not use `api_cache.cached_api_call` because Semantic Scholar is queried in batches of
    DOIs, not one key at a time.
    """
    folder = cache_dir / "semantic_scholar"
    external_ids_by_doi: dict[str, dict[str, Any] | None] = {}
    uncached_dois: list[str] = []
    for doi in dois:
        cached = api_cache.read_cached_json(folder / f"{api_cache.safe_name(doi)}.json")
        if cached is None:
            uncached_dois.append(doi)
            continue
        external_ids, saved_at = cached
        external_ids_by_doi[doi] = external_ids
        found = external_ids is not None
        responses.append(
            api_cache.response_row(
                "semantic_scholar",
                doi,
                found,
                None if found else "not_found",
                saved_at,
                external_ids,
            )
        )
    batch_size = article.SEMANTIC_SCHOLAR_BATCH_SIZE
    for start in range(0, len(uncached_dois), batch_size):
        batch = uncached_dois[start : start + batch_size]
        try:
            papers = article.get_semantic_scholar_papers_batch(
                [article.semantic_scholar_paper_id(doi) for doi in batch],
                api_key,
                raise_on_error=True,
            )
        except Exception as e:
            # Not cached, so the next run tries these DOIs again
            responses.extend(
                api_cache.response_row(
                    "semantic_scholar",
                    doi,
                    False,
                    str(e)[:300],
                    api_cache.utc_timestamp(),
                    None,
                )
                for doi in batch
            )
            continue
        for doi, external_ids in zip(batch, papers, strict=True):
            external_ids_by_doi[doi] = external_ids
            api_cache.write_atomic(
                folder / f"{api_cache.safe_name(doi)}.json", json.dumps(external_ids).encode()
            )
            found = external_ids is not None
            responses.append(
                api_cache.response_row(
                    "semantic_scholar",
                    doi,
                    found,
                    None if found else "not_found",
                    api_cache.utc_timestamp(),
                    external_ids,
                )
            )
    return external_ids_by_doi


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
    source: Source, frame: pl.DataFrame, pairs: pl.DataFrame, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Run the source's published-DOI hook over the articles that have pairs."""
    if source.published_dois is None:
        return {}
    articles_with_pairs = set(pairs["article_id"].to_list())
    rows = [r for r in frame.to_dicts() if r["article_id"] in articles_with_pairs]
    return source.published_dois(rows, source.cache_dir(), responses)


###############################################################################
# Step 4: is the pair already in RS-Graph?


@functools.cache
def load_rs_graph_table(table: str) -> pl.DataFrame:
    """Return one RS-Graph table from Hugging Face (cached on disk after the first download).

    The release template (`rs_graph/release/templates/load_rs_graph.py`) has the same loader,
    but it must stay standalone because users run it without rs-graph installed.
    """
    dataset = load_dataset(RS_GRAPH_HF_DATASET, table, split="train")
    assert isinstance(dataset, Dataset)
    return pl.DataFrame(dataset.data.table)


def flag_in_rs_graph(pairs: pl.DataFrame) -> pl.DataFrame:
    """Add `in_rs_graph`: the repository is linked to a document with one of the pair's DOIs.

    RS-Graph may hold the article under its preprint DOI, its published DOI, or the DOI Semantic
    Scholar gives, and under the main document table or the alternate-DOI table. So each of the
    pair's three DOI columns (primary, alternate, Semantic Scholar) is checked against both.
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
    # Every (DOI, repository) combination RS-Graph already links
    existing_links = (
        links_table.join(pl.concat([documents_table, alternate_dois_table]), on="document_id")
        .join(repositories, on="repository_id")
        .select(normalize_doi_col("doi").alias("_doi"), "repo_identifier")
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
    pairs: pl.DataFrame,
    semantic_scholar_api_key: str | None,
    semantic_scholar_responses: list[dict[str, Any]],
    lookup_responses: list[dict[str, Any]],
) -> pl.DataFrame:
    """Resolve each pair's DOIs (Semantic Scholar, the source's lookup); flag RS-Graph hits."""
    semantic_scholar_ids_by_doi = semantic_scholar_external_ids(
        sorted(pairs["source_doi"].unique().to_list()),
        source.cache_dir(),
        semantic_scholar_api_key,
        semantic_scholar_responses,
    )
    published_doi_by_article = lookup_published_dois(source, frame, pairs, lookup_responses)
    return flag_in_rs_graph(
        add_dois(pairs, semantic_scholar_ids_by_doi, published_doi_by_article)
    )


###############################################################################
# Step 5: OpenAlex and GitHub, with every response kept


def fetch_openalex_works(
    dois: list[str],
    tokens_file: str,
    cache_dir: Path,
    responses: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Fetch the raw OpenAlex work per DOI (threaded, cached on success); failures not kept."""
    tokens = pipeline_utils._load_open_alex_tokens(tokens_file)
    token_cycle = itertools.cycle(tokens)
    token_lock = threading.Lock()
    folder = cache_dir / "openalex_work"

    def fetch_work_for_doi(doi: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        def fetch_from_openalex() -> dict[str, Any]:
            with token_lock:
                token = next(token_cycle)
            return dict(article.get_open_alex_work_from_doi(open_alex_token=token, doi=doi))

        # Each call keeps its own response rows so the final order does not depend on threads
        doi_responses: list[dict[str, Any]] = []
        ok, work = api_cache.cached_api_call(
            "openalex_work",
            doi,
            folder,
            fetch_from_openalex,
            doi_responses,
            catch=(Exception,),
        )
        return (work if ok else None), doi_responses

    with ThreadPoolExecutor(max_workers=OPEN_ALEX_MAX_THREADS) as executor:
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
        responses.extend(doi_responses)
    return works


def _github_to_json(models: types.GitHubResultModels) -> dict[str, Any]:
    """Turn the GitHub models we use (repository and README) into a JSON-ready dict."""
    readme = models.repository_readme_model
    return {
        "repository": models.repository_model.model_dump(mode="json"),
        "readme": readme.model_dump(mode="json") if readme is not None else None,
    }


def _github_from_json(data: dict[str, Any]) -> types.GitHubResultModels:
    """Rebuild the GitHub models from `_github_to_json`; the parts we do not fetch are None."""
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
    """Return the tokens GitHub accepts; stop when fewer than three work.

    `GitHubTokensCycler` (gh-tokens-loader) is not thread-safe and keeps revoked tokens, and
    this module fetches on a thread pool, so each token is checked against `/rate_limit` here.
    """
    candidates = sorted(load_gh_tokens(tokens_file))
    working_tokens = []
    for token in candidates:
        response = requests.get(
            "https://api.github.com/rate_limit",
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        )
        # 401 means the token was revoked or expired
        if response.status_code != 401:
            working_tokens.append(token)
    print(f"GitHub tokens: {len(working_tokens)} working of {len(candidates)} not expired")
    if len(working_tokens) < MIN_GITHUB_TOKENS:
        raise RuntimeError(
            "Fewer than three GitHub tokens work: renew them in .github-tokens.yml"
        )
    return working_tokens


def fetch_repos(
    repo_identifiers: list[str],
    source_name: str,
    tokens_file: str,
    cache_dir: Path,
    legacy_cache_dir: Path,
    responses: list[dict[str, Any]],
) -> dict[str, types.GitHubResultModels]:
    """Fetch GitHub repository data per "owner/repo": cache, then old pickles, then the API.

    The "legacy pickles" are the per-repository results the earlier (pre-standardized) runs of
    each source saved in `rs-graph-<source>/cache/repos`; reusing them saves API calls.
    Only successful results are cached; a failure is recorded in the responses and retried on
    the next run.
    """
    tokens = working_github_tokens(tokens_file)
    token_cycle = itertools.cycle(tokens)
    token_lock = threading.Lock()
    folder = cache_dir / "github_repo"

    def fetch_repo(
        identifier: str,
    ) -> tuple[str, types.GitHubResultModels | None, dict[str, Any]]:
        file_name = api_cache.safe_name(identifier)
        cached = api_cache.read_cached_json(folder / f"{file_name}.json")
        if cached is not None:
            payload, saved_at = cached
            return (
                identifier,
                _github_from_json(payload),
                api_cache.response_row(
                    "github_repo", identifier, True, None, saved_at, payload
                ),
            )
        legacy_path = legacy_cache_dir / f"{file_name}.pkl"
        if legacy_path.exists():
            with open(legacy_path, "rb") as f:
                legacy_result = pickle.load(f)
            if not isinstance(legacy_result, types.ErrorResult):
                payload = _github_to_json(legacy_result)
                api_cache.write_atomic(
                    folder / f"{file_name}.json", json.dumps(payload).encode()
                )
                return (
                    identifier,
                    legacy_result,
                    api_cache.response_row(
                        "github_repo",
                        identifier,
                        True,
                        None,
                        api_cache.utc_timestamp(),
                        payload,
                    ),
                )
        owner, repo = identifier.split("/", 1)
        result: types.GitHubResultModels | types.ErrorResult | None = None
        for _ in range(GITHUB_RETRIES):
            with token_lock:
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
            # Wait and retry (with the next token) only when GitHub rate limited the request
            rate_limited = isinstance(result, types.ErrorResult) and re.search(
                r"rate limit|403|429", result.error, re.IGNORECASE
            )
            if not rate_limited:
                break
            time.sleep(GITHUB_RETRY_SECONDS)
        if isinstance(result, types.ErrorResult) or result is None:
            error = result.error if result is not None else "no result"
            return (
                identifier,
                None,
                api_cache.response_row(
                    "github_repo",
                    identifier,
                    False,
                    error[: api_cache.ERROR_TEXT_CHARS],
                    api_cache.utc_timestamp(),
                    None,
                ),
            )
        payload = _github_to_json(result)
        api_cache.write_atomic(folder / f"{file_name}.json", json.dumps(payload).encode())
        return (
            identifier,
            result,
            api_cache.response_row(
                "github_repo", identifier, True, None, api_cache.utc_timestamp(), payload
            ),
        )

    with ThreadPoolExecutor(max_workers=len(tokens)) as executor:
        results = list(
            tqdm(
                executor.map(fetch_repo, repo_identifiers),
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


###############################################################################
# Stages


def update_summary(source: Source, **counts: Any) -> None:
    """Add counts to the source's summary JSON file, creating it if needed."""
    path = source.outputs_dir() / f"{source.name}-summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary.update(counts)
    path.write_text(json.dumps(summary, indent=1))


def enrich(
    source: Source,
    github_tokens_file: str = ".github-tokens.yml",
    open_alex_tokens_file: str = ".open-alex-tokens.yml",
    semantic_scholar_api_key: str | None = None,
) -> pl.DataFrame:
    """Run steps 2-5 and the ARMM input text; write the pairs and every API response.

    Each pair ends with one `status`, which says how far it got:
    - `already_in_rs_graph`: RS-Graph already links this article and repository;
    - `semantic_scholar_failed`: the Semantic Scholar lookup errored, so the DOI check is
      unreliable and the pair is not used;
    - `openalex_failed`: no OpenAlex record could be made for the article;
    - `github_failed`: no GitHub repository data could be fetched;
    - `pending_score`: everything was fetched and the ARMM input text was built;
    - after `merge_armm_scores`, `pending_score` becomes `scored` or `scoring_failed`;
    - after `apply_published_dois`, a pair that was in RS-Graph under the old DOIs but is not
      under the new ones is `not_scored_after_doi_change`.
    """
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
    pairs = resolve_dois_and_flag(
        source, frame, pairs, semantic_scholar_api_key, responses, responses
    )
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
    works = fetch_openalex_works(dois, open_alex_tokens_file, source.cache_dir(), responses)
    repos = fetch_repos(
        sorted(pairs_to_enrich["repo_identifier"].unique().to_list()),
        source.name,
        github_tokens_file,
        source.cache_dir(),
        DATA_ROOT / source.data_folder / "cache" / "repos",
        responses,
    )

    # The token is unused: every work is already fetched, so no OpenAlex call is made below
    open_alex_token = "unused"
    enriched_rows: list[dict[str, Any]] = []
    armm_rows: list[dict[str, str]] = []
    for row in pairs.to_dicts():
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
        elif not row["semantic_scholar_ok"]:
            enriched_row["status"] = "semantic_scholar_failed"
        else:
            # OpenAlex may know the article under its primary or its alternate DOI
            doi_used = next(
                (d for d in (row["primary_doi"], row["alternate_doi"]) if d in works), None
            )
            repo = repos.get(row["repo_identifier"])
            enriched_row["github_ok"] = repo is not None
            article_models = None
            if doi_used is not None:
                article_models = article.process_article(
                    paper_doi=doi_used,
                    source=source.name,
                    open_alex_token=open_alex_token,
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
                armm_rows.append(
                    {
                        "pair_id": pair_id(row["article_id"], row["repo_identifier"]),
                        "text": enriched_row["armm_input_text"],
                    }
                )
        enriched_rows.append(enriched_row)

    enriched = pl.DataFrame(enriched_rows, infer_schema_length=None)
    source.outputs_dir().mkdir(parents=True, exist_ok=True)
    enriched.write_parquet(source.path("enriched"))
    pl.DataFrame(armm_rows, schema={"pair_id": pl.String, "text": pl.String}).write_parquet(
        source.path("armm-inputs")
    )
    pl.DataFrame(responses, schema=RESPONSES_SCHEMA).write_parquet(source.path("api-responses"))
    update_summary(
        source,
        pairs=len(pairs),
        articles_with_pairs=pairs["article_id"].n_unique(),
        in_rs_graph=int(pairs["in_rs_graph"].sum()),
        to_score=len(armm_rows),
    )
    print(enriched["status"].value_counts().sort("status"))
    return enriched


def merge_armm_scores(
    source: Source, enriched_table: str = "enriched", results_table: str = "results"
) -> pl.DataFrame:
    """Merge the ARMM scores into the enriched pairs and write the results table."""
    enriched = pl.read_parquet(source.path(enriched_table))
    armm_scores = pl.read_parquet(source.path("armm-scores")).select(
        "pair_id", pl.col("label").alias("armm_label"), pl.col("score")
    )
    assert armm_scores["armm_label"].is_in(["match", "no-match"]).all()
    armm_model_details = binary_article_repo_em.get_model_details("optimized")
    results = (
        enriched.with_columns(
            pl.concat_str("article_id", "repo_identifier", separator=PAIR_ID_SEPARATOR).alias(
                "pair_id"
            )
        )
        .join(armm_scores, on="pair_id", how="left")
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
    results.write_parquet(source.path(results_table))
    if results_table != "results":
        return results
    update_summary(
        source,
        scored=int((results["status"] == "scored").sum()),
        matched=int((results["armm_label"] == "match").sum()),
        pass_09994=int(results["pass_09994"].sum()),
    )
    return results


###############################################################################
# Follow-up: per-source published DOIs applied to the existing round-3 enriched pairs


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
    # Drop the columns the DOI step fills, so they are recomputed below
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
    lookup_responses: list[dict[str, Any]] = []
    # Semantic Scholar answers come from the round-3 cache, so their rows are not recorded again
    followup_pairs = resolve_dois_and_flag(
        source, frame, pairs, semantic_scholar_api_key, [], lookup_responses
    )
    round3_flags = enriched.select("article_id", "repo_identifier", "in_rs_graph", "status")
    followup_pairs = followup_pairs.join(
        round3_flags.rename({"in_rs_graph": "in_rs_graph_round3", "status": "status_round3"}),
        on=["article_id", "repo_identifier"],
        how="left",
    ).with_columns(
        pl.when(pl.col("in_rs_graph"))
        .then(pl.lit("already_in_rs_graph"))
        # In RS-Graph in round 3 but not under the new DOIs: freed, but never scored
        .when(pl.col("status_round3") == "already_in_rs_graph")
        .then(pl.lit("not_scored_after_doi_change"))
        .otherwise(pl.col("status_round3"))
        .alias("status")
    )
    followup_pairs = followup_pairs.drop("status_round3")
    followup_pairs.write_parquet(source.path(f"enriched-{PUBLISHED_DOI_SUFFIX}"))
    pl.DataFrame(lookup_responses, schema=RESPONSES_SCHEMA).write_parquet(
        source.path(f"api-responses-{PUBLISHED_DOI_SUFFIX}")
    )
    return followup_pairs
