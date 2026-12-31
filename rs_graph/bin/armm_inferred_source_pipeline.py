#!/usr/bin/env python

"""Find GitHub links in a source's papers and ingest the ones the ARMM says belong.

Two commands:

- `extract-links` writes a parquet of `paper_doi`, `alternate_dois` and `github_link` for one of
  the `armm_inferred` sources (see `rs_graph/sources/armm_inferred/README.md`).
- `ingest` reads any parquet with those columns and works like the snowball sampling pipeline,
  one batch of rows at a time. Each batch looks up what the article-repository matching model
  (the ARMM) needs, skips pairs the database already holds, scores the rest on a GPU cluster,
  looks up the remaining details for matches only, stores them and runs the author-developer
  matching model (the ADAMM). Every match is stored with its confidence, whatever the
  confidence, so it can be subset later.
"""

import itertools
import json
import os
import pickle
import signal
import time
import traceback
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import typer
from dotenv import load_dotenv
from gh_tokens_loader import GitHubTokensCycler, load_gh_tokens
from prefect import flow, unmapped
from sci_soft_models import binary_article_repo_em
from tqdm import tqdm

from rs_graph import __version__ as rs_graph_version
from rs_graph import types
from rs_graph.bin.pipeline_utils import (
    DEFAULT_GITHUB_TOKENS_FILE,
    DEFAULT_OPEN_ALEX_TOKENS_FILE,
    _append_rows_to_parquet,
    _balanced_lists,
    _close_coiled_clusters,
    _get_basic_gpu_cluster_config,
    _get_github_cluster_kwargs,
    _get_open_alex_cluster_kwargs,
    _load_open_alex_tokens,
    _wrap_func_with_coiled_prefect_task,
)
from rs_graph.bin.snowball_sampling_discovery import (
    _handle_sigint,
    _shutdown_requested,
    _summarize_errors,
)
from rs_graph.data import DATA_FILES_DIR
from rs_graph.db import models as db_models
from rs_graph.db import utils as db_utils
from rs_graph.enrichment import article, entity_matching, github
from rs_graph.sources.armm_inferred import extract, sources
from rs_graph.utils import api_stats, code_host_parsing

###############################################################################

app = typer.Typer()

RESULTS_DIR = DATA_FILES_DIR / "armm-inferred-source-pipeline"
DRY_RUN_FOLDER_NAME = "dry-run"
PREDICTIONS_FILE_NAME = "predictions.parquet"
NON_MATCH_PREDICTIONS_FILE_NAME = "non-match-predictions.parquet"
PROCESSED_ROWS_FILE_NAME = "processed-rows.parquet"
MISSING_REPOSITORIES_FILE_NAME = "missing-repositories.parquet"
WARM_UP_TIMEOUT_SECONDS = 1800
# ADAMM tasks per GPU machine, so the first can start while later pairs are still being stored
ADAMM_TASKS_PER_GPU = 4
# GitHub's hourly request limit per token, and the share of it the run is paced to
GITHUB_REQUESTS_PER_TOKEN_PER_HOUR = 5000
GITHUB_PACING_SHARE = 0.85
# A token with less than this share of its hourly limit left pauses the run until it resets
GITHUB_PAUSE_BELOW_SHARE = 0.10
# Rows of a failed batch, and how often a batch is tried before its rows are set aside
FAILED_ROWS_FILE_NAME = "failed-rows.parquet"
MAX_BATCH_ATTEMPTS = 2
# This many failed batches in a row stop the run, as something is likely broken for every batch
MAX_CONSECUTIVE_FAILED_BATCHES = 3
# Pairs that failed alone (for example in storage), with the reason
PAIR_ERRORS_FILE_NAME = "pair-errors.parquet"

###############################################################################
# Helpers shared by the steps


class BatchStepError(Exception):
    """A whole step of a batch failed (not just one pair), so the batch counts as failed."""


def _repository_key(repository: types.RepoParts | db_models.Repository) -> str:
    """Return `owner/name`, lowercased because GitHub ignores case.

    Every step that groups or matches repositories uses this, so they all agree.
    """
    return f"{repository.owner}/{repository.name}".lower()


def _typed_repository_key(pair: types.ExpandedRepositoryDocumentPair) -> str:
    """Return the repository key of the link as it was typed in the paper."""
    assert pair.repo_parts is not None
    return _repository_key(pair.repo_parts)


def _stored_key(pair: types.ExpandedRepositoryDocumentPair) -> tuple[str, str]:
    """Return the (resolved DOI, repository key) a pair will be stored under."""
    assert pair.open_alex_results is not None and pair.github_results is not None
    return (
        pair.open_alex_results.document_model.doi,
        _repository_key(pair.github_results.repository_model),
    )


def _gather_results(
    keys: list[str],
    futures: Iterable[Any],
    label: str,
    not_found: set[str] | None = None,
) -> dict[str, Any]:
    """Wait for the futures, report the errors and return the successful results by key.

    Stops the run if GitHub asked for too long a wait, and adds the keys GitHub says do not
    exist (404) to `not_found`.
    """
    results = dict(zip(keys, (future.result() for future in futures), strict=True))
    errors = [result for result in results.values() if isinstance(result, types.ErrorResult)]
    github.raise_if_rate_limit_abort(errors)
    if not_found is not None:
        not_found.update(
            key
            for key, result in results.items()
            if isinstance(result, types.ErrorResult) and "HTTP Error 404" in result.error
        )
    if errors:
        _summarize_errors(errors, label)

    return {
        key: result
        for key, result in results.items()
        if not isinstance(result, types.ErrorResult)
    }


def _attach_results(
    pairs: list[types.ExpandedRepositoryDocumentPair],
    papers: dict[str, types.ExpandedRepositoryDocumentPair],
    repositories: dict[str, types.GitHubResultModels],
) -> list[types.ExpandedRepositoryDocumentPair]:
    """Give each pair its paper's and repository's results; pairs missing either are dropped.

    Papers are keyed by the DOI as given and repositories by the typed repository key.
    """
    attached_pairs = []
    for pair in pairs:
        paper = papers.get(pair.paper_doi)
        repository = repositories.get(_typed_repository_key(pair))
        if paper is not None and repository is not None:
            pair.open_alex_results = paper.open_alex_results
            pair.pyalex_work = paper.pyalex_work
            pair.github_results = repository
            attached_pairs.append(pair)

    return attached_pairs


def _prep_pair_for_matching(
    pair: types.ExpandedRepositoryDocumentPair,
) -> binary_article_repo_em.InferenceReadyArticleRepositoryPair | types.ErrorResult:
    """Build the input the ARMM reads for one pair from its stage-one results."""
    try:
        assert pair.open_alex_results is not None and pair.github_results is not None
        return entity_matching.to_inference_ready_pair(
            pair.open_alex_results, pair.github_results
        )

    except Exception as e:
        return types.ErrorResult(
            source=pair.source,
            step="prep-article-repo-matching",
            identifier=f"{pair.paper_doi}-{_typed_repository_key(pair)}",
            error=str(e),
            traceback=traceback.format_exc(),
        )


###############################################################################
# Stage one: what the ARMM needs (run on the OpenAlex and GitHub clusters)


def _resolve_paper_doi(
    paper_doi: str,
    source: str,
    semantic_scholar_api_key: str,
) -> str | types.ErrorResult:
    """Get the DOI Semantic Scholar resolves a paper to (its published version, if any)."""
    try:
        return article.get_updated_doi_from_semantic_scholar(
            doi=paper_doi,
            semantic_scholar_api_key=semantic_scholar_api_key,
        )

    except Exception as e:
        return types.ErrorResult(
            source=source,
            step="semantic-scholar-doi-resolution",
            identifier=paper_doi,
            error=str(e),
            traceback=traceback.format_exc(),
        )


def _resolve_paper_dois_in_batches(
    paper_dois: list[str],
    semantic_scholar_api_key: str,
) -> dict[str, str] | None:
    """Resolve DOIs with one Semantic Scholar batch request per 500 papers.

    Per-paper requests in parallel hit the rate limit. Returns None if a batch request fails,
    so the caller can fall back to resolving papers one by one.
    """
    try:
        external_ids = article.get_semantic_scholar_papers_batch(
            [article.semantic_scholar_paper_id(doi) for doi in paper_dois],
            api_key=semantic_scholar_api_key,
            raise_on_error=True,
        )
    except Exception as e:
        print(f"Semantic Scholar batch request failed ({e}); resolving one by one...")
        return None

    # A paper Semantic Scholar lacks, or that has no DOI there, keeps its own DOI
    return {
        doi: (ids or {}).get("DOI", article.normalize_doi(doi))
        for doi, ids in zip(paper_dois, external_ids, strict=True)
    }


def _look_up_paper_for_matching(
    paper_doi: str,
    resolved_paper_doi: str,
    alternate_dois: list[str],
    source: str,
    open_alex_token: str,
    semantic_scholar_api_key: str,
) -> types.ExpandedRepositoryDocumentPair | types.ErrorResult:
    """Get a paper's OpenAlex work and the details the ARMM reads (no authors or grants yet)."""
    try:
        # The DOI is already resolved; fall back to the other DOIs when OpenAlex lacks it
        resolved_doi, resolved_alternate_dois, pyalex_work = (
            article.resolve_doi_and_get_open_alex_work(
                paper_doi=resolved_paper_doi,
                open_alex_token=open_alex_token,
                semantic_scholar_api_key=semantic_scholar_api_key,
                skip_semantic_scholar=True,
                fallback_dois=[paper_doi, *alternate_dois],
            )
        )
    except Exception as e:
        return types.ErrorResult(
            source=source,
            step="open-alex-work-lookup",
            identifier=paper_doi,
            error=str(e),
            traceback=traceback.format_exc(),
        )

    open_alex_results = article.process_article(
        paper_doi=resolved_doi,
        source=source,
        open_alex_token=open_alex_token,
        semantic_scholar_api_key=semantic_scholar_api_key,
        fetch_author_details=False,
        fetch_grant_details=False,
        existing_pyalex_work=pyalex_work,
        skip_semantic_scholar=True,
    )
    if isinstance(open_alex_results, types.ErrorResult):
        return open_alex_results

    # Every other DOI the paper is known by is stored as an alternate DOI
    open_alex_results.document_alternate_dois = resolved_alternate_dois

    return types.ExpandedRepositoryDocumentPair(
        source=source,
        paper_doi=paper_doi,
        paper_alternate_dois=alternate_dois,
        pyalex_work=pyalex_work,
        open_alex_results=open_alex_results,
    )


def _look_up_repository_for_matching(
    repo_parts: types.RepoParts,
    source: str,
    github_api_key: str,
) -> types.GitHubResultModels | types.ErrorResult:
    """Get a repository's metadata, README and commit count: what the ARMM reads."""
    return github.process_github_repo(
        source=source,
        repo_parts=repo_parts,
        github_api_key=github_api_key,
        fetch_repo_data=True,
        fetch_repo_languages=False,
        fetch_repo_readme=True,
        fetch_repo_contributors=False,
        fetch_repo_commits_count=True,
        fetch_repo_files=False,
    )


###############################################################################
# Stage two: what storage needs, for matches only (run on the same clusters)


# The only parts of an OpenAlex work that stage two reads
STAGE_TWO_WORK_FIELDS = ("authorships", "awards")


def _stage_two_work(pair: types.ExpandedRepositoryDocumentPair) -> dict[str, Any]:
    """Keep only the parts of a paper's OpenAlex work that stage two reads."""
    assert pair.pyalex_work is not None
    return {
        key: pair.pyalex_work[key] for key in STAGE_TWO_WORK_FIELDS if key in pair.pyalex_work
    }


def _complete_matched_paper(
    open_alex_results: types.OpenAlexResultModels,
    stage_two_work: dict[str, Any],
    source: str,
    open_alex_token: str,
    semantic_scholar_api_key: str,
) -> types.OpenAlexResultModels | types.ErrorResult:
    """Add the authors, institutions and grants to a matched paper's OpenAlex results."""
    return article.process_article(
        paper_doi=open_alex_results.document_model.doi,
        source=source,
        open_alex_token=open_alex_token,
        semantic_scholar_api_key=semantic_scholar_api_key,
        existing_pyalex_work=stage_two_work,
        existing_open_alex_results=open_alex_results,
    )


def _complete_matched_repository(
    github_results: types.GitHubResultModels,
    source: str,
    github_api_key: str,
) -> types.GitHubResultModels | types.ErrorResult:
    """Add the languages, contributors and files to a repository freshly fetched from GitHub."""
    return github.process_github_repo(
        source=source,
        repo_parts=types.RepoParts(
            host=github_results.code_host_model.name,
            owner=github_results.repository_model.owner,
            name=github_results.repository_model.name,
        ),
        github_api_key=github_api_key,
        # Already have these from stage one
        fetch_repo_data=False,
        fetch_repo_languages=True,
        fetch_repo_readme=False,
        fetch_repo_contributors=True,
        # Logins only; the batch looks each unique person up once (see below)
        fetch_contributor_profiles=False,
        fetch_repo_commits_count=False,
        fetch_repo_files=True,
        existing_github_results=github_results,
    )


def _look_up_contributor_profile(
    login: str,
    source: str,
    github_api_key: str,
) -> github.RepoContributorInfoSimple | types.ErrorResult:
    """Get one contributor's name and email from their GitHub profile."""
    try:
        return github._get_user_info_from_login(login=login, github_api_key=github_api_key)

    except Exception as e:
        return types.ErrorResult(
            source=source,
            step="contributor-profile-lookup",
            identifier=login,
            error=str(e),
            traceback=traceback.format_exc(),
        )


def _fill_contributor_profiles(
    repositories: dict[str, types.GitHubResultModels],
    look_up_profile_task: Any,
    cycled_github_tokens: GitHubTokensCycler,
    source: str,
    database_path: str | None,
) -> dict[str, int]:
    """Give every contributor of the repositories a name and email; return the counts.

    Each unique login is looked up at most once, and not at all if the database already holds
    that developer account. A contributor whose lookup fails is dropped from their repositories.
    """
    # One login per person (GitHub ignores case), with the first casing seen
    logins: dict[str, str] = {}
    for repository in repositories.values():
        for detail in repository.repository_contributor_details or []:
            username = detail.developer_account_model.username
            logins.setdefault(username.lower(), username)

    # Developer accounts already in the database need no lookup (a dry run has none)
    profiles: dict[str, tuple[str | None, str | None]] = {}
    if database_path is not None and logins:
        code_host_name = next(iter(repositories.values())).code_host_model.name
        profiles = db_utils.get_stored_developer_profiles(
            code_host=code_host_name, usernames=list(logins), database_path=database_path
        )
    to_look_up = {key: login for key, login in logins.items() if key not in profiles}

    print(f"Looking up {len(to_look_up)} contributor profiles on GitHub...")
    profile_futures = look_up_profile_task.map(
        login=list(to_look_up.values()),
        source=unmapped(source),
        github_api_key=[next(cycled_github_tokens) for _ in to_look_up],
    )
    profiles.update(
        {
            key: (profile.name, profile.email)
            for key, profile in _gather_results(
                list(to_look_up), profile_futures, "contributor profile lookup"
            ).items()
        }
    )

    # Rebuild each account so the name and email are normalized like any new account
    for repository in repositories.values():
        repository.repository_contributor_details = [
            types.RepositoryContributorDetails(
                developer_account_model=db_models.DeveloperAccount(
                    code_host_id=detail.developer_account_model.code_host_id,
                    username=detail.developer_account_model.username,
                    name=profiles[detail.developer_account_model.username.lower()][0],
                    email=profiles[detail.developer_account_model.username.lower()][1],
                ),
                repository_contributor_model=detail.repository_contributor_model,
            )
            for detail in repository.repository_contributor_details or []
            if detail.developer_account_model.username.lower() in profiles
        ]

    return {
        "contributor_logins": len(logins),
        "contributors_known": len(logins) - len(to_look_up),
        "contributors_looked_up": len(to_look_up),
        "contributors_failed": len(to_look_up)
        - len([key for key in to_look_up if key in profiles]),
    }


###############################################################################
# Clusters


def _get_cluster_kwargs(
    n_github_tokens: int,
    n_open_alex_tokens: int,
    gpu_workers: int,
    use_coiled: bool,
    coiled_region: str,
) -> tuple[dict, dict, dict]:
    """Return the OpenAlex, GitHub and GPU cluster settings, as in the snowball pipeline."""
    return (
        _get_open_alex_cluster_kwargs(n_open_alex_tokens, use_coiled, coiled_region),
        _get_github_cluster_kwargs(n_github_tokens, use_coiled, coiled_region),
        _get_basic_gpu_cluster_config(
            use_coiled=use_coiled, coiled_region=coiled_region, n_workers=gpu_workers
        ),
    )


def _get_gpu_environ() -> dict[str, str]:
    """Return the Hugging Face tokens the GPU workers need to download the models."""
    return {
        "HF_TOKEN": os.environ["HF_TOKEN"],
        "HF_AUTH_TOKEN": os.environ["HF_AUTH_TOKEN"],
    }


def _no_op() -> None:
    """Do nothing; calling it on a cluster only makes the cluster start."""


def _warm_up_clusters(
    n_github_tokens: int,
    n_open_alex_tokens: int,
    gpu_workers: int,
    coiled_region: str,
) -> None:
    """Start the OpenAlex, GitHub and GPU clusters before batch 0, one after another.

    The batches then find them running, because functions with the same name share a cluster.
    """
    open_alex_kwargs, github_kwargs, gpu_kwargs = _get_cluster_kwargs(
        n_github_tokens,
        n_open_alex_tokens,
        gpu_workers,
        use_coiled=True,
        coiled_region=coiled_region,
    )
    warm_up_tasks = [
        _wrap_func_with_coiled_prefect_task(
            _no_op,
            coiled_func_name=name,
            coiled_kwargs=kwargs,
            environ=environ,
            warmup_timeout_seconds=WARM_UP_TIMEOUT_SECONDS,
        )[0]
        for name, kwargs, environ in [
            ("open_alex_cluster", open_alex_kwargs, None),
            ("github_cluster", github_kwargs, None),
            ("gpu_cluster", gpu_kwargs, _get_gpu_environ()),
        ]
    ]
    print("Starting the OpenAlex, GitHub and GPU clusters...")
    with ThreadPoolExecutor(max_workers=len(warm_up_tasks)) as executor:
        for future in [executor.submit(warm_up_task) for warm_up_task in warm_up_tasks]:
            future.result()


###############################################################################
# One batch


@flow(log_prints=True, validate_parameters=False)
def _armm_inferred_source_flow(  # noqa: C901
    rows: list[dict],
    dataset_source_name: str,
    results_folder: Path,
    gpu_workers: int,
    database_path: str | None,
    use_coiled: bool,
    coiled_region: str,
    cycled_github_tokens: GitHubTokensCycler,
    open_alex_tokens: list[str],
    semantic_scholar_api_key: str,
    batch_index: int,
) -> dict[str, Any] | None:
    """Run one batch of rows; return the step counts, or None if stopped early.

    A step that fails as a whole (for example a GPU task) raises, which fails the batch; a pair
    that fails alone is skipped and recorded in the pair-errors file.

    With no `database_path` this is a dry run: it skips both database checks, the storage and
    the ADAMM, and writes its results to the dry-run folder it was given.
    """
    n_github_tokens = len(cycled_github_tokens)
    cycled_open_alex_tokens = itertools.cycle(open_alex_tokens)
    n_open_alex_tokens = len(open_alex_tokens)

    # Count this batch's API calls from a clean slate
    api_stats.take()

    # Preconstruct all wrapped tasks, on the same clusters as the snowball sampling pipeline
    open_alex_cluster_kwargs, github_cluster_kwargs, gpu_cluster_kwargs = _get_cluster_kwargs(
        n_github_tokens, n_open_alex_tokens, gpu_workers, use_coiled, coiled_region
    )
    resolve_doi_task = _wrap_func_with_coiled_prefect_task(
        _resolve_paper_doi,
        coiled_func_name="open_alex_cluster",
        coiled_kwargs=open_alex_cluster_kwargs,
    )
    look_up_paper_task = _wrap_func_with_coiled_prefect_task(
        _look_up_paper_for_matching,
        coiled_func_name="open_alex_cluster",
        coiled_kwargs=open_alex_cluster_kwargs,
    )
    look_up_repository_task = _wrap_func_with_coiled_prefect_task(
        _look_up_repository_for_matching,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    predict_task = _wrap_func_with_coiled_prefect_task(
        entity_matching.predict_article_repository_pairs,
        coiled_func_name="gpu_cluster",
        coiled_kwargs=gpu_cluster_kwargs,
        environ=_get_gpu_environ(),
    )
    complete_paper_task = _wrap_func_with_coiled_prefect_task(
        _complete_matched_paper,
        coiled_func_name="open_alex_cluster",
        coiled_kwargs=open_alex_cluster_kwargs,
    )
    complete_repository_task = _wrap_func_with_coiled_prefect_task(
        _complete_matched_repository,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    look_up_profile_task = _wrap_func_with_coiled_prefect_task(
        _look_up_contributor_profile,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    match_devs_and_researchers_task = _wrap_func_with_coiled_prefect_task(
        entity_matching.match_devs_and_researchers,
        coiled_func_name="gpu_cluster",
        coiled_kwargs=gpu_cluster_kwargs,
    )

    # Step 1: parse the links into pairs; unparseable links are dropped
    print("Parsing repository links...")
    pairs = code_host_parsing.filter_repo_paper_pairs(
        [
            types.BasicRepositoryDocumentPair(
                source=dataset_source_name,
                repo_url=row["github_link"],
                paper_doi=row["paper_doi"],
                paper_alternate_dois=row["alternate_dois"],
            )
            for row in rows
        ]
    ).successful_results

    # Step 2: early database check, before any API call is made for a pair
    if database_path is not None:
        print("Filtering out pairs already in the database...")
        pairs = db_utils.filter_stored_pairs(pairs=pairs, database_path=database_path)

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before lookups.")
        return None

    # Step 3: stage-one lookups, once per unique paper and repository, on both clusters at once
    # (a paper's first row gives the alternate DOIs it is looked up with)
    paper_alternate_dois: dict[str, list[str]] = {}
    for pair in pairs:
        paper_alternate_dois.setdefault(pair.paper_doi, pair.paper_alternate_dois or [])
    unique_repo_parts = {
        _typed_repository_key(pair): pair.repo_parts for pair in pairs if pair.repo_parts
    }

    # Repositories already stored (earlier batch, run or source) are rebuilt, not fetched
    stored_repositories: dict[str, types.GitHubResultModels] = {}
    if database_path is not None and unique_repo_parts:
        stored_repositories = db_utils.get_stored_repositories(
            code_host=next(iter(unique_repo_parts.values())).host,
            repositories=list(unique_repo_parts.values()),
            database_path=database_path,
        )
    # Repositories GitHub said do not exist (earlier batch or run) are not asked for again
    missing_repositories_file = results_folder / MISSING_REPOSITORIES_FILE_NAME
    missing_repositories: set[str] = set()
    if missing_repositories_file.exists():
        missing_repositories = set(pl.read_parquet(missing_repositories_file)["repository"])
    # Stored repositories are used as stored (README included); only new ones are fetched
    repos_to_look_up = {
        key: parts
        for key, parts in unique_repo_parts.items()
        if key not in stored_repositories and key not in missing_repositories
    }
    n_known_missing = len(missing_repositories & unique_repo_parts.keys())
    print(
        f"Looking up {len(repos_to_look_up)} repositories on GitHub "
        f"({len(stored_repositories)} more rebuilt from the database, "
        f"{n_known_missing} more known missing)..."
    )
    repository_futures = look_up_repository_task.map(
        repo_parts=list(repos_to_look_up.values()),
        source=unmapped(dataset_source_name),
        github_api_key=[next(cycled_github_tokens) for _ in repos_to_look_up],
    )

    # Every paper goes through Semantic Scholar, even one already stored, to catch a newer DOI
    print(f"Resolving {len(paper_alternate_dois)} paper DOIs with Semantic Scholar...")
    resolved_dois = _resolve_paper_dois_in_batches(
        list(paper_alternate_dois), semantic_scholar_api_key
    )
    if resolved_dois is None:
        resolved_dois = _gather_results(
            list(paper_alternate_dois),
            resolve_doi_task.map(
                paper_doi=list(paper_alternate_dois),
                source=unmapped(dataset_source_name),
                semantic_scholar_api_key=unmapped(semantic_scholar_api_key),
            ),
            "DOI resolution",
        )

    # Papers already stored (earlier batch, run or source) are rebuilt, not fetched
    stored_papers: dict[str, types.ExpandedRepositoryDocumentPair] = {}
    if database_path is not None and resolved_dois:
        stored_open_alex_results = db_utils.get_stored_papers(
            dois_by_paper={
                paper_doi: [resolved_doi, paper_doi, *paper_alternate_dois[paper_doi]]
                for paper_doi, resolved_doi in resolved_dois.items()
            },
            source=dataset_source_name,
            database_path=database_path,
        )
        stored_papers = {
            paper_doi: types.ExpandedRepositoryDocumentPair(
                source=dataset_source_name,
                paper_doi=paper_doi,
                paper_alternate_dois=paper_alternate_dois[paper_doi],
                open_alex_results=open_alex_results,
            )
            for paper_doi, open_alex_results in stored_open_alex_results.items()
        }
    # Stored papers are used as stored (title and abstract included); only new ones are fetched
    papers_to_look_up = [doi for doi in resolved_dois if doi not in stored_papers]
    print(
        f"Looking up {len(papers_to_look_up)} papers in OpenAlex "
        f"({len(stored_papers)} more rebuilt from the database)..."
    )
    paper_futures = look_up_paper_task.map(
        paper_doi=papers_to_look_up,
        resolved_paper_doi=[resolved_dois[doi] for doi in papers_to_look_up],
        alternate_dois=[paper_alternate_dois[doi] for doi in papers_to_look_up],
        source=unmapped(dataset_source_name),
        open_alex_token=[next(cycled_open_alex_tokens) for _ in papers_to_look_up],
        semantic_scholar_api_key=unmapped(semantic_scholar_api_key),
    )

    # Step 4: join the results back onto the pairs
    newly_missing: set[str] = set()
    looked_up_repositories = _gather_results(
        list(repos_to_look_up), repository_futures, "repository lookup", not_found=newly_missing
    )
    _append_rows_to_parquet(
        [{"repository": key} for key in sorted(newly_missing)], missing_repositories_file
    )
    pairs = _attach_results(
        pairs,
        papers={
            **stored_papers,
            **_gather_results(papers_to_look_up, paper_futures, "paper lookup"),
        },
        repositories={**stored_repositories, **looked_up_repositories},
    )
    lookup_api_stats = api_stats.take()

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before matching.")
        return None

    # Step 5: second database check, now with the resolved DOI and every alternate DOI, then
    # one pair per resolved (DOI, repository) because two rows can resolve to the same
    if database_path is not None:
        print("Filtering out resolved pairs already in the database...")
        pairs = db_utils.filter_stored_pairs(pairs=pairs, database_path=database_path)
    unique_pairs: dict[tuple[str, str], types.ExpandedRepositoryDocumentPair] = {}
    for pair in pairs:
        unique_pairs.setdefault(_stored_key(pair), pair)
    pairs = list(unique_pairs.values())

    # Step 6: score every pair with the ARMM on the GPU cluster
    print("Preparing for article-repository matching...")
    prepped_pairs = [(pair, _prep_pair_for_matching(pair)) for pair in pairs]
    prep_errors = [prep for _, prep in prepped_pairs if isinstance(prep, types.ErrorResult)]
    if prep_errors:
        _summarize_errors(prep_errors, "article-repository matching prep")
    scorable_pairs = [
        (pair, prep) for pair, prep in prepped_pairs if not isinstance(prep, types.ErrorResult)
    ]

    print(f"Scoring {len(scorable_pairs)} article-repository pairs...")
    # One task per GPU worker, so no GPU idles in a last round
    pair_batches = _balanced_lists(scorable_pairs, gpu_workers, weight=lambda _: 1)
    prediction_futures = predict_task.map(
        inference_ready_pairs=[[prep for _, prep in batch] for batch in pair_batches],
    )
    scored: list[
        tuple[types.ExpandedRepositoryDocumentPair, types.ArticleRepositoryPrediction]
    ] = []
    for pair_batch, future in zip(pair_batches, prediction_futures, strict=True):
        batch_predictions = future.result()
        if isinstance(batch_predictions, types.ErrorResult):
            raise BatchStepError(f"Scoring batch failed: {batch_predictions.error}")
        scored.extend(
            (pair, prediction)
            for (pair, _), prediction in zip(pair_batch, batch_predictions, strict=True)
        )

    # Every prediction is kept; the matches (any confidence) go on to storage
    prediction_rows = []
    matched_pairs = []
    for pair, prediction in scored:
        resolved_doi, repository_key = _stored_key(pair)
        prediction_rows.append(
            {
                "paper_doi": resolved_doi,
                "github_link": f"https://github.com/{repository_key}",
                "label": prediction.label,
                "confidence": prediction.confidence,
                "model_name": prediction.model_name,
                "model_version": prediction.model_version,
            }
        )
        if prediction.label == "match":
            pair.document_repository_link_metadata = types.DocumentRepositoryLinkMetadata(
                model_name=prediction.model_name,
                model_version=prediction.model_version,
                model_confidence=prediction.confidence,
            )
            matched_pairs.append(pair)
    print(f"{len(matched_pairs)} matches, {len(scored) - len(matched_pairs)} non-matches.")

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before stage-two lookups.")
        return None

    # Step 7: stage-two lookups for matches only, once per unique paper and repository
    # Papers rebuilt from the database keep their stored authors and grants
    papers_to_complete = {
        pair.paper_doi: pair for pair in matched_pairs if pair.paper_doi not in stored_papers
    }
    all_matched_papers = {pair.paper_doi for pair in matched_pairs}
    all_matched_repositories = {_typed_repository_key(pair): pair for pair in matched_pairs}
    # Repositories rebuilt from the database keep their stored details; fresh ones get a call
    repositories_to_complete = {
        key: pair.github_results
        for key, pair in all_matched_repositories.items()
        if key not in stored_repositories and pair.github_results is not None
    }
    print(
        f"Getting authors and grants for {len(papers_to_complete)} of "
        f"{len(all_matched_papers)} matched papers (the rest use their stored details)..."
    )
    completed_paper_futures = complete_paper_task.map(
        open_alex_results=[pair.open_alex_results for pair in papers_to_complete.values()],
        stage_two_work=[_stage_two_work(pair) for pair in papers_to_complete.values()],
        source=unmapped(dataset_source_name),
        open_alex_token=[next(cycled_open_alex_tokens) for _ in papers_to_complete],
        semantic_scholar_api_key=unmapped(semantic_scholar_api_key),
    )
    print(
        f"Getting languages, contributors and files for "
        f"{len(repositories_to_complete)} of {len(all_matched_repositories)} matched "
        f"repositories (the rest use their stored details)..."
    )
    completed_repository_futures = complete_repository_task.map(
        # The README stays here; stage two does not read it
        github_results=[
            replace(results, repository_readme_model=None)
            for results in repositories_to_complete.values()
        ],
        source=unmapped(dataset_source_name),
        github_api_key=[next(cycled_github_tokens) for _ in repositories_to_complete],
    )
    completed_repositories = {
        key: replace(
            results,
            repository_readme_model=repositories_to_complete[key].repository_readme_model,
        )
        for key, results in _gather_results(
            list(repositories_to_complete),
            completed_repository_futures,
            "matched repository lookup",
        ).items()
    }
    # Matched repositories rebuilt from the database keep their stored results as they are
    for key, pair in all_matched_repositories.items():
        if key not in repositories_to_complete and pair.github_results is not None:
            completed_repositories[key] = pair.github_results

    # Look up each unique contributor once for the whole batch and fill in their details
    contributor_counts = _fill_contributor_profiles(
        completed_repositories,
        look_up_profile_task=look_up_profile_task,
        cycled_github_tokens=cycled_github_tokens,
        source=dataset_source_name,
        database_path=database_path,
    )
    completed_papers = {
        doi: replace(papers_to_complete[doi], open_alex_results=results)
        for doi, results in _gather_results(
            list(papers_to_complete), completed_paper_futures, "matched paper lookup"
        ).items()
    }
    ready_for_storage = _attach_results(
        matched_pairs,
        papers={**stored_papers, **completed_papers},
        repositories=completed_repositories,
    )
    details_api_stats = api_stats.take()

    # Check for graceful shutdown before the results and storage are written
    if _shutdown_requested.is_set():
        print("Shutdown requested — skipping storage for this batch.")
        return None

    print("Storing prediction results...")
    _append_rows_to_parquet(
        [row for row in prediction_rows if row["label"] == "match"],
        results_folder / PREDICTIONS_FILE_NAME,
    )
    _append_rows_to_parquet(
        [row for row in prediction_rows if row["label"] != "match"],
        results_folder / NON_MATCH_PREDICTIONS_FILE_NAME,
    )
    # "completed" counts the matches whose stage-two lookups all worked, so a dry run shows it
    counts: dict[str, Any] = {
        "scored": len(scored),
        "matches": len(matched_pairs),
        "completed": len(ready_for_storage),
        "papers_reused_from_database": len(stored_papers),
        "papers_stage_two_skipped": len(all_matched_papers) - len(papers_to_complete),
        "repositories_reused_from_database": len(stored_repositories),
        "repositories_known_missing": n_known_missing,
        "repositories_stage_two_skipped": len(all_matched_repositories)
        - len(repositories_to_complete),
        **contributor_counts,
        "stored": 0,
        "api_stats": {"lookup": lookup_api_stats, "details": details_api_stats},
    }
    if database_path is None:
        return counts

    # Steps 8-9: store the matches and match developers and researchers (the ADAMM); each
    # group's ADAMM starts on the GPUs while the next group is still being stored
    print("Storing full details of article-repository pairs and matching developers...")
    dev_researcher_futures = []
    for group in _balanced_lists(
        ready_for_storage, ADAMM_TASKS_PER_GPU * gpu_workers, weight=_adamm_combinations
    ):
        stored_pairs: list[types.StoredRepositoryDocumentPair] = []
        for pair in group:
            # Pairs may share models, and storing a pair fills in the models' database IDs; a
            # pickle round trip copies them, where deepcopy breaks the SQLAlchemy state
            # (inserts NULLs)
            stored_pair = db_utils.store_full_details(
                pair=pickle.loads(pickle.dumps(pair)), database_path=database_path
            )
            if isinstance(stored_pair, types.ErrorResult):
                print(
                    f"Error storing full details for {stored_pair.identifier}: "
                    f"{stored_pair.error}"
                )
                # Only this pair is lost, so keep its reason in a file and go on with the batch
                resolved_doi, repository_key = _stored_key(pair)
                _append_rows_to_parquet(
                    [
                        {
                            "paper_doi": resolved_doi,
                            "github_link": f"https://github.com/{repository_key}",
                            "step": stored_pair.step,
                            "error": stored_pair.error,
                            "batch_index": batch_index,
                            "timestamp": datetime.now(UTC),
                        }
                    ],
                    results_folder / PAIR_ERRORS_FILE_NAME,
                )
            else:
                stored_pairs.append(stored_pair)
        counts["stored"] += len(stored_pairs)
        if stored_pairs:
            dev_researcher_futures.append(
                match_devs_and_researchers_task.submit(pairs=stored_pairs)
            )

    # Store the links once every group is stored, so database writes stay in one thread
    print("Storing developer-researcher links...")
    for future in dev_researcher_futures:
        for dev_researcher_result in future.result():
            if isinstance(dev_researcher_result, types.ErrorResult):
                print(
                    "Error matching dev-researcher link for "
                    f"{dev_researcher_result.identifier}: {dev_researcher_result.error}"
                )
            else:
                db_utils.store_dev_researcher_em_links(
                    pair=dev_researcher_result,
                    database_path=database_path,
                )

    return counts


###############################################################################
# Commands


@app.command()
def extract_links(
    source: str = typer.Argument(
        help=f"The source to extract links from, one of: {', '.join(sources.SOURCES)}.",
    ),
    output_path: str = typer.Argument(
        help="Where to write the parquet of paper_doi, alternate_dois and github_link.",
    ),
    use_coiled: bool = False,
    sample: int | None = None,
    coiled_region: str = extract.S3_COILED_REGION,
    fetch_workers: int = 64,
) -> None:
    """
    Find the GitHub links in one source's papers and write them to a parquet.

    `--sample N` keeps only N rows of the source's article list, for a pilot.
    """
    if source not in sources.SOURCES:
        raise typer.BadParameter(
            f"unknown source {source}; choose from {list(sources.SOURCES)}"
        )

    # Ignore prefect task introspection warnings
    os.environ["PREFECT_TASK_INTROSPECTION_WARN_THRESHOLD"] = "0"

    extract.extract_github_links(
        sources.SOURCES[source],
        output_path=output_path,
        use_coiled=use_coiled,
        sample=sample,
        coiled_region=coiled_region,
        fetch_workers=fetch_workers,
    )


def _load_semantic_scholar_api_key() -> str:
    """Read the Semantic Scholar API key from the environment, or fail with a clear message."""
    try:
        return os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    except KeyError as e:
        raise KeyError("Please set the SEMANTIC_SCHOLAR_API_KEY environment variable.") from e


def _read_unprocessed_links(
    links_parquet_file: str, processed_rows_file: Path, failed_rows_file: Path
) -> pl.DataFrame:
    """Read the links parquet, leaving out processed rows and rows that failed too often."""
    links_df = pl.read_parquet(links_parquet_file).select(
        "paper_doi", "alternate_dois", "github_link"
    )
    print(f"Found {len(links_df)} rows in parquet file.")
    if processed_rows_file.exists():
        processed_df = pl.read_parquet(processed_rows_file)
        links_df = links_df.join(processed_df, on=["paper_doi", "github_link"], how="anti")
        print(f"Skipped already-processed rows (from cache: {processed_rows_file}).")
    if failed_rows_file.exists():
        gave_up_df = (
            pl.read_parquet(failed_rows_file)
            .filter(pl.col("attempt") >= MAX_BATCH_ATTEMPTS)
            .select("paper_doi", "github_link")
        )
        n_before = len(links_df)
        links_df = links_df.join(gave_up_df, on=["paper_doi", "github_link"], how="anti")
        print(
            f"Skipped {n_before - len(links_df)} rows whose batch failed {MAX_BATCH_ATTEMPTS} "
            f"times (see {failed_rows_file})."
        )
    return links_df


def _record_failed_rows(
    row_batch: tuple[dict[str, Any], ...], error: str, batch_index: int, failed_rows_file: Path
) -> None:
    """Add a failed batch's rows to the failed-rows file, counting each row's attempts."""
    previous_attempts: dict[tuple[str, str], int] = {}
    if failed_rows_file.exists():
        previous_attempts = {
            (row["paper_doi"], row["github_link"]): row["attempt"]
            for row in pl.read_parquet(failed_rows_file).iter_rows(named=True)
        }
    _append_rows_to_parquet(
        [
            {
                "paper_doi": row["paper_doi"],
                "github_link": row["github_link"],
                "error": error,
                "attempt": previous_attempts.get((row["paper_doi"], row["github_link"]), 0) + 1,
                "batch_index": batch_index,
                "timestamp": datetime.now(UTC),
            }
            for row in row_batch
        ],
        failed_rows_file,
    )


def _adamm_combinations(pair: types.ExpandedRepositoryDocumentPair) -> int:
    """Count the developer-author combinations the ADAMM scores for a pair."""
    assert pair.github_results is not None
    assert pair.open_alex_results is not None
    return len(pair.github_results.repository_contributor_details or []) * len(
        pair.open_alex_results.researcher_details or []
    )


def _github_pacing_wait_seconds(
    n_requests: int, elapsed_seconds: float, n_tokens: int
) -> float:
    """Return the wait that keeps a batch's requests within a share of the hourly limit."""
    minimum_seconds = (
        n_requests
        * 3600
        / (GITHUB_PACING_SHARE * n_tokens * GITHUB_REQUESTS_PER_TOKEN_PER_HOUR)
    )
    return max(0.0, minimum_seconds - elapsed_seconds)


def _pace_github_requests(
    batch_index: int,
    api: dict[str, dict[str, dict[str, float]]],
    elapsed_seconds: float,
    n_tokens: int,
) -> None:
    """Wait out the rest of the time the batch's GitHub requests need to stay on pace."""
    n_requests = int(sum(stage.get("github", {}).get("requests", 0) for stage in api.values()))
    wait = _github_pacing_wait_seconds(n_requests, elapsed_seconds, n_tokens)
    print(
        f"Batch {batch_index} github pacing: {n_requests} requests, waited {wait:.0f} s "
        f"to stay under {GITHUB_PACING_SHARE:.0%} of the hourly quota"
    )
    _shutdown_requested.wait(wait)


def _pause_while_github_tokens_low(batch_index: int, github_tokens: list[str]) -> None:
    """Check every token's remaining requests, and wait for the resets of any that run low."""
    try:
        with ThreadPoolExecutor(max_workers=len(github_tokens)) as executor:
            limits = list(executor.map(github.get_core_rate_limit, github_tokens))
    except OSError as e:
        print(f"Batch {batch_index} github remaining: could not check the tokens ({e})")
        return

    lowest = min(limits, key=lambda rate_limit: rate_limit.remaining)
    print(
        f"Batch {batch_index} github remaining: lowest {lowest.remaining} of {lowest.limit}, "
        f"resets in {max(0.0, lowest.reset - time.time()) / 60:.0f} min"
    )
    low_resets = [
        rate_limit.reset
        for rate_limit in limits
        if rate_limit.remaining < GITHUB_PAUSE_BELOW_SHARE * rate_limit.limit
    ]
    if low_resets:
        wait = max(0.0, max(low_resets) - time.time())
        print(
            f"Batch {batch_index} github pause: {len(low_resets)} tokens under "
            f"{GITHUB_PAUSE_BELOW_SHARE:.0%} of the hourly quota, waiting {wait / 60:.0f} min "
            "for the reset"
        )
        _shutdown_requested.wait(wait)


def _process_row_batches(
    row_batches: list[tuple[dict[str, Any], ...]],
    dataset_source_name: str,
    results_folder: Path,
    processed_rows_file: Path,
    gpu_workers: int,
    database_path: str | None,
    use_coiled: bool,
    coiled_region: str,
    cycled_github_tokens: GitHubTokensCycler,
    open_alex_tokens: list[str],
    semantic_scholar_api_key: str,
    github_tokens_file: str,
) -> None:
    """Run the flow over each batch of rows, recording each as processed or failed."""
    failed_rows_file = results_folder / FAILED_ROWS_FILE_NAME
    consecutive_failed_batches = 0
    for batch_index, row_batch in enumerate(tqdm(row_batches, desc="Row Batches")):
        batch_start = time.monotonic()
        # Stays None unless the flow finishes, so a stopped or failed batch is not processed
        batch_counts: dict[str, Any] | None = None
        batch_api_stats: dict[str, dict[str, dict[str, float]]] = {}

        try:
            # Start the flow
            batch_counts = _armm_inferred_source_flow(
                rows=list(row_batch),
                dataset_source_name=dataset_source_name,
                results_folder=results_folder,
                gpu_workers=gpu_workers,
                database_path=database_path,
                use_coiled=use_coiled,
                coiled_region=coiled_region,
                cycled_github_tokens=cycled_github_tokens,
                open_alex_tokens=open_alex_tokens,
                semantic_scholar_api_key=semantic_scholar_api_key,
                batch_index=batch_index,
            )
            # Print the API stats on their own line, as JSON the timing script can parse
            if batch_counts is not None and (api := batch_counts.pop("api_stats", None)):
                batch_api_stats = api
                print(f"Batch {batch_index} api stats: {json.dumps(api)}")
            print(f"Batch {batch_index} counts: {batch_counts}")

        except github.GitHubRateLimitAbortError as e:
            # Leave the batch unrecorded so a rerun redoes it, and stop the whole run
            print(f"Stopping the run on batch {batch_index}: {e}")
            raise

        except Exception as e:
            print(f"Something went wrong processing row batch {batch_index}.")
            print("Error:", str(e))
            print(traceback.format_exc())
            _record_failed_rows(row_batch, str(e), batch_index, failed_rows_file)
            consecutive_failed_batches += 1
            if consecutive_failed_batches >= MAX_CONSECUTIVE_FAILED_BATCHES:
                message = f"{consecutive_failed_batches} failed batches in a row"
                print(f"Stopping the run on batch {batch_index}: {message}")
                raise RuntimeError(message) from e

        # Rows reach the processed file only once the batch's storage is done
        if batch_counts is not None:
            consecutive_failed_batches = 0
            _append_rows_to_parquet(
                [
                    {"paper_doi": row["paper_doi"], "github_link": row["github_link"]}
                    for row in row_batch
                ],
                processed_rows_file,
            )

        time.sleep(1)

        # Keep the run within the GitHub quota: pace the batch, then pause if a token runs low
        if batch_index < len(row_batches) - 1:
            github_tokens = list(load_gh_tokens(github_tokens_file, report_expired=False))
            _pace_github_requests(
                batch_index, batch_api_stats, time.monotonic() - batch_start, len(github_tokens)
            )
            _pause_while_github_tokens_low(batch_index, github_tokens)

        if _shutdown_requested.is_set():
            print("Shutdown requested — exiting after completing current batch.")
            break


@app.command()
def ingest(
    links_parquet_file: str = typer.Argument(
        help=(
            "Path to a parquet file with 'paper_doi', 'alternate_dois' (a list of strings) "
            "and 'github_link' columns, one row per paper-repository pair."
        ),
    ),
    dataset_source_name: str = typer.Argument(
        help=(
            "The dataset source to store the pairs under, for example 'armm-inferred-pmc'. "
            "The RS-Graph version is added to the end."
        ),
    ),
    database_path: str | None = typer.Argument(
        None,
        help="Path to the SQLite database file to use. Not needed with --dry-run.",
    ),
    batch_size: int = 500,
    # Four GPU machines keep the model steps short next to the API lookups
    gpu_workers: int = 4,
    use_coiled: bool = False,
    coiled_region: str = "us-west-2",
    github_tokens_file: str = DEFAULT_GITHUB_TOKENS_FILE,
    open_alex_tokens_file: str = DEFAULT_OPEN_ALEX_TOKENS_FILE,
    results_dir: Path = RESULTS_DIR,
    source_version: str = rs_graph_version,
    dry_run: bool = False,
) -> None:
    """
    Ingest the paper-repository pairs the ARMM says match.

    Reads a parquet file of paper DOIs and GitHub links, looks up what the ARMM needs, skips
    pairs already in the database, scores the rest with the ARMM, stores every match with its
    confidence, and runs the author-developer matching on what was stored.
    """
    if dry_run:
        # No database means every database check and write is skipped
        database_path = None
    elif database_path is None:
        raise typer.BadParameter("give a database_path, or pass --dry-run to run without one")

    # Install graceful shutdown handler
    signal.signal(signal.SIGINT, _handle_sigint)

    # Load environment variables
    load_dotenv()

    # Get open alex tokens
    open_alex_tokens = _load_open_alex_tokens(open_alex_tokens_file)

    # Get semantic scholar API key
    semantic_scholar_api_key = _load_semantic_scholar_api_key()

    # Ignore prefect task introspection warnings
    os.environ["PREFECT_TASK_INTROSPECTION_WARN_THRESHOLD"] = "0"

    # Get an infinite cycle of github tokens
    cycled_github_tokens = GitHubTokensCycler(gh_tokens_file=github_tokens_file)

    # A dry run keeps its results apart, so a real run later starts clean
    # A pinned source_version keeps the name fixed across commits, so a stopped run resumes
    versioned_source_name = f"{dataset_source_name}-v{source_version}"
    results_folder = results_dir / versioned_source_name
    if dry_run:
        results_folder = results_folder / DRY_RUN_FOLDER_NAME
    processed_rows_file = results_folder / PROCESSED_ROWS_FILE_NAME

    # Print dataset and coiled status
    print("-" * 80)
    print("Pipeline Options:")
    print(f"Links Parquet File: {links_parquet_file}")
    print(f"Dataset Source Name: {versioned_source_name}")
    print(f"Database Path: {database_path}")
    print(f"Dry Run: {dry_run}")
    print(f"Results Folder: {results_folder}")
    print(f"Use Coiled: {use_coiled}")
    print(f"Coiled Region: {coiled_region}")
    print(f"GPU Workers: {gpu_workers}")
    print(f"GitHub Token Count: {len(cycled_github_tokens)}")
    print(f"Open Alex Token Count: {len(open_alex_tokens)}")
    print("-" * 80)

    # Read the links and skip the rows a prior run of this source already processed
    links_df = _read_unprocessed_links(
        links_parquet_file, processed_rows_file, results_folder / FAILED_ROWS_FILE_NAME
    )

    # Iter over rows in batches
    row_batches = list(itertools.batched(links_df.to_dicts(), batch_size))
    print(f"Processing {len(links_df)} rows in {len(row_batches)} batches...")
    # Shut this run's Coiled clusters down however the loop ends
    try:
        # Start all three clusters before batch 0, one after another (coiled runs them in turn)
        if use_coiled and row_batches:
            _warm_up_clusters(
                n_github_tokens=len(cycled_github_tokens),
                n_open_alex_tokens=len(open_alex_tokens),
                gpu_workers=gpu_workers,
                coiled_region=coiled_region,
            )

        _process_row_batches(
            row_batches=row_batches,
            dataset_source_name=versioned_source_name,
            results_folder=results_folder,
            processed_rows_file=processed_rows_file,
            gpu_workers=gpu_workers,
            database_path=database_path,
            use_coiled=use_coiled,
            coiled_region=coiled_region,
            cycled_github_tokens=cycled_github_tokens,
            open_alex_tokens=open_alex_tokens,
            semantic_scholar_api_key=semantic_scholar_api_key,
            github_tokens_file=github_tokens_file,
        )
    finally:
        _close_coiled_clusters()


###############################################################################


def main() -> None:
    app()


if __name__ == "__main__":
    app()
