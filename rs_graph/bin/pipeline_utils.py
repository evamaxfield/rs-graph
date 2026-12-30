#!/usr/bin/env python

import itertools
import math
import os
import signal
import threading
import traceback
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, overload

import coiled
import polars as pl
import yaml
from gh_tokens_loader import GitHubTokensCycler
from prefect import Task, task, unmapped
from prefect.cache_policies import NO_CACHE

from rs_graph import types
from rs_graph.db import models as db_models
from rs_graph.db import utils as db_utils
from rs_graph.enrichment import article, github
from rs_graph.utils import api_stats

###############################################################################

DEFAULT_RESULTS_DIR = Path("processing-results")
DEFAULT_GITHUB_TOKENS_FILE = ".github-tokens.yml"
DEFAULT_OPEN_ALEX_TOKENS_FILE = ".open-alex-tokens.yml"
DEFAULT_ELSEVIER_API_KEYS_FILE = ".elsevier-api-keys.yml"
DEFAULT_ERRORS_CACHE_FILE = DEFAULT_RESULTS_DIR / "errors-cache.parquet"
WARM_UP_TIMEOUT_SECONDS = 1800

# t4g.xlarge has 4 vCPUs: 2 threads each for I/O-bound API calls, 1 each for CPU-bound work
API_THREADS_PER_MACHINE = 8
CPU_THREADS_PER_MACHINE = 4
# One t4g.2xlarge (8 vCPUs, 2 threads each) per OpenAlex key, so the per-process throttle keeps
# each key near 27 requests per second on average (see enrichment/article.py)
OPEN_ALEX_VM_TYPE = "t4g.2xlarge"
OPEN_ALEX_CONCURRENT_REQUESTS_PER_KEY = 16
GITHUB_CONCURRENT_REQUESTS_PER_TOKEN = 3

###############################################################################


def _append_rows_to_parquet(rows: list[dict], path: Path) -> None:
    """Add rows to a parquet file, creating it (and its folder) on the first call."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_rows = pl.DataFrame(rows)
    if path.exists():
        new_rows = pl.concat([pl.read_parquet(path), new_rows], how="vertical_relaxed")
    new_rows.write_parquet(path)


def _batched_lists[T](items: list[T], size: int) -> list[list[T]]:
    """Split items into consecutive lists of at most size items."""
    return [list(group) for group in itertools.batched(items, size)]


def _balanced_lists[T](
    items: list[T], n_lists: int, weight: Callable[[T], int]
) -> list[list[T]]:
    """Split items into at most n_lists lists of near-equal total weight."""
    lists: list[list[T]] = [[] for _ in range(n_lists)]
    totals = [0] * n_lists
    for item in sorted(items, key=weight, reverse=True):
        lightest = totals.index(min(totals))
        lists[lightest].append(item)
        totals[lightest] += weight(item)
    return [group for group in lists if group]


def _get_small_cpu_api_cluster(
    concurrent_tasks: int,
    use_coiled: bool,
    coiled_region: str,
    keepalive: str = "5m",
    host_setup_script: str | None = None,
    threads_per_machine: int = API_THREADS_PER_MACHINE,
    vm_type: str = "t4g.xlarge",
) -> dict:
    n_machines = math.ceil(concurrent_tasks / threads_per_machine)
    return {
        "keepalive": keepalive,
        "vm_type": vm_type,
        # Fixed [min, max] fleet: a single number let Coiled shut idle workers down for good
        "n_workers": [n_machines] * 2,
        # Spread the tasks evenly, so the fleet runs about `concurrent_tasks` threads
        "threads_per_worker": math.ceil(concurrent_tasks / n_machines),
        "spot_policy": "spot_with_fallback",
        "local": not use_coiled,
        "region": coiled_region,
        "extra_kwargs": {
            "host_setup_script": host_setup_script,
        },
    }


def _get_open_alex_cluster_kwargs(
    n_open_alex_tokens: int, use_coiled: bool, coiled_region: str
) -> dict:
    return _get_small_cpu_api_cluster(
        concurrent_tasks=n_open_alex_tokens * OPEN_ALEX_CONCURRENT_REQUESTS_PER_KEY,
        use_coiled=use_coiled,
        coiled_region=coiled_region,
        threads_per_machine=OPEN_ALEX_CONCURRENT_REQUESTS_PER_KEY,
        vm_type=OPEN_ALEX_VM_TYPE,
    )


def _get_github_cluster_kwargs(
    n_github_tokens: int, use_coiled: bool, coiled_region: str
) -> dict:
    return _get_small_cpu_api_cluster(
        concurrent_tasks=n_github_tokens * GITHUB_CONCURRENT_REQUESTS_PER_TOKEN,
        use_coiled=use_coiled,
        coiled_region=coiled_region,
    )


def _get_basic_gpu_cluster_config(
    use_coiled: bool,
    coiled_region: str,
    keepalive: str = "2m",
    n_workers: int = 6,
) -> dict:
    return {
        "keepalive": keepalive,
        "idle_timeout": "30 minutes",
        "vm_type": "g4dn.xlarge",
        # Fixed (non-adaptive) fleet: keep GPUs always-on rather than autoscaling.
        # Repeated spin-up/down costs money and adds scale-up lag at the start of
        # each matching phase; a steady fleet avoids both.
        "n_workers": [n_workers, n_workers],
        "spot_policy": "spot_with_fallback",
        "local": not use_coiled,
        "region": coiled_region,
    }


# Every coiled function this process built, so its clusters can be shut down at the end
_COILED_FUNCTIONS: list[Any] = []


def _close_coiled_clusters() -> None:
    """Shut down the Coiled clusters this process built, not others by name."""
    for coiled_func in _COILED_FUNCTIONS:
        # Functions sharing a name share one cluster, and reading `.cluster` remakes a
        # closed or missing one, so only close clusters that are still live
        status = coiled_func.cluster_status
        if status is not None and status not in coiled.v2.cluster.TERMINATING_STATES:
            try:
                coiled_func.cluster.close()
            except Exception as error:
                print(f"Could not close Coiled cluster {coiled_func._name}: {error}")
    _COILED_FUNCTIONS.clear()


@overload
def _wrap_func_with_coiled_prefect_task(
    func: Callable,
    prefect_kwargs: dict[str, Any] | None = ...,
    coiled_func_name: str | None = ...,
    coiled_kwargs: dict[str, Any] | None = ...,
    environ: dict[str, str] | None = ...,
    timeout_seconds: int = ...,
    *,
    warmup_timeout_seconds: None = ...,
) -> Task: ...


@overload
def _wrap_func_with_coiled_prefect_task(
    func: Callable,
    prefect_kwargs: dict[str, Any] | None = ...,
    coiled_func_name: str | None = ...,
    coiled_kwargs: dict[str, Any] | None = ...,
    environ: dict[str, str] | None = ...,
    timeout_seconds: int = ...,
    *,
    warmup_timeout_seconds: int,
) -> tuple[Task, Task]: ...


def _wrap_func_with_coiled_prefect_task(
    func: Callable,
    prefect_kwargs: dict[str, Any] | None = None,
    coiled_func_name: str | None = None,
    coiled_kwargs: dict[str, Any] | None = None,
    environ: dict[str, str] | None = None,
    timeout_seconds: int = 1200,  # 20 minutes
    *,
    warmup_timeout_seconds: int | None = None,
) -> Task | tuple[Task, Task]:
    if coiled_kwargs is None:
        coiled_kwargs = {}
    if prefect_kwargs is None:
        prefect_kwargs = {}

    # Create the coiled function once — all Prefect task wrappers call this
    # same object so they share the same cluster.
    @coiled.function(
        **coiled_kwargs,
        name=coiled_func_name if coiled_func_name is not None else func.__name__,  # type: ignore[attr-defined]
        environ=environ,
    )
    def coiled_func(*args, **kwargs):
        # Count this task's API calls on the worker and send them back with the result
        with api_stats.collect() as stats:
            return func(*args, **kwargs), stats

    _COILED_FUNCTIONS.append(coiled_func)

    def _run_and_keep_api_stats(*args, **kwargs):
        # pure=False makes Dask name the task with a UUID, not by pickling the arguments
        result, stats = coiled_func.submit(*args, pure=False, **kwargs).result()
        api_stats.merge(stats)
        return result

    @task(
        **prefect_kwargs,
        name=func.__name__,  # type: ignore[attr-defined]
        log_prints=True,
        timeout_seconds=timeout_seconds,
        cache_policy=NO_CACHE,  # Inputs are large and never reused
    )
    def normal_task(*args, **kwargs):
        return _run_and_keep_api_stats(*args, **kwargs)

    if warmup_timeout_seconds is not None:

        @task(
            **prefect_kwargs,
            name=func.__name__,  # type: ignore[attr-defined]
            log_prints=True,
            timeout_seconds=warmup_timeout_seconds,
            cache_policy=NO_CACHE,  # Inputs are large and never reused
        )
        def warmup_task(*args, **kwargs):
            return _run_and_keep_api_stats(*args, **kwargs)

        return warmup_task, normal_task

    return normal_task


def _load_open_alex_tokens(
    open_alex_tokens_file: str,
) -> list[str]:
    # Load tokens
    try:
        with open(open_alex_tokens_file) as f:
            tokens_file = yaml.safe_load(f)

    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Open Alex tokens file not found at path: {open_alex_tokens_file}"
        ) from e

    # Get tokens
    tokens_dict = tokens_file["tokens"]
    return [token_details["token"] for _user, token_details in tokens_dict.items()]


def _load_elsevier_api_keys(
    elsevier_api_keys_file: str,
) -> list[str]:
    # Load tokens
    try:
        with open(elsevier_api_keys_file) as f:
            tokens_file = yaml.safe_load(f)

    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Elsevier tokens file not found at path: {elsevier_api_keys_file}"
        ) from e

    # Get tokens
    tokens_list = tokens_file["keys"].values()

    return tokens_list


###############################################################################
# Graceful shutdown


# Event used to signal a graceful shutdown on keyboard interrupt.
# When set, the pipeline will finish any in-progress critical storage
# and exit at the next safe point.
_shutdown_requested = threading.Event()


def _handle_sigint(signum: int, frame: object) -> None:
    if _shutdown_requested.is_set():
        # Second interrupt — restore default handler and re-raise to force quit
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
    _shutdown_requested.set()
    print(
        "\nInterrupt received. Will exit at next safe point "
        "(before article-repo storage or after author-developer storage). "
        "Press Ctrl+C again to force quit."
    )


###############################################################################
# Shared batch helpers


def _summarize_errors(errors: list[types.ErrorResult], label: str) -> None:
    """Print a structured summary of errors grouped by step and error type."""
    print(f"WARNING: {len(errors)} errored {label} results.")

    # Group by step
    step_groups: dict[str, list[types.ErrorResult]] = {}
    for err in errors:
        step_groups.setdefault(err.step, []).append(err)

    for step, step_errors in step_groups.items():
        print(f"  step='{step}': {len(step_errors)} errors")
        # Count by error type (first line of error string, before ':')
        error_types = Counter(
            err.error.split("\n")[0].split(":")[0].strip() for err in step_errors
        )
        for error_type, count in error_types.most_common():
            print(f"    {error_type}: {count}")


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
# Stage two: what storage needs, for matches only (run on the same clusters)


# The only parts of an OpenAlex work that stage two reads
STAGE_TWO_WORK_FIELDS = ("authorships", "awards")


def _stage_two_work(pyalex_work: dict | None) -> dict[str, Any]:
    """Keep only the parts of a paper's OpenAlex work that stage two reads."""
    assert pyalex_work is not None
    return {key: pyalex_work[key] for key in STAGE_TWO_WORK_FIELDS if key in pyalex_work}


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
