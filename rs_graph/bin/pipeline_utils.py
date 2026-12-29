#!/usr/bin/env python

import itertools
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, overload

import coiled
import polars as pl
import yaml
from prefect import Task, task
from prefect.cache_policies import NO_CACHE

from rs_graph import types
from rs_graph.enrichment import github
from rs_graph.utils import api_stats

###############################################################################

DEFAULT_RESULTS_DIR = Path("processing-results")
DEFAULT_GITHUB_TOKENS_FILE = ".github-tokens.yml"
DEFAULT_OPEN_ALEX_TOKENS_FILE = ".open-alex-tokens.yml"
DEFAULT_ELSEVIER_API_KEYS_FILE = ".elsevier-api-keys.yml"
DEFAULT_ERRORS_CACHE_FILE = DEFAULT_RESULTS_DIR / "errors-cache.parquet"

# t4g.xlarge has 4 vCPUs: 2 threads each for I/O-bound API calls, 1 each for CPU-bound work
API_THREADS_PER_MACHINE = 8
CPU_THREADS_PER_MACHINE = 4
# One t4g.2xlarge (8 vCPUs, 2 threads each) per OpenAlex key, so a key's requests share one
# process and its 27 requests per second throttle (see enrichment/article.py)
OPEN_ALEX_VM_TYPE = "t4g.2xlarge"
OPEN_ALEX_CONCURRENT_REQUESTS_PER_KEY = 16
GITHUB_CONCURRENT_REQUESTS_PER_TOKEN = 3

###############################################################################


def _raise_if_github_rate_limit_abort(results: Iterable[Any]) -> None:
    """Stop the run if any error result (alone or in a list) is a too-long GitHub wait."""
    for result in results:
        for item in result if isinstance(result, list) else [result]:
            if (
                isinstance(item, types.ErrorResult)
                and github.GitHubRateLimitAbortError.__name__ in item.traceback
            ):
                raise github.GitHubRateLimitAbortError(f"{item.identifier}: {item.error}")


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
    """Size the OpenAlex cluster for OPEN_ALEX_CONCURRENT_REQUESTS_PER_KEY requests per key."""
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
    """Size the GitHub cluster for GITHUB_CONCURRENT_REQUESTS_PER_TOKEN requests per token."""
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
