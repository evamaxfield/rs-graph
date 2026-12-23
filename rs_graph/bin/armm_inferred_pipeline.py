#!/usr/bin/env python

"""Find GitHub links in preprint text and score them with the ARMM, one source at a time.

This is the command line for the `armm_inferred` sources (see
`rs_graph/sources/armm_inferred/README.md`). One command runs the whole pipeline for each source
named, in four stages, each of which writes its results to disk in small chunks as they finish:

1. **fetch**: read each paper and find its GitHub links. Sources that read from the AWS paper
   buckets (PMC, arXiv, bioRxiv, medRxiv) run this on Coiled CPU workers in `us-east-1`; the
   others run it on this machine, one chunk at a time, to respect their rate limits.
2. **lookups**: clean links into pairs, find DOIs, check RS-Graph, fetch OpenAlex and GitHub
   data. Always on this machine, because it uses your tokens and a shared on-disk cache.
3. **score**: run the ARMM over each pair's text, on Coiled GPU workers.
4. **finish**: merge the scores into `results.parquet` and write `manifest.json`.

The Mac is the Coiled client and must stay connected. If it disconnects, run the same command
again: finished chunks are skipped, lookups come from the cache, and only the unfinished chunks
are redone. `--use-coiled` off runs everything on this machine, which is how the sample and the
offline checks run.
"""

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Protocol

import polars as pl
import typer
from dotenv import load_dotenv
from prefect import flow
from prefect.futures import wait
from prefect.task_runners import ThreadPoolTaskRunner
from sci_soft_models import binary_article_repo_em

from rs_graph.bin.pipeline_utils import (
    DEFAULT_GITHUB_TOKENS_FILE,
    DEFAULT_OPEN_ALEX_TOKENS_FILE,
    _get_basic_gpu_cluster_config,
    _get_small_cpu_api_cluster,
    _wrap_func_with_coiled_prefect_task,
)
from rs_graph.sources.armm_inferred import (
    api_cache,
    enrich,
    extract,
    run_layout,
    sample_frames,
    scoring,
    sources,
)
from rs_graph.sources.armm_inferred.run_layout import RunFolder

###############################################################################

app = typer.Typer(rich_markup_mode=None, pretty_exceptions_enable=False)

# How many linking articles one lookup chunk holds (about 2,000 pairs)
LOOKUP_CHUNK_ARTICLES = 1000
# How many texts one scoring chunk holds
SCORE_CHUNK_TEXTS = 5000
# The paper buckets are in us-east-1, so same-region reads are free and fast
DEFAULT_COILED_REGION = "us-east-1"
FETCH_TASK_TIMEOUT_SECONDS = 2 * 3600
SCORE_TASK_TIMEOUT_SECONDS = 3600
# How often to check which running chunks have finished
POLL_SECONDS = 10
# Prefect runs each submitted task in a thread; this bounds the threads of the flow
MAX_IN_FLIGHT_CHUNKS = 128
# Hugging Face keys the GPU workers need to download the ARMM, if they are set
HUGGING_FACE_ENVIRONMENT_VARIABLES = ("HF_TOKEN", "HF_AUTH_TOKEN")
RESULTS_FILE_NAME = "results.parquet"
MANIFEST_FILE_NAME = "manifest.json"


class _SubmitsChunks(Protocol):
    """What `_run_chunks` needs from a Prefect task: a `submit` that starts one chunk."""

    def submit(self, **arguments: Any) -> Any: ...


class Stage(StrEnum):
    """The pipeline's stages, in order; `--until` stops after one."""

    FETCH = "fetch"
    LOOKUPS = "lookups"
    SCORE = "score"
    FINISH = "finish"


STAGE_ORDER = list(Stage)
# Prefect's default thread pool is about the machine's core count, far fewer than the chunks we
# keep running at once on Coiled. (Typed Any because Prefect's overloads reject the generic.)
TASK_RUNNER: Any = ThreadPoolTaskRunner(max_workers=MAX_IN_FLIGHT_CHUNKS)

###############################################################################
# Small helpers


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a git command in the repository and return its result."""
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)


def _check_code_is_committed() -> str:
    """Return the current commit, or stop if the code Coiled would copy has uncommitted changes.

    Coiled copies this machine's Python environment, including the editable rs-graph install and
    its uncommitted edits, so a dirty tree would make the run impossible to reproduce.
    """
    if _git("diff", "--quiet", "HEAD", "--", "rs_graph", "pyproject.toml").returncode != 0:
        raise RuntimeError(
            "rs_graph/ or pyproject.toml has uncommitted changes; commit them, "
            "or pass --allow-dirty to run anyway."
        )
    return _git("rev-parse", "HEAD").stdout.strip()


def _chunks_still_to_do(
    folder: RunFolder, tables: tuple[str, ...], chunks: dict[str, Any]
) -> dict[str, Any]:
    """Return the chunks without a finished marker file, so a rerun skips finished work."""
    finished = folder.finished_chunks(tables)
    return {name: chunk for name, chunk in chunks.items() if name not in finished}


def _run_chunks(
    task: _SubmitsChunks,
    todo: dict[str, dict[str, Any]],
    max_in_flight: int,
    on_result: Callable[[str, Any], None],
) -> int:
    """Run `task(**arguments)` for each chunk, `max_in_flight` at a time; return failures.

    Each result goes to `on_result` as soon as its chunk finishes, so a disconnect loses just
    the chunks still running. A chunk that raises is counted and left unwritten, so the next run
    redoes it.
    """
    waiting = iter(todo.items())
    running: dict[Any, str] = {}
    n_failed = 0
    while True:
        while len(running) < max_in_flight and (item := next(waiting, None)) is not None:
            name, arguments = item
            running[task.submit(**arguments)] = name
        if not running:
            return n_failed
        for future in wait(list(running), timeout=POLL_SECONDS).done:
            name = running.pop(future)
            try:
                on_result(name, future.result())
            except Exception as error:
                print(f"{name} failed, redone next run: {api_cache.error_text(error)}")
                n_failed += 1


###############################################################################
# Stage 0: the frame


def _read_or_build_frame(
    source: extract.Source, folder: RunFolder, sample: bool, limit: int | None
) -> pl.DataFrame:
    """Return the source's frame (one row per article or tar), saving it on the first run.

    Saved once so every rerun cuts the same chunks, whatever the source listing does later.
    """
    path = folder.path("frame", "frame")
    if path.exists():
        return pl.read_parquet(path)
    if sample:
        frame = sample_frames.SAMPLE_FRAMES[source.name]()
    else:
        frame = source.list_articles(extract.DATA_ROOT / source.data_folder / "cache")
    frame = frame.with_columns(pl.col("article_id").cast(pl.String))
    if limit is not None:
        frame = frame.head(limit)
    folder.write_table("frame", "frame", frame)
    return frame


###############################################################################
# Stage 1: fetch


def _fetch_stage(
    source: extract.Source,
    folder: RunFolder,
    chunks: dict[str, pl.DataFrame],
    use_coiled: bool,
    coiled_region: str,
    fetch_workers: int,
) -> int:
    """Read every unfinished chunk's papers; return how many chunks failed."""
    todo = _chunks_still_to_do(folder, run_layout.FETCH_STAGE_TABLES, chunks)
    print(
        f"{source.name} fetch: {len(chunks) - len(todo)} of {len(chunks)} chunks already done"
    )
    if not todo:
        return 0
    # Sources that read from their own servers run one chunk at a time on this machine, because
    # their rate limits only hold inside one process
    on_coiled = use_coiled and source.reads_from_s3
    n_workers = fetch_workers if on_coiled else 1
    fetch_task = _wrap_func_with_coiled_prefect_task(
        sources.fetch_chunk,
        coiled_func_name=f"armm-fetch-{source.name}",
        coiled_kwargs=_get_small_cpu_api_cluster(
            n_workers=n_workers, use_coiled=on_coiled, coiled_region=coiled_region
        ),
        timeout_seconds=FETCH_TASK_TIMEOUT_SECONDS,
    )
    return _run_chunks(
        fetch_task,
        {name: {"source_name": source.name, "chunk": chunk} for name, chunk in todo.items()},
        max_in_flight=n_workers,
        on_result=lambda name, tables: folder.write_chunk(
            run_layout.FETCH_STAGE_TABLES, name, tables
        ),
    )


###############################################################################
# Stage 2: lookups (DOIs, RS-Graph check, OpenAlex, GitHub), on this machine


def _lookup_chunks(folder: RunFolder, chunk_articles: int) -> dict[str, pl.DataFrame]:
    """Group the articles that have links into lookup chunks, named by their position.

    Names come from the finished fetch tables, which is why lookups only start once every fetch
    chunk is done: a partial fetch would give the same chunk a different name next time.
    """
    return run_layout.split_into_chunks(
        folder.read_table(run_layout.ARTICLES_WITH_LINKS), chunk_articles
    )


def _lookup_stage(
    source: extract.Source,
    folder: RunFolder,
    settings: enrich.EnrichSettings,
    chunk_articles: int,
) -> None:
    """Look up each unfinished chunk's DOIs, repositories and ARMM texts, in turn."""
    linking_chunks = _lookup_chunks(folder, chunk_articles)
    todo = _chunks_still_to_do(folder, run_layout.LOOKUP_STAGE_TABLES, linking_chunks)
    print(
        f"{source.name} lookups: {len(linking_chunks) - len(todo)} of "
        f"{len(linking_chunks)} chunks already done"
    )
    if not todo:
        return
    links_df = folder.read_table(run_layout.LINKS)
    fetch_df = folder.read_table(run_layout.FETCH)
    for number, (name, frame_chunk) in enumerate(todo.items(), start=1):
        in_chunk = frame_chunk.select("article_id")
        result = enrich.enrich_tables(
            source,
            frame_chunk,
            links_df.join(in_chunk, on="article_id", how="semi"),
            fetch_df.join(in_chunk, on="article_id", how="semi"),
            # Fresh response list per chunk, so each chunk's api-responses file is its own
            replace(settings, responses=[]),
        )
        folder.write_chunk(
            run_layout.LOOKUP_STAGE_TABLES,
            name,
            {
                run_layout.API_RESPONSES: result.responses,
                run_layout.ARMM_INPUTS: result.armm_inputs,
                run_layout.PAIRS: result.pairs,
            },
        )
        print(f"{source.name} lookups: chunk {number} of {len(todo)} written ({name})")


###############################################################################
# Stage 3: score


def _score_stage(
    source: extract.Source,
    folder: RunFolder,
    use_coiled: bool,
    coiled_region: str,
    gpu_workers: int,
) -> int:
    """Score every unfinished chunk of ARMM input texts; return how many chunks failed."""
    inputs = folder.read_table(run_layout.ARMM_INPUTS)
    if inputs.is_empty():
        return 0
    # Sorted by pair_id so a chunk's name always means the same pairs
    chunks = run_layout.split_into_chunks(inputs.sort("pair_id"), SCORE_CHUNK_TEXTS)
    todo = _chunks_still_to_do(folder, run_layout.SCORE_STAGE_TABLES, chunks)
    print(
        f"{source.name} score: {len(chunks) - len(todo)} of {len(chunks)} chunks already done"
    )
    if not todo:
        return 0
    score_task = _wrap_func_with_coiled_prefect_task(
        scoring.score_chunk,
        coiled_func_name="armm-score",
        coiled_kwargs=_get_basic_gpu_cluster_config(
            use_coiled=use_coiled, coiled_region=coiled_region, n_workers=gpu_workers
        ),
        environ={
            key: os.environ[key]
            for key in HUGGING_FACE_ENVIRONMENT_VARIABLES
            if key in os.environ
        },
        timeout_seconds=SCORE_TASK_TIMEOUT_SECONDS,
    )
    return _run_chunks(
        score_task,
        {name: {"inputs": chunk} for name, chunk in todo.items()},
        max_in_flight=gpu_workers,
        on_result=lambda name, scores: folder.write_table(run_layout.ARMM_SCORES, name, scores),
    )


###############################################################################
# Stage 4: finish


def _finish_stage(
    source: extract.Source,
    folder: RunFolder,
    run_details: dict[str, Any],
) -> None:
    """Merge scores into `results.parquet`; write `manifest.json` with counts and settings."""
    results = enrich.merge_scores(
        folder.read_table(run_layout.PAIRS), folder.read_table(run_layout.ARMM_SCORES)
    )
    folder.write_table(".", RESULTS_FILE_NAME.removesuffix(".parquet"), results)
    fetch_df = folder.read_table(run_layout.FETCH)
    model = binary_article_repo_em.get_model_details("optimized")
    manifest = {
        **run_details,
        "source": source.name,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "armm_model_name": model.name,
        "armm_model_version": model.version,
        "armm_threshold": enrich.ARMM_THRESHOLD,
        "articles_fetched": len(fetch_df),
        "articles_failed_to_fetch": int((~fetch_df["fetch_ok"]).sum()) if len(fetch_df) else 0,
        "articles_with_links": folder.read_table(run_layout.ARTICLES_WITH_LINKS).height,
        "pairs": len(results),
        "pairs_by_status": dict(results["status"].value_counts().iter_rows()),
        "pairs_passing_threshold": int(results["pass_09994"].sum()),
    }
    path = folder.root / MANIFEST_FILE_NAME
    api_cache.write_atomic(path, json.dumps(manifest, indent=1).encode())
    print(
        f"{source.name}: {manifest['pairs_passing_threshold']} pairs pass "
        f"{enrich.ARMM_THRESHOLD}"
    )


###############################################################################
# The flow and the commands


# The settings carry a dataframe, which Prefect's parameter validation cannot describe
@flow(log_prints=True, task_runner=TASK_RUNNER, validate_parameters=False)
def _armm_inferred_flow(
    source_names: list[str],
    sample: bool,
    run_name: str,
    limit: int | None,
    until: Stage,
    use_coiled: bool,
    coiled_region: str,
    fetch_workers: int,
    gpu_workers: int,
    settings: enrich.EnrichSettings,
    run_details: dict[str, Any],
) -> None:
    # Loaded once for every source and chunk: it is the same table
    rs_graph_check = None
    for name in source_names:
        source = sources.SOURCES[name]
        folder = source.run_folder(run_name)
        n_removed = folder.remove_unfinished_files()
        print(f"{name}: removed {n_removed} unfinished files from an earlier interrupted run")

        frame = _read_or_build_frame(source, folder, sample, limit)
        chunks = run_layout.split_into_chunks(frame, source.chunk_size)
        print(f"{name}: {len(frame)} frame rows in {len(chunks)} chunks")

        stop = STAGE_ORDER.index(until)
        if stop >= STAGE_ORDER.index(Stage.FETCH):
            n_failed = _fetch_stage(
                source, folder, chunks, use_coiled, coiled_region, fetch_workers
            )
            if n_failed:
                raise RuntimeError(
                    f"{name}: {n_failed} fetch chunks failed; rerun the same command"
                )
        if stop >= STAGE_ORDER.index(Stage.LOOKUPS):
            if rs_graph_check is None:
                rs_graph_check = enrich.build_rs_graph_check_table()
            source_settings = replace(
                settings,
                rs_graph_check=rs_graph_check,
                legacy_repo_cache_dir=extract.DATA_ROOT
                / source.data_folder
                / "cache"
                / "repos",
            )
            _lookup_stage(source, folder, source_settings, LOOKUP_CHUNK_ARTICLES)
        if stop >= STAGE_ORDER.index(Stage.SCORE):
            n_failed = _score_stage(source, folder, use_coiled, coiled_region, gpu_workers)
            if n_failed:
                raise RuntimeError(
                    f"{name}: {n_failed} score chunks failed; rerun the same command"
                )
        if stop >= STAGE_ORDER.index(Stage.FINISH):
            _finish_stage(source, folder, run_details)


@app.command()
def run(
    source: Annotated[
        list[str] | None,
        typer.Option(help="Sources to run (repeat for more). Default: all nine."),
    ] = None,
    sample: Annotated[
        bool, typer.Option(help="Use the 1,000-article sample frames, not every article.")
    ] = False,
    run_name: Annotated[
        str | None,
        typer.Option(
            help="Output folder under each source's outputs/. Default depends on --sample."
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            help="Keep only the first N frame rows (for a pilot). Set on the first run."
        ),
    ] = None,
    until: Annotated[Stage, typer.Option(help="Stop after this stage.")] = Stage.FINISH,
    use_coiled: bool = False,
    coiled_region: str = DEFAULT_COILED_REGION,
    fetch_workers: Annotated[
        int, typer.Option(help="Papers read at once on Coiled CPU workers (4 per machine).")
    ] = 64,
    gpu_workers: Annotated[int, typer.Option(help="GPU machines for scoring.")] = 6,
    cache_dir: Annotated[
        Path, typer.Option(help="Cache of every API answer, shared by all sources and runs.")
    ] = enrich.DEFAULT_CACHE_DIR,
    github_tokens_file: str = DEFAULT_GITHUB_TOKENS_FILE,
    open_alex_tokens_file: str = DEFAULT_OPEN_ALEX_TOKENS_FILE,
    retry_negative: Annotated[
        bool, typer.Option(help="Ask again about keys an API said have no answer.")
    ] = False,
    allow_dirty: Annotated[
        bool, typer.Option(help="With --use-coiled, run even with uncommitted code changes.")
    ] = False,
) -> None:
    """Run the pipeline for each source; rerun the same command after any interruption."""
    names = source or list(sources.SOURCES)
    unknown = [name for name in names if name not in sources.SOURCES]
    if unknown:
        raise typer.BadParameter(
            f"unknown sources {unknown}; choose from {list(sources.SOURCES)}"
        )
    resolved_run_name = run_name or (
        run_layout.SAMPLE_RUN_NAME if sample else run_layout.FULL_RUN_NAME
    )

    # Only the commit and Coiled settings go in the manifest, never a token or key
    commit = _git("rev-parse", "HEAD").stdout.strip()
    if use_coiled and not allow_dirty:
        commit = _check_code_is_committed()

    load_dotenv()
    try:
        semantic_scholar_api_key = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    except KeyError as e:
        raise KeyError("Please set the SEMANTIC_SCHOLAR_API_KEY environment variable.") from e
    # Ignore prefect task introspection warnings
    os.environ["PREFECT_TASK_INTROSPECTION_WARN_THRESHOLD"] = "0"

    print(f"Sources: {names}")
    print(
        f"Run name: {resolved_run_name}; sample: {sample}; limit: {limit}; until: {until.value}"
    )
    print(f"Use Coiled: {use_coiled}")
    print(f"Coiled Region: {coiled_region}")
    _armm_inferred_flow(
        source_names=names,
        sample=sample,
        run_name=resolved_run_name,
        limit=limit,
        until=until,
        use_coiled=use_coiled,
        coiled_region=coiled_region,
        fetch_workers=fetch_workers,
        gpu_workers=gpu_workers,
        settings=enrich.EnrichSettings(
            github_tokens_file=github_tokens_file,
            open_alex_tokens_file=open_alex_tokens_file,
            semantic_scholar_api_key=semantic_scholar_api_key,
            cache_dir=cache_dir,
            retry_negative=retry_negative,
        ),
        run_details={
            "commit": commit,
            "run_name": resolved_run_name,
            "sample": sample,
            "limit": limit,
            "use_coiled": use_coiled,
            "coiled_region": coiled_region if use_coiled else None,
            "fetch_workers": fetch_workers if use_coiled else None,
            "gpu_workers": gpu_workers if use_coiled else None,
        },
    )


@app.command()
def status(
    source: Annotated[
        list[str] | None,
        typer.Option(help="Sources to report (repeat for more). Default: all nine."),
    ] = None,
    sample: bool = False,
    run_name: str | None = None,
) -> None:
    """Count finished chunks per stage for each source, without running anything."""
    resolved_run_name = run_name or (
        run_layout.SAMPLE_RUN_NAME if sample else run_layout.FULL_RUN_NAME
    )
    for name in source or list(sources.SOURCES):
        entry = sources.SOURCES[name]
        folder = entry.run_folder(resolved_run_name)
        frame_path = folder.path("frame", "frame")
        if not frame_path.exists():
            print(f"{name}: no frame yet")
            continue
        n_fetch_chunks = len(
            run_layout.split_into_chunks(pl.read_parquet(frame_path), entry.chunk_size)
        )
        report = {
            "fetch": (
                len(folder.finished_chunks(run_layout.FETCH_STAGE_TABLES)),
                n_fetch_chunks,
            ),
            "lookups": (len(folder.finished_chunks(run_layout.LOOKUP_STAGE_TABLES)), None),
            "score": (len(folder.finished_chunks(run_layout.SCORE_STAGE_TABLES)), None),
        }
        text = ", ".join(
            f"{stage} {done}" + (f" of {total}" if total is not None else "")
            for stage, (done, total) in report.items()
        )
        finished = "; results written" if (folder.root / RESULTS_FILE_NAME).exists() else ""
        print(f"{name}: chunks finished: {text}{finished}")


###############################################################################


def main() -> None:
    app()


if __name__ == "__main__":
    app()
