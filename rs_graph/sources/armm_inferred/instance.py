"""What a fetch server runs: for each shard of a source, fetch and read the papers, find the
GitHub links, look up the published DOIs, and write the results to the run bucket.

`python -m rs_graph.sources.armm_inferred.instance fetch --bucket B --source S --shards a,b`
reads each shard's frame from the bucket, writes its tables (see `run_layout.FETCH_TABLES`) and
a `DONE` marker last, and skips shards that already have the marker, so a relaunched server
carries on where the last one stopped. The server reaches the bucket and the paper buckets
through its IAM role, holds no API keys, and imports only what is in the fetch package list in
`aws.py` (no sqlmodel, pyalex or sci-soft-models).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from . import extract, run_layout, sources
from .extract import RESPONSES_SCHEMA
from .run_store import RunStore, upload_log_while_running

###############################################################################

JOB_LOG = Path("/var/log/job.log")

app = typer.Typer(add_completion=False, help="Fetch servers: read the papers of some shards.")


def fetch_shard(bucket: str, source_name: str, shard: str) -> str:
    """Fetch, read and look up one shard, then write its tables and its `DONE` marker."""
    store = RunStore(bucket)
    source = sources.SOURCES[source_name]
    if store.exists(run_layout.done_key(source_name, run_layout.FETCH, shard)):
        return f"{shard}: already done"
    frame = store.read_parquet(
        run_layout.table_key(source_name, run_layout.FRAME, shard, "frame")
    )
    links_df, fetch_df, linking_frame = extract.extract_links(source, frame)

    # The published DOI is looked up here, while the paper's own data (PMC's "published as"
    # link) is at hand and the shard's servers run side by side; only articles with links matter
    responses: list[dict] = []
    lookups: dict[str, str | None] = {}
    if source.published_dois is not None and len(linking_frame):
        lookups = source.published_dois(
            extract.lookup_rows(linking_frame, fetch_df),
            Path("/work/cache") / source_name / shard,
            responses,
        )
    outputs = {
        "links": links_df,
        "fetch": fetch_df,
        "frame": linking_frame,
        "doi-lookups": pl.DataFrame(
            {"article_id": list(lookups), "published_doi": list(lookups.values())},
            schema={"article_id": pl.String, "published_doi": pl.String},
        ),
        "api-responses": pl.DataFrame(responses, schema=RESPONSES_SCHEMA),
    }
    for table_name, table in outputs.items():
        store.write_parquet(
            table, run_layout.table_key(source_name, run_layout.FETCH, shard, table_name)
        )
    store.write_bytes(b"", run_layout.done_key(source_name, run_layout.FETCH, shard))
    return f"{shard}: {len(fetch_df)} articles, {len(links_df)} links"


@app.command()
def fetch(
    bucket: Annotated[str, typer.Option(help="The run bucket.")],
    source: Annotated[str, typer.Option(help="The source to fetch.")],
    shards: Annotated[str, typer.Option(help="Comma-separated shard names to fetch.")],
    shard_processes: Annotated[int, typer.Option(help="Shards to run side by side.")] = 1,
) -> None:
    """Fetch the given shards of one source, `shard_processes` at a time."""
    shard_names = shards.split(",")
    with upload_log_while_running(
        RunStore(bucket), JOB_LOG, f"logs/fetch-{source}-{shard_names[0]}.log"
    ):
        with ProcessPoolExecutor(max_workers=shard_processes) as executor:
            futures = [executor.submit(fetch_shard, bucket, source, s) for s in shard_names]
            for future in futures:
                print(future.result(), flush=True)


if __name__ == "__main__":
    app()
