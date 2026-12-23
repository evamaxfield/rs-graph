"""The Mac's command line for a full run: build the frames, review and launch the run on AWS,
watch it, pull the results, and tear it down.

After `launch`, everything runs on AWS (see `orchestrator.py`), so the Mac only needs to be
online for the launch itself and for pulling results afterwards.

Typical order, from `rs-graph/`:

    python -m rs_graph.sources.armm_inferred.full_run frames --source chemrxiv socarxiv
    python -m rs_graph.sources.armm_inferred.full_run export-check
    python -m rs_graph.sources.armm_inferred.full_run launch --source chemrxiv socarxiv
    python -m rs_graph.sources.armm_inferred.full_run launch --source chemrxiv --confirm
    python -m rs_graph.sources.armm_inferred.full_run status
    python -m rs_graph.sources.armm_inferred.full_run pull --source chemrxiv socarxiv
    python -m rs_graph.sources.armm_inferred.full_run teardown

`launch` without `--confirm` only prints what it would create and calls no AWS service.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from . import aws_setup, enrich, orchestrator, run_layout, run_secrets, sources
from .extract import DATA_ROOT
from .run_store import RunStore

###############################################################################

REPO_ROOT = Path(__file__).resolve().parents[3]
FULL_RUN_DIR = DATA_ROOT / "rs-graph-armm-inferred-full"
STATE_PATH = FULL_RUN_DIR / "run-state.json"
CHECK_TABLE_PATH = FULL_RUN_DIR / "rs-graph-check.parquet"
FULL_OUTPUTS_NAME = "armm-inferred-full"
# The ARMM files, copied from the local Hugging Face cache to the bucket for the GPU servers
WEIGHTS_DIR = (
    DATA_ROOT
    / "rs-graph-pmc-github/cache/hf/models--evamxb--binary-article-repo-em-clf-optimized"
)
# Fetch failures may pass the sample's rate by this many points before a source is paused
FETCH_FAILURE_MARGIN = 0.05

app = typer.Typer(add_completion=False, help=__doc__)
SourceOption = Annotated[
    list[str] | None, typer.Option(help="Sources to include (default: all nine).")
]


def frame_path(name: str) -> Path:
    """Return where a source's full frame is saved on the Mac."""
    return FULL_RUN_DIR / "frames" / f"{name}-frame.parquet"


def read_state() -> dict[str, str]:
    """Return the saved run state (bucket, orchestrator, commit), or {} before a launch."""
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


@app.command()
def frames(
    source: SourceOption = None,
    head: Annotated[
        int | None, typer.Option(help="Keep only the first N rows (a slice).")
    ] = None,
) -> None:
    """List each source's articles with its own `list_articles` and save the frame."""
    for name in source or list(sources.SOURCES):
        entry = sources.SOURCES[name]
        listing = entry.list_articles(DATA_ROOT / entry.data_folder / "cache")
        listing = listing.head(head) if head else listing
        frame_path(name).parent.mkdir(parents=True, exist_ok=True)
        listing.write_parquet(frame_path(name))
        print(f"{name}: {len(listing)} rows in {len(listing) // entry.shard_size + 1} shards")


@app.command()
def export_check() -> None:
    """Save the slim RS-Graph check table (DOIs and linked repositories) for AWS."""
    check = enrich.build_rs_graph_check_table()
    CHECK_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    check.write_parquet(CHECK_TABLE_PATH)
    print(f"{len(check)} (DOI, repository) rows saved")


def upload_inputs(
    store: RunStore, names: list[str], cap_usd: float, topic_arn: str | None
) -> None:
    """Upload the run's config, check table, ARMM weights and each source's frame shards."""
    # The failure rates of the sample runs are the baseline each source is held to
    sample_failure_rates = {}
    for name in names:
        sample_fetch = sources.SOURCES[name].path("fetch")
        if sample_fetch.exists():
            sample_failure_rates[name] = (
                orchestrator.fetch_failure_rate(pl.read_parquet(sample_fetch))
                + FETCH_FAILURE_MARGIN
            )
    config = orchestrator.RunConfig(
        sources=names,
        cap_usd=cap_usd,
        topic_arn=topic_arn,
        max_fetch_failure_rate=sample_failure_rates,
        rs_graph_check_date=datetime.fromtimestamp(CHECK_TABLE_PATH.stat().st_mtime, UTC)
        .date()
        .isoformat(),
    )
    store.write_bytes(config.to_json().encode(), orchestrator.CONFIG_KEY)
    store.upload_file(CHECK_TABLE_PATH, orchestrator.CHECK_TABLE_KEY)
    for subfolder in ("snapshots", "refs"):
        for path in sorted((WEIGHTS_DIR / subfolder).rglob("*")):
            if path.is_file():
                relative = path.relative_to(WEIGHTS_DIR.parent).as_posix()
                store.upload_file(path.resolve(), f"weights/{relative}")
    for name in names:
        frame = pl.read_parquet(frame_path(name))
        shards = run_layout.split_into_shards(frame, sources.SOURCES[name].shard_size)
        for shard, shard_frame in shards.items():
            store.write_parquet(
                shard_frame, run_layout.table_key(name, run_layout.FRAME, shard, "frame")
            )
        print(f"{name}: uploaded {len(shards)} frame shards")


@app.command()
def launch(
    source: SourceOption = None,
    cap_usd: Annotated[float, typer.Option(help="The run's spend cap in dollars.")] = 10.0,
    email: Annotated[str, typer.Option(help="Where alerts and budget emails go.")] = "",
    confirm: Annotated[bool, typer.Option(help="Actually create the resources.")] = False,
    rs_graph_deploy_key: Annotated[
        Path | None,
        typer.Option(help="Private key file of a read-only deploy key on the rs-graph repo."),
    ] = None,
    sci_soft_models_deploy_key: Annotated[
        Path | None,
        typer.Option(help="Private key file of a read-only deploy key on sci-soft-models."),
    ] = None,
) -> None:
    """Print the plan; with `--confirm`, create the AWS resources and start the orchestrator."""
    if not email:
        raise typer.BadParameter("--email is required, for alerts and budget emails")
    names = source or list(sources.SOURCES)
    print("This launch would:")
    for number, step in enumerate(aws_setup.plan_steps(cap_usd, email), start=1):
        print(f"  {number}. {step}")
    if not confirm:
        print("\nNothing was created. Add --confirm to go ahead.")
        return
    if rs_graph_deploy_key is None or sci_soft_models_deploy_key is None:
        raise typer.BadParameter(
            "--confirm needs --rs-graph-deploy-key and --sci-soft-models-deploy-key "
            "(see the README: make two keypairs and add each public key as a read-only "
            "deploy key on its repository)"
        )
    secrets = run_secrets.secret_sources(
        REPO_ROOT / ".github-tokens.yml",
        REPO_ROOT / ".open-alex-tokens.yml",
        REPO_ROOT / ".env",
        {
            run_secrets.RS_GRAPH_DEPLOY_KEY_PARAMETER: rs_graph_deploy_key,
            run_secrets.SCI_SOFT_MODELS_DEPLOY_KEY_PARAMETER: sci_soft_models_deploy_key,
        },
    )
    created = aws_setup.create_all(
        cap_usd,
        email,
        secrets,
        lambda store, topic_arn: upload_inputs(store, names, cap_usd, topic_arn),
        REPO_ROOT,
    )
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(created, indent=1))
    print("Launched:", {k: v for k, v in created.items() if k != "topic_arn"})


@app.command()
def status() -> None:
    """Print the run's `status.json` from the run bucket."""
    store = RunStore(read_state()["run_bucket"])
    print(store.read_bytes("status.json").decode())


@app.command()
def pull(source: SourceOption = None) -> None:
    """Download each finished source's results folder from the run bucket."""
    store = RunStore(read_state()["run_bucket"])
    for name in source or list(sources.SOURCES):
        folder = sources.SOURCES[name].data_folder
        destination = DATA_ROOT / folder / "outputs" / FULL_OUTPUTS_NAME
        for key in store.list_keys(run_layout.results_key(name, "")):
            store.download_file(key, destination / key.rsplit("/", 1)[-1])
        print(f"{name}: saved to {destination}")


@app.command()
def teardown() -> None:
    """Remove the servers, keys, alarm, budget, topic and roles; keep the run bucket."""
    for label, outcome in aws_setup.teardown().items():
        print(label, outcome)


if __name__ == "__main__":
    app()
