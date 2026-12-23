"""The orchestrator: one long-running server that carries a full run from frames to results.

It runs on AWS (see `aws.orchestrator_script`), so the Mac only has to start it. For each source
it follows the same loop, one thread per source:

1. **Fetch.** Launch fetch servers for the shards that have no `fetch` marker, and wait.
2. **Enrich.** As each shard is fetched, run `enrich.enrich_tables` on it here (the lookups need
   the API keys, which only this server holds) and write the shard's pairs and ARMM input texts.
3. **Score.** Once every shard is enriched, launch GPU servers to score the texts.
4. **Finish.** Merge the scores, write each source's folder (`results.parquet`, `manifest.json`
   and the tables behind it) to the run bucket.

Every step is resumable: a shard's work is skipped when its `DONE` marker is in the bucket, so a
restart (systemd restarts this service after a crash) only repeats the shard in progress. The
loop also writes `status.json`, emails alerts, refuses launches that would pass the cost
cap, and backs up the shared API cache every night. See `run_status.py`, `run_layout.py`
and `aws.py`.
"""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import boto3
import polars as pl
import typer
from dataclasses_json import DataClassJsonMixin

from . import (
    aws,
    cache_backup,
    enrich,
    extract,
    run_layout,
    run_secrets,
    sources,
)
from .run_status import Alerter, CostLedger, LedgerEntry, RunStatus, SpendCapExceededError
from .run_store import RunStore
from .tokens import NotEnoughTokensError, github_pool

###############################################################################

CONFIG_KEY = "config/run-config.json"
CHECK_TABLE_KEY = "config/rs-graph-check.parquet"
LOG_PATH = Path("/var/log/orchestrator.log")
SHARED_CACHE_NAME = "shared-cache"
POLL_SECONDS = 30
TOKEN_PAUSE_SECONDS = 15 * 60
BACKUP_EVERY_SECONDS = 24 * 3600
MAX_RELAUNCHES = 2
WATCHDOG_FACTOR = 1.5
MAX_WATCHDOG_HOURS = 24
# A scoring server is sized so one finishes in about this many hours
GPU_TEXTS_PER_SECOND = 10
GPU_SERVER_HOURS = 6
MAX_GPU_SERVERS = 4
# Statuses that mean a lookup failed (and may work next time), not that there is no answer
RETRYABLE_STATUSES = ("semantic_scholar_failed", "openalex_failed", "github_failed")


@dataclass
class FetchPlan:
    """How many fetch servers a source gets, and how long they are expected to take."""

    servers: int
    instance_type: str
    shard_processes: int
    expected_hours: float


# From the plan's table of fetch servers
FETCH_PLANS = {
    "pmc": FetchPlan(4, "c7i.4xlarge", 4, 8),
    "arxiv": FetchPlan(4, "c7i.4xlarge", 1, 5),
    "biorxiv": FetchPlan(1, "c7i.4xlarge", 1, 2),
    "medrxiv": FetchPlan(1, "c7i.4xlarge", 1, 0.5),
    "europepmc": FetchPlan(1, "c7i.xlarge", 1, 4),
    "chemrxiv": FetchPlan(1, "c7i.xlarge", 1, 4),
    "eartharxiv": FetchPlan(1, "c7i.xlarge", 1, 4),
    "psyarxiv": FetchPlan(1, "c7i.xlarge", 1, 21),
    "socarxiv": FetchPlan(1, "c7i.xlarge", 1, 9),
}


@dataclass
class RunConfig(DataClassJsonMixin):
    """The run's settings, written by `full_run.py` to `config/run-config.json`."""

    sources: list[str]
    cap_usd: float
    topic_arn: str | None = None
    # Stop a source when its fetch failures pass its sample's rate by more than this
    max_fetch_failure_rate: dict[str, float] = field(default_factory=dict)
    retry_negative: bool = False
    retry_failed: bool = False
    # The run's limit on running vCPUs: the account's standard and GPU quotas, less the
    # orchestrator itself
    standard_vcpus: int = 62
    gpu_vcpus: int = 16
    rs_graph_check_date: str | None = None
    # What pip installs for sci-soft-models (the PyPI release unless the run says otherwise)
    sci_soft_models_requirement: str = "sci-soft-models"


class StopConditionError(RuntimeError):
    """A condition that pauses a source and emails a person (see `run_source`)."""


@dataclass
class Server:
    """A server the orchestrator launched, and the items it was given."""

    instance_id: str
    items: list[str]
    instance_type: str
    launched_at: float
    watchdog_hours: float


class VcpuBudget:
    """Counts running vCPUs so the run never asks AWS for more than its quota allows."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    def try_acquire(self, vcpus: int) -> bool:
        """Take `vcpus` if they fit; return whether they did."""
        with self._lock:
            if self._used + vcpus > self._limit:
                return False
            self._used += vcpus
            return True

    def release(self, vcpus: int) -> None:
        """Give `vcpus` back."""
        with self._lock:
            self._used -= vcpus


###############################################################################


def evenly_split(items: list[str], n_groups: int) -> list[list[str]]:
    """Deal items out to `n_groups` groups in turn, dropping groups that get nothing."""
    groups = [items[i::n_groups] for i in range(n_groups)]
    return [g for g in groups if g]


def gpu_server_count(n_texts: int) -> int:
    """Return how many scoring servers a source's texts need, at most `MAX_GPU_SERVERS`."""
    per_server = GPU_TEXTS_PER_SECOND * 3600 * GPU_SERVER_HOURS
    return max(1, min(MAX_GPU_SERVERS, math.ceil(n_texts / per_server)))


def watchdog_hours(expected_hours: float) -> float:
    """Return the shutdown timer for a server: its expected time times 1.5, at most a day."""
    return min(expected_hours * WATCHDOG_FACTOR, MAX_WATCHDOG_HOURS)


def fetch_failure_rate(fetch_df: pl.DataFrame) -> float:
    """Return the share of articles whose fetch or read failed."""
    return (
        (len(fetch_df) - int(fetch_df["fetch_ok"].sum())) / len(fetch_df)
        if len(fetch_df)
        else 0.0
    )


###############################################################################


class Orchestrator:
    """Runs every source of a run to the end, sharing one ledger, one cache and one key set."""

    def __init__(
        self,
        store: RunStore,
        config: RunConfig,
        ledger: CostLedger,
        status: RunStatus,
        alerter: Alerter,
        secret_paths: dict[str, Path],
        rs_graph_check: pl.DataFrame,
        cache_dir: Path,
    ) -> None:
        self.store = store
        self.config = config
        self.ledger = ledger
        self.status = status
        self.alerter = alerter
        self.secret_paths = secret_paths
        self.rs_graph_check = rs_graph_check
        self.cache_dir = cache_dir
        self.standard_budget = VcpuBudget(config.standard_vcpus)
        self.gpu_budget = VcpuBudget(config.gpu_vcpus)
        self._ledger_lock = threading.Lock()
        self.retry_shards: dict[str, set[str]] = {}

    ###########################################################################
    # Servers

    def launch_server(
        self,
        source: str,
        purpose: str,
        instance_type: str,
        items: list[str],
        command: str,
        packages: str,
        expected_hours: float,
        gpu: bool,
    ) -> Server | None:
        """Launch one server if the cost cap and vCPU quota allow it; None if they do not."""
        vcpus = aws.VCPUS[instance_type]
        budget = self.gpu_budget if gpu else self.standard_budget
        if not budget.try_acquire(vcpus):
            return None
        hours = watchdog_hours(expected_hours)
        try:
            with self._ledger_lock:
                self.ledger.check_launch(instance_type, expected_hours, time.time())
                instance_id = aws.launch(
                    aws.worker_script(
                        self.store.bucket, packages, command, math.ceil(hours * 60)
                    ),
                    f"rsg-{purpose}-{source}",
                    instance_type,
                    aws.WORKER_PROFILE,
                    source=source,
                    gpu=gpu,
                )
                self.ledger.record_launch(
                    LedgerEntry(
                        instance_id, instance_type, source, purpose, time.time(), expected_hours
                    )
                )
        except Exception:
            budget.release(vcpus)
            raise
        return Server(instance_id, items, instance_type, time.time(), hours)

    def settle_servers(self, servers: list[Server], source: str) -> list[Server]:
        """Record ended servers, stop ones past their timer, and return those still running."""
        running = []
        for server in servers:
            age_hours = (time.time() - server.launched_at) / 3600
            if aws.is_ended(server.instance_id):
                ended = True
            elif age_hours > server.watchdog_hours:
                aws.terminate(server.instance_id)
                self.status.add_error(source, f"{server.instance_id} ran past its timer")
                self.alerter.send(
                    f"rsg {source}: a server passed its timer",
                    f"{server.instance_id} ({server.instance_type}) was stopped after "
                    f"{age_hours:.1f} h. Its shards will be relaunched.",
                )
                ended = True
            else:
                ended = False
            if not ended:
                running.append(server)
                continue
            with self._ledger_lock:
                self.ledger.record_end(server.instance_id, time.time())
            gpu = server.instance_type.startswith("g")
            (self.gpu_budget if gpu else self.standard_budget).release(
                aws.VCPUS[server.instance_type]
            )
        return running

    def wait_for_servers_to_end(self, servers: list[Server], source: str) -> None:
        """Wait for finished work's servers to shut down, so their cost stops being counted."""
        while servers:
            servers = self.settle_servers(servers, source)
            if servers:
                time.sleep(POLL_SECONDS)

    ###########################################################################
    # One source

    def run_source(self, name: str) -> None:
        """Run one source to the end; on a stop condition, pause it and email."""
        try:
            self._run_source(name)
        except (SpendCapExceededError, StopConditionError) as reason:
            self.status.update(name, stage="paused")
            self.status.add_error(name, str(reason))
            self.alerter.send(f"rsg {name}: paused", str(reason))
        except Exception as error:
            self.status.update(name, stage="failed")
            self.status.add_error(name, f"{type(error).__name__}: {error}")
            self.alerter.send(f"rsg {name}: failed", f"{type(error).__name__}: {error}")
            raise

    def shard_names(self, name: str, stage: str, table: str) -> list[str]:
        """Return the shards that have a table (or a marker) written for a stage."""
        suffix = f"/{table}"
        prefix = run_layout.stage_prefix(name, stage)
        return sorted(
            {
                k.removeprefix(prefix).split("/")[0]
                for k in self.store.list_keys(prefix)
                if k.endswith(suffix)
            }
        )

    def _run_source(self, name: str) -> None:
        plan = FETCH_PLANS[name]
        frame_shards = self.shard_names(name, run_layout.FRAME, "frame.parquet")
        if not frame_shards:
            raise StopConditionError(f"{name} has no frame shards in the bucket")
        self.status.update(name, stage="fetch", shards_total=len(frame_shards))
        servers: list[Server] = []
        relaunches = 0
        launched_before = False
        enriched_this_session: set[str] = set()
        while True:
            keys = self.store.list_keys(run_layout.stage_prefix(name, run_layout.FETCH))
            fetched = run_layout.finished_shards(keys, name, run_layout.FETCH)
            enriched_keys = self.store.list_keys(
                run_layout.stage_prefix(name, run_layout.ENRICH)
            )
            enriched = run_layout.finished_shards(enriched_keys, name, run_layout.ENRICH)
            # With --retry-failed, shards whose pairs had failed lookups are done again once
            redo = self.retry_shards.get(name, set()) - enriched_this_session
            to_enrich = sorted((fetched - enriched) | (fetched & redo))
            self.status.update(
                name, shards_fetched=len(fetched), shards_enriched=len(enriched - redo)
            )
            if to_enrich:
                self.status.update(name, stage="fetch+enrich")
                self.enrich_shard(name, to_enrich[0])
                enriched_this_session.add(to_enrich[0])
                continue
            unfetched = [s for s in frame_shards if s not in fetched]
            if not unfetched:
                self.wait_for_servers_to_end(servers, name)
                break
            servers = self.settle_servers(servers, name)
            if not servers:
                # Launch the first batch, or relaunch for shards a server left unfinished
                servers = self.launch_fetch_servers(name, plan, unfetched, len(frame_shards))
                if servers and launched_before:
                    relaunches += 1
                    if relaunches > MAX_RELAUNCHES:
                        raise StopConditionError(
                            f"{name}: fetch servers keep ending with shards unfinished"
                        )
                launched_before = launched_before or bool(servers)
            time.sleep(POLL_SECONDS)
        self.check_fetch_failures(name)
        self.score_source(name)
        self.finish_source(name)

    def launch_fetch_servers(
        self, name: str, plan: FetchPlan, unfetched: list[str], total_shards: int
    ) -> list[Server]:
        """Launch fetch servers for the unfinished shards, as many as the quota allows."""
        servers = []
        shards_per_server_at_full = math.ceil(total_shards / plan.servers)
        for group in evenly_split(unfetched, plan.servers):
            hours = plan.expected_hours * len(group) / shards_per_server_at_full
            command = (
                "python -m rs_graph.sources.armm_inferred.instance fetch "
                f"--bucket $BUCKET --source {name} --shards {','.join(group)} "
                f"--shard-processes {plan.shard_processes}"
            )
            server = self.launch_server(
                name,
                "fetch",
                plan.instance_type,
                group,
                command,
                aws.FETCH_PACKAGES,
                max(hours, 0.25),
                gpu=False,
            )
            if server is not None:
                servers.append(server)
        return servers

    def enrich_shard(self, name: str, shard: str) -> None:
        """Run `enrich_tables` on one fetched shard and write its pairs and input texts.

        Fewer than three working GitHub tokens pauses here (with an email) and tries again, so
        a shard is never written with every repository marked failed.
        """
        source = sources.SOURCES[name]

        def read(table: str) -> pl.DataFrame:
            return self.store.read_parquet(
                run_layout.table_key(name, run_layout.FETCH, shard, table)
            )

        frame, links_df, fetch_df = read("frame"), read("links"), read("fetch")
        lookups = read("doi-lookups")
        while True:
            settings = enrich.EnrichSettings(
                github_tokens_file=str(self.secret_paths[run_secrets.GITHUB_TOKENS_PARAMETER]),
                open_alex_tokens_file=str(
                    self.secret_paths[run_secrets.OPEN_ALEX_TOKENS_PARAMETER]
                ),
                semantic_scholar_api_key=self.secret_paths[
                    run_secrets.SEMANTIC_SCHOLAR_PARAMETER
                ]
                .read_text()
                .strip(),
                shared_cache_dir=self.cache_dir,
                retry_negative=self.config.retry_negative,
                rs_graph_check=self.rs_graph_check,
                published_doi_lookups=lookups,
            )
            try:
                result = enrich.enrich_tables(source, frame, links_df, fetch_df, settings)
                break
            except NotEnoughTokensError as reason:
                self.status.add_error(name, str(reason))
                self.alerter.send(
                    f"rsg {name}: fewer than 3 GitHub tokens work",
                    f"{reason}. The source is paused and retries every "
                    f"{TOKEN_PAUSE_SECONDS // 60} minutes.",
                )
                time.sleep(TOKEN_PAUSE_SECONDS)
        for table_name, table in (
            ("pairs", result.pairs),
            ("armm-inputs", result.armm_inputs),
            ("api-responses", result.responses),
        ):
            self.store.write_parquet(
                table, run_layout.table_key(name, run_layout.ENRICH, shard, table_name)
            )
        self.store.write_bytes(b"", run_layout.done_key(name, run_layout.ENRICH, shard))

    def check_fetch_failures(self, name: str) -> None:
        """Stop the source before scoring when its fetch failures pass its sample's rate."""
        limit = self.config.max_fetch_failure_rate.get(name)
        if limit is None:
            return
        shards = self.shard_names(name, run_layout.FETCH, "fetch.parquet")
        fetch_df = pl.concat(
            [
                self.store.read_parquet(
                    run_layout.table_key(name, run_layout.FETCH, s, "fetch")
                )
                for s in shards
            ]
        )
        rate = fetch_failure_rate(fetch_df)
        if rate > limit:
            raise StopConditionError(
                f"{name}: {rate:.1%} of articles failed to fetch or read, over the {limit:.1%} "
                "limit set from the sample. Check the fetch tables before scoring."
            )

    def score_source(self, name: str) -> None:
        """Launch GPU servers over the shards that still need scores, and wait for them."""
        self.status.update(name, stage="score")
        enriched = self.shard_names(name, run_layout.ENRICH, "armm-inputs.parquet")
        text_counts = {
            shard: len(
                self.store.read_parquet(
                    run_layout.table_key(name, run_layout.ENRICH, shard, "armm-inputs")
                )
            )
            for shard in enriched
        }
        servers: list[Server] = []
        relaunches = 0
        launched_before = False
        while True:
            score_keys = self.store.list_keys(run_layout.stage_prefix(name, run_layout.SCORE))
            scored = run_layout.finished_shards(score_keys, name, run_layout.SCORE)
            unscored = [s for s in enriched if s not in scored and text_counts[s] > 0]
            self.status.update(name, shards_scored=len(scored))
            if not unscored:
                self.wait_for_servers_to_end(servers, name)
                return
            servers = self.settle_servers(servers, name)
            if not servers:
                servers = self.launch_scoring_servers(
                    name, unscored, sum(text_counts[s] for s in unscored)
                )
                if servers and launched_before:
                    relaunches += 1
                    if relaunches > MAX_RELAUNCHES:
                        raise StopConditionError(
                            f"{name}: scoring servers keep ending with shards unscored"
                        )
                launched_before = launched_before or bool(servers)
            time.sleep(POLL_SECONDS)

    def launch_scoring_servers(
        self, name: str, unscored: list[str], n_texts: int
    ) -> list[Server]:
        """Launch GPU servers, each given an even share of the unscored shards."""
        servers = []
        groups = evenly_split(unscored, gpu_server_count(n_texts))
        for group in groups:
            items = " ".join(f"--item {name}:{shard}" for shard in group)
            command = (
                "export HF_HOME=/work/hf HF_HUB_OFFLINE=1; "
                "python -m rs_graph.sources.armm_inferred.scoring score "
                f"--bucket $BUCKET {items}"
            )
            hours = n_texts / len(groups) / GPU_TEXTS_PER_SECOND / 3600
            server = self.launch_server(
                name,
                "score",
                "g4dn.xlarge",
                group,
                command,
                aws.SCORE_PACKAGES.format(
                    sci_soft_models=self.config.sci_soft_models_requirement
                ),
                max(hours, 0.5),
                gpu=True,
            )
            if server is not None:
                servers.append(server)
        return servers

    def finish_source(self, name: str) -> None:
        """Merge scores into results and write the source's final folder to the run bucket."""
        self.status.update(name, stage="finish")

        def concat(stage: str, table: str, shards: list[str]) -> pl.DataFrame:
            return pl.concat(
                [
                    self.store.read_parquet(run_layout.table_key(name, stage, s, table))
                    for s in shards
                ],
                how="diagonal_relaxed",
            )

        frame_shards = self.shard_names(name, run_layout.FRAME, "frame.parquet")
        fetch_shards = self.shard_names(name, run_layout.FETCH, "fetch.parquet")
        enrich_shards = self.shard_names(name, run_layout.ENRICH, "pairs.parquet")
        score_shards = self.shard_names(name, run_layout.SCORE, "armm-scores.parquet")
        pairs = concat(run_layout.ENRICH, "pairs", enrich_shards)
        scores = (
            concat(run_layout.SCORE, "armm-scores", score_shards)
            if score_shards
            else pl.DataFrame(
                schema={"pair_id": pl.String, "label": pl.String, "score": pl.Float64}
            )
        )
        results = enrich.merge_scores(pairs, scores)
        fetch_df = concat(run_layout.FETCH, "fetch", fetch_shards)
        with self._ledger_lock:
            cost_usd = self.ledger.spent_by_source(name, time.time())
        frame_all = concat(run_layout.FRAME, "frame", frame_shards)
        manifest = {
            "source": name,
            "commit": self.store.read_bytes(aws.COMMIT_KEY).decode(),
            "armm_model_name": str(results["armm_model_name"][0]) if len(results) else None,
            "armm_model_version": str(results["armm_model_version"][0])
            if len(results)
            else None,
            "rs_graph_check_date": self.config.rs_graph_check_date,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "counts": {
                "articles_framed": len(frame_all),
                "articles_fetched": len(fetch_df),
                "fetch_failures": int((~fetch_df["fetch_ok"]).sum()),
                "pairs": len(pairs),
                "scored": int((results["status"] == "scored").sum()),
                "pass_09994": int(results["pass_09994"].sum()),
                "status": dict(results["status"].value_counts().iter_rows()),
            },
            "server_cost_usd": round(cost_usd, 2),
        }
        outputs: dict[str, pl.DataFrame] = {
            "frame": frame_all,
            "fetch": fetch_df,
            "links": concat(run_layout.FETCH, "links", fetch_shards),
            "pairs": pairs,
            "api-responses": pl.concat(
                [
                    concat(run_layout.FETCH, "api-responses", fetch_shards),
                    concat(run_layout.ENRICH, "api-responses", enrich_shards),
                ],
                how="diagonal_relaxed",
            ),
            "armm-inputs": concat(run_layout.ENRICH, "armm-inputs", enrich_shards),
            "armm-scores": scores,
            "results": results,
        }
        for table_name, table in outputs.items():
            self.store.write_parquet(
                table, run_layout.results_key(name, f"{table_name}.parquet")
            )
        self.store.write_bytes(
            json.dumps(manifest, indent=1).encode(),
            run_layout.results_key(name, "manifest.json"),
        )
        self.status.update(name, stage="done")
        self.alerter.send(f"rsg {name}: done", json.dumps(manifest["counts"], indent=1))

    ###########################################################################
    # The whole run

    def run(self) -> None:
        """Run every source in the config, one thread each, then report."""
        names = self.config.sources
        if self.config.retry_failed:
            self.find_failed_shards(names)
        with ThreadPoolExecutor(max_workers=len(names)) as executor:
            futures = {name: executor.submit(self.run_source, name) for name in names}
        stages = {n: self.status.sources[n].stage for n in names}
        failed = [n for n, f in futures.items() if f.exception() is not None]
        self.status.write(time.time())
        self.alerter.send(
            "rsg run ended" if not failed else "rsg run ended with failures",
            json.dumps(stages, indent=1),
        )

    def find_failed_shards(self, names: list[str]) -> None:
        """Note the enriched shards that hold failed lookups, to be enriched again."""
        for name in names:
            redo = set()
            for shard in self.shard_names(name, run_layout.ENRICH, "pairs.parquet"):
                pairs = self.store.read_parquet(
                    run_layout.table_key(name, run_layout.ENRICH, shard, "pairs")
                )
                if pairs["status"].is_in(RETRYABLE_STATUSES).any():
                    redo.add(shard)
            self.retry_shards[name] = redo


###############################################################################
# Start-up


def preflight(config: RunConfig, secret_paths: dict[str, Path]) -> list[str]:
    """Check what a run cannot start without; return the problems found (empty when fine)."""
    problems = []
    github_file = str(secret_paths[run_secrets.GITHUB_TOKENS_PARAMETER])
    if github_pool(github_file).n_working < 3:
        problems.append("fewer than 3 GitHub tokens work")
    quotas: Any = boto3.client("service-quotas", region_name=aws.REGION)
    for code, needed, label in (
        (aws.STANDARD_VCPU_QUOTA_CODE, config.standard_vcpus + 2, "standard vCPU"),
        (aws.GPU_VCPU_QUOTA_CODE, config.gpu_vcpus, "GPU vCPU"),
    ):
        quota = quotas.get_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"]["Value"]
        if quota < needed:
            problems.append(f"{label} quota is {quota:.0f}, the config wants {needed}")
    return problems


app = typer.Typer(add_completion=False, help="The full-run orchestrator (runs on AWS).")


@app.command()
def run(
    bucket: Annotated[str, typer.Option(help="The run bucket.")],
    data_root: Annotated[Path, typer.Option(help="The orchestrator's disk folder.")] = (
        extract.DATA_ROOT
    ),
) -> None:
    """Start (or resume) the run described by `config/run-config.json`."""
    store = RunStore(bucket)
    config = RunConfig.from_json(store.read_bytes(CONFIG_KEY).decode())
    secret_paths = run_secrets.load_secrets()
    known_secrets = [p.read_text() for p in secret_paths.values()]
    # Everything printed from here on is redacted, since the logs are readable from the bucket
    run_secrets.redact_standard_streams(known_secrets)
    ledger_text = (
        store.read_bytes("control/ledger.json").decode()
        if store.exists("control/ledger.json")
        else None
    )
    ledger = CostLedger.from_json(ledger_text) if ledger_text else CostLedger(config.cap_usd)
    status = RunStatus(store, ledger, config.sources)
    alerter = Alerter(config.topic_arn, known_secrets)
    cache_dir = data_root / SHARED_CACHE_NAME
    if not cache_dir.exists():
        print(f"Restored {cache_backup.restore_cache(store, cache_dir)} cache backups")
    problems = preflight(config, secret_paths)
    if problems:
        alerter.send("rsg pre-flight failed", "; ".join(problems))
        raise typer.Exit(1)
    check_path = data_root / "rs-graph-check.parquet"
    store.download_file(CHECK_TABLE_KEY, check_path)
    orchestrator = Orchestrator(
        store,
        config,
        ledger,
        status,
        alerter,
        secret_paths,
        pl.read_parquet(check_path),
        cache_dir,
    )

    stop = threading.Event()

    def report_and_back_up() -> None:
        """Every 15 minutes write the status; every night back up the cache and the log."""
        last_backup = 0.0
        while not stop.wait(900):
            status.write(time.time())
            if LOG_PATH.exists():
                store.write_bytes(LOG_PATH.read_bytes(), "logs/orchestrator.log")
            if time.time() - last_backup > BACKUP_EVERY_SECONDS:
                cache_backup.backup_cache(store, cache_dir, last_backup)
                last_backup = time.time()

    reporter = threading.Thread(target=report_and_back_up, daemon=True)
    reporter.start()
    try:
        orchestrator.run()
    finally:
        stop.set()
        status.write(time.time())


if __name__ == "__main__":
    app()
