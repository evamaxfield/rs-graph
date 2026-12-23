"""Tests for the pure helpers of the full run: shard layout, cost ledger, AWS policies and
start-up scripts, secrets handling, and the orchestrator's small calculations. No network."""

import base64
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from rs_graph.sources.armm_inferred import (
    aws,
    aws_setup,
    orchestrator,
    run_layout,
    run_secrets,
    run_status,
)

###############################################################################
# Shards and bucket keys


def test_split_into_shards_keeps_every_row_once() -> None:
    frame = pl.DataFrame({"article_id": [str(i) for i in range(25)]})
    shards = run_layout.split_into_shards(frame, 10)
    assert list(shards) == ["shard-0000", "shard-0001", "shard-0002"]
    assert [len(s) for s in shards.values()] == [10, 10, 5]
    assert pl.concat(shards.values())["article_id"].to_list() == frame["article_id"].to_list()


def test_split_into_shards_rejects_empty_shards() -> None:
    with pytest.raises(ValueError):
        run_layout.split_into_shards(pl.DataFrame({"a": [1]}), 0)


def test_finished_shards_needs_the_done_marker() -> None:
    keys = [
        run_layout.table_key("pmc", run_layout.FETCH, "shard-0000", "links"),
        run_layout.done_key("pmc", run_layout.FETCH, "shard-0000"),
        run_layout.table_key("pmc", run_layout.FETCH, "shard-0001", "links"),
        run_layout.done_key("pmc", run_layout.ENRICH, "shard-0002"),
        run_layout.done_key("arxiv", run_layout.FETCH, "shard-0003"),
    ]
    assert run_layout.finished_shards(keys, "pmc", run_layout.FETCH) == {"shard-0000"}
    assert run_layout.finished_shards(keys, "pmc", run_layout.ENRICH) == {"shard-0002"}


###############################################################################
# The cost ledger


def make_ledger() -> run_status.CostLedger:
    return run_status.CostLedger(cap_usd=50.0, fixed_overhead_usd=10.0)


def test_ledger_counts_running_and_ended_servers() -> None:
    ledger = make_ledger()
    ledger.record_launch(run_status.LedgerEntry("i-1", "c7i.4xlarge", "pmc", "fetch", 0.0, 4.0))
    # After 2 hours: 2 x 0.714 spent; 2 more expected hours; 10 dollars of overhead
    two_hours = 2 * 3600
    assert ledger.spent(two_hours) == pytest.approx(1.428)
    assert ledger.projected(two_hours) == pytest.approx(1.428 + 1.428 + 10.0)
    ledger.record_end("i-1", two_hours)
    assert ledger.projected(10 * 3600) == pytest.approx(1.428 + 10.0)
    assert ledger.spent_by_source("pmc", 10 * 3600) == pytest.approx(1.428)
    assert ledger.spent_by_source("arxiv", 10 * 3600) == 0


def test_ledger_refuses_a_launch_that_passes_the_cap() -> None:
    ledger = make_ledger()
    ledger.check_launch("c7i.4xlarge", 10.0, now=0.0)
    with pytest.raises(run_status.SpendCapExceededError):
        ledger.check_launch("c7i.4xlarge", 100.0, now=0.0)


def test_ledger_survives_a_json_round_trip() -> None:
    ledger = make_ledger()
    ledger.record_launch(run_status.LedgerEntry("i-1", "g4dn.xlarge", "pmc", "score", 5.0, 2.0))
    again = run_status.CostLedger.from_json(ledger.to_json())
    assert again.entries == ledger.entries
    assert again.cap_usd == 50.0


###############################################################################
# AWS policies and start-up scripts


def statements(policy: dict, sid: str) -> dict:
    return next(s for s in policy["Statement"] if s["Sid"] == sid)


def test_worker_role_reads_papers_and_uses_only_the_run_bucket() -> None:
    policy = aws_setup.worker_policy("run-bucket", "123456789012")
    s3_statements = [s for s in policy["Statement"] if s["Action"][0].startswith("s3:")]
    resources = [r for s in s3_statements for r in s["Resource"]]
    assert set(resources) == {
        f"arn:aws:s3:::{b}{suffix}"
        for b in (*aws_setup.PAPER_BUCKETS, "run-bucket")
        for suffix in ("", "/*")
    }
    # Papers are read-only
    assert statements(policy, "ReadPaperBuckets")["Action"] == ["s3:GetObject", "s3:ListBucket"]


def test_orchestrator_role_is_limited_to_the_runs_resources() -> None:
    policy = aws_setup.orchestrator_policy(
        "run-bucket",
        "123456789012",
        "arn:aws:sns:us-east-1:123456789012:t",
        "arn:aws:iam::1:role/w",
    )
    terminate = statements(policy, "TerminateOnlyTaggedServers")
    assert terminate["Condition"]["StringEquals"] == {
        "aws:ResourceTag/rsg-thread": aws.THREAD_TAG[1]
    }
    launch = statements(policy, "LaunchOnlyTaggedServers")
    assert launch["Condition"]["StringEquals"] == {
        "aws:RequestTag/rsg-thread": aws.THREAD_TAG[1]
    }
    assert statements(policy, "PassOnlyTheWorkerRole")["Resource"] == "arn:aws:iam::1:role/w"
    assert statements(policy, "ReadRunKeys")["Resource"].endswith(
        "parameter/rsg/full-processing/*"
    )
    assert (
        statements(policy, "SendAlerts")["Resource"] == "arn:aws:sns:us-east-1:123456789012:t"
    )
    # Only describe-style actions may use a wildcard resource
    for statement in policy["Statement"]:
        if statement["Resource"] == "*":
            assert all("Describe" in a or "Get" in a for a in statement["Action"])


def test_launch_plan_names_every_resource_and_the_cap() -> None:
    plan = "\n".join(aws_setup.plan_steps(10.0, "a@b.org"))
    for expected in (
        "bucket",
        aws.WORKER_PROFILE,
        aws.ORCHESTRATOR_PROFILE,
        aws_setup.TOPIC_NAME,
        "$10",
        "Parameter Store",
        "orchestrator",
        aws_setup.IDLE_ALARM_NAME,
    ):
        assert expected in plan


def test_worker_script_sets_a_shutdown_timer_and_installs_before_running() -> None:
    script = aws.worker_script("b", "polars boto3", "python -m job", watchdog_minutes=90)
    lines = script.splitlines()
    assert lines[1] == "shutdown -h +90"
    assert script.index("uv pip install polars boto3") < script.index("python -m job")
    assert script.rstrip().endswith("shutdown -h now")


def test_orchestrator_script_runs_as_a_restarting_service() -> None:
    script = aws.orchestrator_script("run-bucket", "polars")
    assert "Restart=on-failure" in script
    assert "RSG_OUTPUTS_NAME=armm-inferred-full" in script
    assert "--bucket run-bucket" in script
    assert f"shutdown -h +{aws.ORCHESTRATOR_WATCHDOG_MINUTES}" in script


def test_github_host_key_matches_githubs_published_fingerprint() -> None:
    _, key_type, key_text = aws.GITHUB_HOST_KEY.split()
    assert key_type == "ssh-ed25519"
    digest = hashlib.sha256(base64.b64decode(key_text)).digest()
    fingerprint = "SHA256:" + base64.b64encode(digest).decode().rstrip("=")
    assert fingerprint == aws.GITHUB_HOST_KEY_FINGERPRINT


def test_servers_clone_over_ssh_with_pinned_host_key_and_delete_the_keys() -> None:
    fetch = aws.worker_script("b", "polars", "python -m job", 60)
    score = aws.worker_script("b", "polars", "python -m job", 60, needs_sci_soft_models=True)
    orchestrator = aws.orchestrator_script("b", "polars")
    for script in (fetch, score, orchestrator):
        assert "StrictHostKeyChecking=yes" in script
        assert "StrictHostKeyChecking=no" not in script
        assert aws.GITHUB_HOST_KEY in script
        assert "os.O_CREAT | os.O_TRUNC, 0o600" in script
        assert "shred -u /root/.ssh/deploy-key-*" in script
        assert aws.RS_GRAPH_REPO in script
        # The code is installed only after the keys are gone
        assert script.index("shred -u") < script.index("export PYTHONPATH")
    # Fetch servers get only the rs-graph key; the others also get sci-soft-models
    assert aws.SCI_SOFT_MODELS_REPO not in fetch
    assert "deploy-key-sci-soft-models" not in fetch
    for script in (score, orchestrator):
        assert f"{aws.SCI_SOFT_MODELS_REPO} {aws.SCI_SOFT_MODELS_DIR} ai-detection" in script
        assert "deploy-key-sci-soft-models" in script


def test_workers_may_read_only_the_two_deploy_keys_in_parameter_store() -> None:
    policy = aws_setup.worker_policy("run-bucket", "123456789012")
    allowed = statements(policy, "ReadDeployKeys")["Resource"]
    assert allowed == [
        "arn:aws:ssm:us-east-1:123456789012:parameter/rsg/full-processing/deploy-key-rs-graph",
        "arn:aws:ssm:us-east-1:123456789012:parameter/rsg/full-processing/"
        "deploy-key-sci-soft-models",
    ]


def git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=repo, check=True, capture_output=True)


def test_code_check_refuses_uncommitted_and_unpushed_code(tmp_path: Path) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    git(tmp_path, "init", "--bare", str(remote))
    git(tmp_path, "init", str(repo))
    git(repo, "config", "user.email", "t@example.org")
    git(repo, "config", "user.name", "T")
    (repo / "rs_graph").mkdir()
    (repo / "rs_graph" / "a.py").write_text("x = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "first")
    git(repo, "remote", "add", "origin", str(remote))
    # Committed but not pushed
    with pytest.raises(RuntimeError, match="not pushed"):
        aws.check_code_is_pushed(repo)
    git(repo, "push", "origin", "HEAD:main")
    git(repo, "fetch", "origin")
    assert len(aws.check_code_is_pushed(repo)) == 40
    # Edited but not committed
    (repo / "rs_graph" / "a.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="Uncommitted"):
        aws.check_code_is_pushed(repo)


###############################################################################
# Secrets


def test_redact_hides_known_secrets_and_key_shapes() -> None:
    text = "token ghp_" + "a" * 36 + " and my-secret-key-123 and github_pat_" + "B" * 30
    cleaned = run_secrets.redact(text, ["my-secret-key-123"])
    assert "ghp_" not in cleaned and "my-secret-key-123" not in cleaned
    assert "github_pat_" not in cleaned
    assert cleaned.count(run_secrets.REDACTED) == 3


def test_push_secrets_reports_names_and_sizes_only() -> None:
    ssm = MagicMock()
    sizes = run_secrets.push_secrets({"github-tokens": "very-secret-value"}, ssm)
    assert sizes == {"github-tokens": len("very-secret-value")}
    assert "very-secret-value" not in str(sizes)
    call = ssm.put_parameter.call_args.kwargs
    assert call["Type"] == "SecureString"
    assert call["Name"] == "/rsg/full-processing/github-tokens"


def test_push_secrets_refuses_a_value_too_big_for_a_parameter() -> None:
    with pytest.raises(ValueError, match="4096"):
        run_secrets.push_secrets({"github-tokens": "x" * 5000}, MagicMock())


def test_deploy_keys_must_look_like_private_keys_and_never_reach_a_log(tmp_path: Path) -> None:
    (tmp_path / "gh.yml").write_text("gh")
    (tmp_path / "oa.yml").write_text("oa")
    (tmp_path / ".env").write_text("SEMANTIC_SCHOLAR_API_KEY=abc\n")
    key = "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\ndef\n-----END OPENSSH PRIVATE KEY-----\n"
    (tmp_path / "good").write_text(key)
    (tmp_path / "bad").write_text("not a key")
    files = (tmp_path / "gh.yml", tmp_path / "oa.yml", tmp_path / ".env")
    secrets = run_secrets.secret_sources(*files, {"deploy-key-rs-graph": tmp_path / "good"})
    assert secrets["deploy-key-rs-graph"] == key
    with pytest.raises(ValueError, match="not an SSH private key"):
        run_secrets.secret_sources(*files, {"deploy-key-rs-graph": tmp_path / "bad"})
    assert "abc" not in run_secrets.redact(f"oops {key} done")


def test_secret_sources_reads_the_three_files(tmp_path: Path) -> None:
    (tmp_path / "gh.yml").write_text("gh")
    (tmp_path / "oa.yml").write_text("oa")
    (tmp_path / ".env").write_text("SEMANTIC_SCHOLAR_API_KEY=abc\n")
    secrets = run_secrets.secret_sources(
        tmp_path / "gh.yml", tmp_path / "oa.yml", tmp_path / ".env"
    )
    assert secrets == {
        "github-tokens": "gh",
        "open-alex-tokens": "oa",
        "semantic-scholar-key": "abc",
    }


###############################################################################
# The orchestrator's small calculations


def test_evenly_split_deals_in_turn_and_drops_empty_groups() -> None:
    assert orchestrator.evenly_split(["a", "b", "c", "d", "e"], 2) == [
        ["a", "c", "e"],
        ["b", "d"],
    ]
    assert orchestrator.evenly_split(["a"], 4) == [["a"]]


def test_gpu_server_count_is_between_one_and_four() -> None:
    assert orchestrator.gpu_server_count(10) == 1
    assert orchestrator.gpu_server_count(650_000) == 4
    assert orchestrator.gpu_server_count(10_000_000) == 4


def test_watchdog_is_one_and_a_half_times_the_estimate_up_to_a_day() -> None:
    assert orchestrator.watchdog_hours(2) == 3
    assert orchestrator.watchdog_hours(40) == 24


def test_fetch_failure_rate() -> None:
    assert (
        orchestrator.fetch_failure_rate(pl.DataFrame({"fetch_ok": [True, True, False, True]}))
        == 0.25
    )
    assert (
        orchestrator.fetch_failure_rate(
            pl.DataFrame({"fetch_ok": []}, schema={"fetch_ok": pl.Boolean})
        )
        == 0
    )


def test_vcpu_budget_refuses_what_does_not_fit() -> None:
    budget = orchestrator.VcpuBudget(32)
    assert budget.try_acquire(16) and budget.try_acquire(16)
    assert not budget.try_acquire(4)
    budget.release(16)
    assert budget.try_acquire(4)


def test_every_source_has_a_fetch_plan() -> None:
    from rs_graph.sources.armm_inferred import sources

    assert set(orchestrator.FETCH_PLANS) == set(sources.SOURCES)
    assert (
        json.loads(orchestrator.RunConfig(sources=["pmc"], cap_usd=1).to_json())["cap_usd"] == 1
    )
