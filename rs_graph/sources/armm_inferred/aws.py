"""Launching and ending the servers of a full run: tags, the machine images, the start-up
scripts, and the check that the code on AWS is exactly a pushed commit.

Used by the Mac (`full_run.py`, to start the orchestrator) and by the orchestrator
(`orchestrator.py`, to start fetch and scoring servers). Every server terminates itself on
shutdown, and a shutdown timer ("watchdog") set at boot ends it even if the job hangs.
Nothing here is secret: the keys live in Parameter Store (`run_secrets.py`) and the servers
reach AWS through IAM roles, not keys.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError
from dotenv import dotenv_values

from . import run_secrets
from .run_store import RunStore

###############################################################################

REGION = "us-east-1"
THREAD_TAG = ("rsg-thread", "new-sources-full-processing")
PROJECT_TAG = ("project", "rs-graph")
WORKER_PROFILE = "rsg-fullrun-worker"
ORCHESTRATOR_PROFILE = "rsg-fullrun-orchestrator"
# The Ubuntu and GPU machine images, found through AWS's own public parameters
UBUNTU_AMI_PARAMETER = (
    "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
)
GPU_AMI_PARAMETER = (
    "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.7-ubuntu-22.04/"
    "latest/ami-id"
)
# The run bucket key that records which rs-graph commit every server clones
COMMIT_KEY = "code/COMMIT"
# The code is cloned over SSH with read-only deploy keys (one per repository)
RS_GRAPH_REPO = "git@github.com:evamaxfield/rs-graph.git"
SCI_SOFT_MODELS_REPO = "git@github.com:WeberLab-UW/sci-soft-models.git"
# The ref `pyproject.toml` pins for sci-soft-models
SCI_SOFT_MODELS_REF = "ai-detection"
RS_GRAPH_DEPLOY_KEY = run_secrets.RS_GRAPH_DEPLOY_KEY_PARAMETER
SCI_SOFT_MODELS_DEPLOY_KEY = run_secrets.SCI_SOFT_MODELS_DEPLOY_KEY_PARAMETER
DEPLOY_KEY_PARAMETERS = run_secrets.DEPLOY_KEY_PARAMETERS
# github.com's published ed25519 host key (https://docs.github.com/en/authentication/
# keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints). Pinning it means a
# server never trusts a host key it was not given. The unit tests check its fingerprint.
GITHUB_HOST_KEY = (
    "github.com ssh-ed25519 "
    "AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
)
GITHUB_HOST_KEY_FINGERPRINT = "SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU"
# vCPUs each server type counts against the account's running-instance quotas (the standard
# quota covers m7i and c7i; the G and VT quota covers g4dn)
VCPUS = {"m7i.large": 2, "c7i.xlarge": 4, "c7i.4xlarge": 16, "g4dn.xlarge": 4}
STANDARD_VCPU_QUOTA_CODE = "L-1216C47A"
GPU_VCPU_QUOTA_CODE = "L-DB2E81BA"
# The code that must be committed and pushed before a launch; servers clone that commit
CODE_PATHS = ("rs_graph",)
CLONE_DIR = "/work/rs-graph"
SCI_SOFT_MODELS_DIR = "/work/sci-soft-models"
ORCHESTRATOR_WATCHDOG_MINUTES = 14 * 24 * 60
ORCHESTRATOR_DISK_GB = 200
WORKER_DISK_GB = 100

# What each kind of server installs. Fetch servers read papers; scoring servers run the model;
# the orchestrator runs everything in `enrich.py`, so it needs RS-Graph's own dependencies.
FETCH_PACKAGES = (
    "polars pyarrow requests lxml pymupdf tqdm fsspec aiohttp boto3 backoff typer python-dotenv"
)
SCORE_PACKAGES = "polars pyarrow tqdm boto3 typer"
ORCHESTRATOR_PACKAGES = (
    "polars pandas pyarrow requests lxml tqdm backoff boto3 typer python-dotenv pyyaml "
    "pyalex ghapi gh-tokens-loader dataclasses-json sqlmodel cachetools datasets coiled "
    "prefect "
    "fsspec aiohttp"
)

###############################################################################
# Tags


def resource_tags(
    source: str | None = None, env_file: Path = Path(".env")
) -> list[dict[str, str]]:
    """Return the tags every resource carries: the `.env` application tag, project, thread."""
    value = dotenv_values(env_file).get("AWS_APPLICATION_TAG_KEY_VALUE") or ""
    key, _, tag_value = value.partition("=") if "=" in value else ("awsApplication", "", value)
    pairs = ([(key, tag_value)] if tag_value else []) + [PROJECT_TAG, THREAD_TAG]
    if source:
        pairs.append(("rsg-source", source))
    return [{"Key": k, "Value": v} for k, v in pairs]


###############################################################################
# The code on AWS: exactly one pushed commit


def check_code_is_pushed(repo_root: Path) -> str:
    """Return HEAD's commit hash, refusing to go on if the code is not exactly that commit.

    The servers clone HEAD from GitHub, so edits that are not committed would silently not
    reach them, and a commit that is not pushed could not be cloned at all.
    """

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=repo_root, check=True, capture_output=True, text=True
        ).stdout.strip()

    changed = git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    if changed:
        raise RuntimeError(f"Uncommitted changes in the code that would be sent:\n{changed}")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "--remotes", "--contains", commit):
        raise RuntimeError(f"Commit {commit} is not pushed to any remote branch")
    return commit


def record_commit(store: RunStore, repo_root: Path) -> str:
    """Check the code is pushed, record its commit in the run bucket, and return the commit.

    Every server reads the commit from the bucket and clones exactly that one.
    """
    commit = check_code_is_pushed(repo_root)
    store.write_bytes(commit.encode(), COMMIT_KEY)
    return commit


###############################################################################
# Start-up scripts

# Runs on the server before any rs-graph code exists, so it is inline: it reads the deploy keys
# it was asked for from Parameter Store into ~/.ssh (mode 600) and reads the commit to clone.
# It prints nothing, so no key can reach the log.
FETCH_DEPLOY_KEYS_PYTHON = """
import os
import boto3

ssm = boto3.client("ssm", region_name="us-east-1")
os.makedirs("/root/.ssh", mode=0o700, exist_ok=True)
for name in "KEY_NAMES".split():
    value = ssm.get_parameter(Name="PREFIX" + name, WithDecryption=True)["Parameter"]["Value"]
    descriptor = os.open("/root/.ssh/" + name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as key_file:
        key_file.write(value.rstrip("\\n") + "\\n")
commit = boto3.client("s3").get_object(Bucket=os.environ["BUCKET"], Key="COMMIT_KEY")
open("/work/commit", "w").write(commit["Body"].read().decode().strip())
"""


def _install_block(packages: str, deploy_keys: tuple[str, ...]) -> str:
    """Return the shell lines that clone the code over SSH and make a Python environment.

    `deploy_keys` names the parameters to fetch: the rs-graph key always, and the
    sci-soft-models key too when the server needs that package. The keys are deleted as soon as
    the clones are done, and github.com's host key is pinned, so SSH never asks whether to trust
    a host.
    """
    needs_sci_soft_models = SCI_SOFT_MODELS_DEPLOY_KEY in deploy_keys
    fetch_keys = (
        FETCH_DEPLOY_KEYS_PYTHON.replace("KEY_NAMES", " ".join(deploy_keys))
        .replace("PREFIX", run_secrets.PARAMETER_PREFIX)
        .replace("COMMIT_KEY", COMMIT_KEY)
    )
    packages_line = f"uv pip install {packages}"
    if needs_sci_soft_models:
        packages_line += f" {SCI_SOFT_MODELS_DIR}"
    clone_sci_soft_models = (
        f"clone {SCI_SOFT_MODELS_DEPLOY_KEY} {SCI_SOFT_MODELS_REPO} {SCI_SOFT_MODELS_DIR} "
        f"{SCI_SOFT_MODELS_REF}\n"
        if needs_sci_soft_models
        else ""
    )
    return f"""curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
uv venv -p 3.12 /work/venv
. /work/venv/bin/activate
uv pip install boto3
fail() {{ echo "$1"; shutdown -h now; exit 1; }}
python - <<'FETCH_KEYS' || fail "could not read the deploy keys"
{fetch_keys}FETCH_KEYS
echo '{GITHUB_HOST_KEY}' > /root/.ssh/known_hosts
# clone KEY_FILE URL FOLDER REF: clone with that deploy key, trusting only the pinned host
clone() {{
  export GIT_SSH_COMMAND="ssh -i /root/.ssh/$1 -o IdentitiesOnly=yes \
-o StrictHostKeyChecking=yes -o UserKnownHostsFile=/root/.ssh/known_hosts"
  git clone --quiet "$2" "$3" || fail "clone of $2 failed"
  git -C "$3" checkout --quiet "$4" || fail "checkout of $4 failed"
}}
clone {RS_GRAPH_DEPLOY_KEY} {RS_GRAPH_REPO} {CLONE_DIR} "$(cat /work/commit)"
{clone_sci_soft_models}shred -u /root/.ssh/deploy-key-*
git -C {CLONE_DIR} log -1 --format='rs-graph at %H'
{packages_line}
export PYTHONPATH={CLONE_DIR}
"""


def worker_script(
    bucket: str,
    packages: str,
    command: str,
    watchdog_minutes: int,
    needs_sci_soft_models: bool = False,
) -> str:
    """Return the start-up script for a fetch or scoring server.

    The server clones the code, installs its packages, runs `command` (a `python -m ...`
    line), and shuts down, which terminates it. The shutdown timer ends it even if the
    command hangs.
    """
    deploy_keys = DEPLOY_KEY_PARAMETERS if needs_sci_soft_models else (RS_GRAPH_DEPLOY_KEY,)
    return f"""#!/bin/bash
shutdown -h +{watchdog_minutes}
export HOME=/root BUCKET={bucket}
mkdir -p /work && cd /work
exec > /var/log/job.log 2>&1
{_install_block(packages, deploy_keys)}
{command}
echo "job finished with exit code $?"
sleep 5
shutdown -h now
"""


def orchestrator_script(bucket: str, packages: str) -> str:
    """Return the start-up script for the orchestrator: clone, install, then run as a service.

    systemd restarts the service after a crash, and the orchestrator resumes from the files
    already in the run bucket, so a restart loses only the shard in progress.
    """
    unit = f"""[Unit]
Description=rs-graph full-run orchestrator
After=network-online.target

[Service]
Environment=PYTHONPATH={CLONE_DIR} RSG_DATA_ROOT=/work/data RSG_OUTPUTS_NAME=armm-inferred-full
WorkingDirectory=/work
ExecStart=/work/venv/bin/python -m rs_graph.sources.armm_inferred.orchestrator \\
  run --bucket {bucket}
StandardOutput=append:/var/log/orchestrator.log
StandardError=append:/var/log/orchestrator.log
Restart=on-failure
RestartSec=60

[Install]
WantedBy=multi-user.target
"""
    return f"""#!/bin/bash
shutdown -h +{ORCHESTRATOR_WATCHDOG_MINUTES}
export HOME=/root BUCKET={bucket}
mkdir -p /work/data && cd /work
exec > /var/log/bootstrap.log 2>&1
{_install_block(packages, DEPLOY_KEY_PARAMETERS)}
cat > /etc/systemd/system/rsg-orchestrator.service <<'UNIT'
{unit}UNIT
systemctl daemon-reload
systemctl enable --now rsg-orchestrator
"""


###############################################################################
# Servers


def ami_id(parameter: str) -> str:
    """Return the current machine image ID that an AWS public parameter points to."""
    ssm = boto3.client("ssm", region_name=REGION)
    return ssm.get_parameter(Name=parameter)["Parameter"]["Value"]


def launch(
    user_data: str,
    name: str,
    instance_type: str,
    profile_name: str,
    source: str | None = None,
    disk_gb: int = WORKER_DISK_GB,
    gpu: bool = False,
    env_file: Path = Path(".env"),
) -> str:
    """Launch one tagged server that terminates itself when it powers off; return its ID."""
    tags = resource_tags(source, env_file)
    response = boto3.client("ec2", region_name=REGION).run_instances(
        ImageId=ami_id(GPU_AMI_PARAMETER if gpu else UBUNTU_AMI_PARAMETER),
        InstanceType=instance_type,
        MinCount=1,
        MaxCount=1,
        UserData=user_data,
        IamInstanceProfile={"Name": profile_name},
        InstanceInitiatedShutdownBehavior="terminate",
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": disk_gb,
                    "VolumeType": "gp3",
                    "DeleteOnTermination": True,
                },
            }
        ],
        TagSpecifications=[
            {"ResourceType": kind, "Tags": [*tags, {"Key": "Name", "Value": name}]}
            for kind in ("instance", "volume")
        ],
    )
    return response["Instances"][0]["InstanceId"]


def instance_state(instance_id: str) -> str:
    """Return a server's state name (`pending`, `running`, `terminated`, ...)."""
    response = boto3.client("ec2", region_name=REGION).describe_instances(
        InstanceIds=[instance_id]
    )
    return response["Reservations"][0]["Instances"][0]["State"]["Name"]


def is_ended(instance_id: str) -> bool:
    """Return whether a server has terminated (or never existed)."""
    try:
        return instance_state(instance_id) in ("terminated", "shutting-down")
    except ClientError as error:
        if "InvalidInstanceID" in str(error):
            return True
        raise


def terminate(instance_id: str) -> str:
    """Terminate a server (a no-op when it is gone) and return its confirmed state."""
    ec2: Any = boto3.client("ec2", region_name=REGION)
    try:
        ec2.terminate_instances(InstanceIds=[instance_id])
    except ClientError as error:
        if "InvalidInstanceID.NotFound" not in str(error):
            raise
        return "gone"
    for _ in range(30):
        state = instance_state(instance_id)
        if state == "terminated":
            return state
        time.sleep(10)
    return instance_state(instance_id)


def tagged_instance_ids() -> list[str]:
    """Return the IDs of every live server carrying this run's thread tag."""
    response = boto3.client("ec2", region_name=REGION).describe_instances(
        Filters=[
            {"Name": f"tag:{THREAD_TAG[0]}", "Values": [THREAD_TAG[1]]},
            {
                "Name": "instance-state-name",
                "Values": ["pending", "running", "stopping", "stopped"],
            },
        ]
    )
    return [i["InstanceId"] for r in response["Reservations"] for i in r["Instances"]]
