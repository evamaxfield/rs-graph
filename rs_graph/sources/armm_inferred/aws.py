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
import tempfile
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError
from dotenv import dotenv_values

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
CODE_KEY = "code/code.tar"
COMMIT_KEY = "code/COMMIT"
# vCPUs each server type counts against the account's running-instance quotas (the standard
# quota covers m7i and c7i; the G and VT quota covers g4dn)
VCPUS = {"m7i.large": 2, "c7i.xlarge": 4, "c7i.4xlarge": 16, "g4dn.xlarge": 4}
STANDARD_VCPU_QUOTA_CODE = "L-1216C47A"
GPU_VCPU_QUOTA_CODE = "L-DB2E81BA"
# What `git archive` packs: the whole package, which every server puts on its PYTHONPATH
CODE_PATHS = ("rs_graph",)
ORCHESTRATOR_WATCHDOG_MINUTES = 14 * 24 * 60
ORCHESTRATOR_DISK_GB = 200
WORKER_DISK_GB = 100

# What each kind of server installs. Fetch servers read papers; scoring servers run the model;
# the orchestrator runs everything in `enrich.py`, so it needs RS-Graph's own dependencies.
FETCH_PACKAGES = (
    "polars pyarrow requests lxml pymupdf tqdm fsspec aiohttp boto3 backoff typer python-dotenv"
)
SCORE_PACKAGES = "polars pyarrow tqdm boto3 typer {sci_soft_models}"
ORCHESTRATOR_PACKAGES = (
    "polars pandas pyarrow requests lxml tqdm backoff boto3 typer python-dotenv pyyaml "
    "pyalex ghapi gh-tokens-loader dataclasses-json sqlmodel cachetools datasets coiled "
    "prefect "
    "fsspec aiohttp {sci_soft_models}"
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

    The servers run `git archive HEAD`, so edits that are not committed would silently not
    reach them, and a commit that is not pushed could not be found again later.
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


def upload_code(store: RunStore, repo_root: Path) -> str:
    """Upload a `git archive` of the pushed HEAD to the run bucket; return the commit hash."""
    commit = check_code_is_pushed(repo_root)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "code.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", "-o", str(archive), commit, *CODE_PATHS],
            cwd=repo_root,
            check=True,
        )
        store.upload_file(archive, CODE_KEY)
    store.write_bytes(commit.encode(), COMMIT_KEY)
    return commit


###############################################################################
# Start-up scripts


def _install_block(packages: str) -> str:
    """Return the shell lines that make a Python environment with the packages."""
    return f"""curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
uv venv -p 3.12 /work/venv
. /work/venv/bin/activate
uv pip install {packages}
python -c "import boto3; boto3.client('s3').download_file('$BUCKET', '{CODE_KEY}', 'code.tar')"
mkdir -p /work/code && tar -xf /work/code.tar -C /work/code
export PYTHONPATH=/work/code
"""


def worker_script(bucket: str, packages: str, command: str, watchdog_minutes: int) -> str:
    """Return the start-up script for a fetch or scoring server.

    The server installs its packages, runs `command` (a `python -m ...` line), and shuts down,
    which terminates it. The shutdown timer ends it even if the command hangs.
    """
    return f"""#!/bin/bash
shutdown -h +{watchdog_minutes}
export HOME=/root BUCKET={bucket}
mkdir -p /work && cd /work
exec > /var/log/job.log 2>&1
{_install_block(packages)}
{command}
echo "job finished with exit code $?"
sleep 5
shutdown -h now
"""


def orchestrator_script(bucket: str, packages: str) -> str:
    """Return the start-up script for the orchestrator: install, then run it as a service.

    systemd restarts the service after a crash, and the orchestrator resumes from the files
    already in the run bucket, so a restart loses only the shard in progress.
    """
    unit = f"""[Unit]
Description=rs-graph full-run orchestrator
After=network-online.target

[Service]
Environment=PYTHONPATH=/work/code RSG_DATA_ROOT=/work/data RSG_OUTPUTS_NAME=armm-inferred-full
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
{_install_block(packages)}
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
