"""The Mac side of the EC2 runs: make the private bucket, presign URLs, launch the
self-terminating instance, wait, download and tear down.

It makes one private S3 bucket, uploads only rs-graph's own `armm_inferred` code, the frames
(public article IDs and fetch keys) and the ARMM input texts (public article and repository
metadata), presigns every URL the instance needs, launches an instance that terminates itself,
and deletes everything afterwards. The instance (`instance.py`) gets no AWS keys or IAM role.
Presigned URLs are secrets: they are never printed, logged or written to git.
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import dotenv_values

###############################################################################

REGION = "us-east-1"
INSTANCE_TYPE = "c7i.4xlarge"
# On-demand list price for us-east-1 (USD per hour), used for the cost report
INSTANCE_PRICE_PER_HOUR = 0.714
DISK_GB = 100
WATCHDOG_MINUTES = 180
URL_EXPIRES_SECONDS = 6 * 3600
THREAD_TAG = ("rsg-thread", "new-sources-standardize")
ARMM_MODEL = "evamxb/binary-article-repo-em-clf-optimized"
ARMM_BATCH_SIZE = 64
ARMM_SNAPSHOT_DIR = "models--evamxb--binary-article-repo-em-clf-optimized"
# The only rs-graph files the instance gets: package markers, the DOI helper and this package
CODE_PATHS = (
    "rs_graph/__init__.py",
    "rs_graph/sources/__init__.py",
    "rs_graph/utils/__init__.py",
    "rs_graph/utils/identifier_normalization.py",
    "rs_graph/sources/armm_inferred",
)
# Both kinds of instance install the same base packages (boto3 is imported by the bioRxiv
# adapter but never called there); scoring adds the model libraries on top
BASE_PACKAGES = "polars requests lxml pymupdf tqdm fsspec aiohttp boto3"
SCORE_PACKAGES = f"{BASE_PACKAGES} transformers==4.57.6 safetensors"
TORCH_PACKAGE = "torch==2.10.0"

###############################################################################
# Launch side (the Mac)


def s3_client() -> Any:
    """Return an S3 client."""
    return boto3.client("s3", region_name=REGION)


def _ec2() -> Any:
    return boto3.client("ec2", region_name=REGION)


def tag_pairs() -> list[tuple[str, str]]:
    """Return the tags every resource carries: the .env application tag, project and thread."""
    value = dotenv_values(".env").get("AWS_APPLICATION_TAG_KEY_VALUE") or ""
    if "=" in value:
        key, _, value = value.partition("=")
    else:
        key = "awsApplication"
    tags = [("project", "rs-graph"), THREAD_TAG]
    return ([(key, value)] if value else []) + tags


def _tag_set() -> list[dict[str, str]]:
    return [{"Key": k, "Value": v} for k, v in tag_pairs()]


def create_bucket() -> str:
    """Create one private, tagged bucket and return its name."""
    s3 = s3_client()
    name = f"rsg-newsources-r3-{uuid.uuid4().hex[:8]}"
    s3.create_bucket(Bucket=name)
    s3.put_public_access_block(
        Bucket=name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_tagging(Bucket=name, Tagging={"TagSet": _tag_set()})
    return name


def upload_code(bucket: str, repo_root: Path, key: str = "code/code.tar") -> None:
    """Upload a `git archive` of only rs-graph's own armm_inferred code."""
    archive = Path("/tmp") / f"rsg-code-{uuid.uuid4().hex[:6]}.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", str(archive), "HEAD", *CODE_PATHS],
        cwd=repo_root,
        check=True,
    )
    s3_client().upload_file(str(archive), bucket, key)
    archive.unlink()


def presign(
    bucket: str, key: str, method: str = "get_object", requester_pays: bool = False
) -> str:
    """Presign one object URL, valid for 6 hours."""
    client = boto3.client(
        "s3",
        region_name=REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    params: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if requester_pays:
        params["RequestPayer"] = "requester"
    return client.generate_presigned_url(method, Params=params, ExpiresIn=URL_EXPIRES_SECONDS)


def make_urls_file(
    bucket: str,
    object_keys: dict[str, str],
    requester_pays_objects: list[tuple[str, str]],
    put_names: list[str],
    weights: dict[str, str] | None = None,
    key: str = "control/urls.json",
) -> str:
    """Upload the URL map the instance reads and return a presigned GET URL for it."""
    payload = {
        "objects": {
            **{f"{bucket}/{k}": presign(bucket, k) for k in object_keys.values()},
            **{
                f"{b}/{k}": presign(b, k, requester_pays=True)
                for b, k in requester_pays_objects
            },
        },
        "put": {
            name: presign(bucket, f"out/{name}.parquet", "put_object") for name in put_names
        },
        "weights": {rel: presign(bucket, k) for rel, k in (weights or {}).items()},
    }
    s3_client().put_object(Bucket=bucket, Key=key, Body=json.dumps(payload).encode())
    return presign(bucket, key)


def bootstrap_script(
    mode: str, sources: list[str], bucket: str, code_url: str, urls_url: str, log_url: str
) -> str:
    """Return the user-data script; it never prints the URLs it is given."""
    packages = BASE_PACKAGES if mode == "fetch" else SCORE_PACKAGES
    torch_line = (
        f"uv pip install --index-url https://download.pytorch.org/whl/cpu {TORCH_PACKAGE}"
        if mode == "score"
        else ""
    )
    return f"""#!/bin/bash
shutdown -h +{WATCHDOG_MINUTES}
export HOME=/root
mkdir -p /work && cd /work
exec > /var/log/job.log 2>&1
LOG_URL='{log_url}'
upload_log() {{ curl -s -X PUT --upload-file /var/log/job.log "$LOG_URL" > /dev/null; }}
(while true; do upload_log; sleep 60; done) &
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
uv venv -p 3.12 /work/venv
. /work/venv/bin/activate
{torch_line}
uv pip install {packages}
curl -sf '{code_url}' -o code.tar && mkdir code && tar -xf code.tar -C code
curl -sf '{urls_url}' -o urls.json
export PYTHONPATH=/work/code
python -m rs_graph.sources.armm_inferred.instance {mode} --workdir /work \\
  --urls /work/urls.json --bucket {bucket} --source {" ".join(sources)}
echo "job finished with exit code $?"
sleep 5
upload_log
shutdown -h now
"""


def _latest_ubuntu_ami() -> str:
    param = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
    ssm = boto3.client("ssm", region_name=REGION)
    return ssm.get_parameter(Name=param)["Parameter"]["Value"]


def launch(user_data: str, name: str) -> str:
    """Launch one tagged instance that terminates itself when it powers off; return its ID."""
    ec2 = _ec2()
    tag_spec = [
        {
            "ResourceType": kind,
            "Tags": [*_tag_set(), {"Key": "Name", "Value": name}],
        }
        for kind in ("instance", "volume")
    ]
    response = ec2.run_instances(
        ImageId=_latest_ubuntu_ami(),
        InstanceType=INSTANCE_TYPE,
        MinCount=1,
        MaxCount=1,
        UserData=user_data,
        InstanceInitiatedShutdownBehavior="terminate",
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": DISK_GB,
                    "VolumeType": "gp3",
                    "DeleteOnTermination": True,
                },
            }
        ],
        TagSpecifications=tag_spec,
    )
    return response["Instances"][0]["InstanceId"]


def instance_state(instance_id: str) -> str:
    """Return the instance state name."""
    response = _ec2().describe_instances(InstanceIds=[instance_id])
    return response["Reservations"][0]["Instances"][0]["State"]["Name"]


def wait_for_termination(
    instance_id: str, bucket: str, log_key: str, max_minutes: int = WATCHDOG_MINUTES
) -> float:
    """Poll until the instance terminates, printing the log's tail; return hours run."""
    started = time.monotonic()
    s3 = s3_client()
    while True:
        state = instance_state(instance_id)
        try:
            tail = s3.get_object(Bucket=bucket, Key=log_key)["Body"].read().decode()[-400:]
            print(
                f"[{state}] ...{tail.splitlines()[-1] if tail.splitlines() else ''}", flush=True
            )
        except Exception:
            print(f"[{state}] no log yet", flush=True)
        if state in ("terminated", "shutting-down"):
            return (time.monotonic() - started) / 3600
        if (time.monotonic() - started) / 60 > max_minutes:
            terminate(instance_id)
            raise RuntimeError("instance ran past its time limit and was terminated")
        time.sleep(120)


def terminate(instance_id: str) -> str:
    """Terminate an instance (a no-op when it is gone) and return its confirmed state."""
    ec2 = _ec2()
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


def download_from_bucket(bucket: str, key: str, dest: Path) -> None:
    """Download one object from the run bucket."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3_client().download_file(bucket, key, str(dest))


def delete_bucket(bucket: str) -> int:
    """Empty and delete the run bucket; return the number of objects deleted."""
    s3 = s3_client()
    deleted = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objects:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": objects})
            deleted += len(objects)
    s3.delete_bucket(Bucket=bucket)
    return deleted
