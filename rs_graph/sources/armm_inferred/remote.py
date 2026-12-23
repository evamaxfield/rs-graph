"""Run paper fetching and ARMM scoring on short-lived EC2 instances with nothing private.

Two halves live here. The launch side runs on the Mac with AWS credentials: it makes one private
S3 bucket, uploads only rs-graph's own `armm_inferred` code, the frames (public article IDs and
fetch keys), the ARMM input texts (public article and repository metadata) and the ARMM weights,
presigns the URLs the instance needs, launches an instance that terminates itself, and tears
everything down. The instance side runs `python -m rs_graph.sources.armm_inferred.remote
fetch|score|fetch-one` and needs only a plain environment: no AWS keys, no IAM role, no tokens,
no sci-soft-models code and no RS-Graph tables. Presigned URLs are secrets: they are never
printed, logged or written to git.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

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
CODE_PATHS = (
    "rs_graph/__init__.py",
    "rs_graph/sources/__init__.py",
    "rs_graph/sources/armm_inferred",
)
FETCH_PACKAGES = "polars requests lxml pymupdf backoff tqdm"
SCORE_PACKAGES = "transformers==4.57.6 safetensors polars requests tqdm"
TORCH_PACKAGE = "torch==2.10.0"

###############################################################################
# Instance side


def _put(url: str, path: Path) -> None:
    with open(path, "rb") as f:
        requests.put(url, data=f, timeout=600).raise_for_status()


def _get_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=1 << 22):
                f.write(chunk)


def _urls(path: str) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def fetch_one(source_name: str, workdir: str, urls_path: str, bucket: str) -> None:
    """Fetch and read one source's frame, then upload its links and fetch tables."""
    import polars as pl

    from . import documents, pipeline

    urls = _urls(urls_path)
    work = Path(workdir)
    frame_path = work / "frames" / f"{source_name}.parquet"
    _get_file(urls["objects"][f"{bucket}/frames/{source_name}.parquet"], frame_path)
    source = importlib.import_module(f"{__package__}.{source_name}").SOURCE
    links_df, fetch_df = pipeline.extract_links(
        source, pl.read_parquet(frame_path), documents.Reader(urls["objects"])
    )
    for kind, table in (("links", links_df), ("fetch", fetch_df)):
        out = work / "out" / f"{source_name}-{kind}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(out)
        _put(urls["put"][f"{source_name}-{kind}"], out)
    print(f"{source_name}: {len(links_df)} links from {len(fetch_df)} articles", flush=True)


def fetch_all(sources: list[str], workdir: str, urls_path: str, bucket: str) -> None:
    """Run every source as its own process, in parallel, and wait for all of them."""
    processes = {
        name: subprocess.Popen(
            [
                sys.executable,
                "-m",
                __spec__.name if __spec__ else "rs_graph.sources.armm_inferred.remote",
                "fetch-one",
                "--source",
                name,
                "--workdir",
                workdir,
                "--urls",
                urls_path,
                "--bucket",
                bucket,
            ]
        )
        for name in sources
    }
    for name, process in processes.items():
        print(f"{name} exited with {process.wait()}", flush=True)


def score(sources: list[str], workdir: str, urls_path: str, bucket: str) -> None:
    """Load the ARMM from presigned weights and score every source's input texts."""
    work = Path(workdir)
    # Hugging Face reads these when it is imported, so they are set before the imports
    os.environ.update(HF_HOME=str(work / "hf"), HF_HUB_OFFLINE="1")
    import polars as pl
    import torch
    from tqdm import tqdm
    from transformers import pipeline as hf_pipeline

    urls = _urls(urls_path)
    hub = work / "hf" / "hub" / ARMM_SNAPSHOT_DIR
    for relpath, url in urls["weights"].items():
        _get_file(url, hub / relpath)
    classifier = hf_pipeline(
        "text-classification",
        model=ARMM_MODEL,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
    )
    for name in sources:
        path = work / "inputs" / f"{name}.parquet"
        _get_file(urls["objects"][f"{bucket}/inputs/{name}.parquet"], path)
        inputs = pl.read_parquet(path)
        # Longest texts last so each batch pads to a similar length
        inputs = inputs.with_columns(pl.col("text").str.len_chars().alias("_n")).sort("_n")
        ids, texts = inputs["pair_id"].to_list(), inputs["text"].to_list()
        labels: list[str] = []
        scores: list[float] = []
        for start in tqdm(range(0, len(texts), ARMM_BATCH_SIZE), desc=name, mininterval=30):
            for result in classifier(texts[start : start + ARMM_BATCH_SIZE]):
                labels.append(result["label"])
                scores.append(float(result["score"]))
        out = work / "out" / f"{name}-armm-scores.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"pair_id": ids, "label": labels, "score": scores}).write_parquet(out)
        _put(urls["put"][f"{name}-armm-scores"], out)
        print(f"{name}: scored {len(ids)}", flush=True)


###############################################################################
# Launch side (the Mac)


def _s3() -> Any:
    import boto3

    return boto3.client("s3", region_name=REGION)


def _ec2() -> Any:
    import boto3

    return boto3.client("ec2", region_name=REGION)


def tag_pairs() -> list[tuple[str, str]]:
    """Return the tags every resource carries: the .env application tag, project and thread."""
    from dotenv import dotenv_values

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
    s3 = _s3()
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
    _s3().upload_file(str(archive), bucket, key)
    archive.unlink()


def upload_weights(bucket: str, weights_dir: Path) -> dict[str, str]:
    """Upload the ARMM snapshot files; return {relative path: S3 key}."""
    s3 = _s3()
    keys: dict[str, str] = {}
    for path in sorted(p for p in weights_dir.rglob("*") if p.is_file() or p.is_symlink()):
        relpath = path.relative_to(weights_dir).as_posix()
        key = f"weights/{relpath}"
        s3.upload_file(str(path.resolve()), bucket, key)
        keys[relpath] = key
    return keys


def presign(bucket: str, key: str, method: str = "get_object", requester: bool = False) -> str:
    """Presign one object URL, valid for 6 hours."""
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        region_name=REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    params: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if requester:
        params["RequestPayer"] = "requester"
    return client.generate_presigned_url(method, Params=params, ExpiresIn=URL_EXPIRES_SECONDS)


def make_urls_file(
    bucket: str,
    object_keys: dict[str, str],
    requester_objects: list[tuple[str, str]],
    put_names: list[str],
    weights: dict[str, str] | None = None,
    key: str = "control/urls.json",
) -> str:
    """Upload the URL map the instance reads and return a presigned GET URL for it."""
    payload = {
        "objects": {
            **{f"{bucket}/{k}": presign(bucket, k) for k in object_keys.values()},
            **{f"{b}/{k}": presign(b, k, requester=True) for b, k in requester_objects},
        },
        "put": {
            name: presign(bucket, f"out/{name}.parquet", "put_object") for name in put_names
        },
        "weights": {rel: presign(bucket, k) for rel, k in (weights or {}).items()},
    }
    _s3().put_object(Bucket=bucket, Key=key, Body=json.dumps(payload).encode())
    return presign(bucket, key)


def bootstrap_script(
    mode: str, sources: list[str], bucket: str, code_url: str, urls_url: str, log_url: str
) -> str:
    """Return the user-data script; it never prints the URLs it is given."""
    packages = FETCH_PACKAGES if mode == "fetch" else SCORE_PACKAGES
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
python -m rs_graph.sources.armm_inferred.remote {mode} --workdir /work \\
  --urls /work/urls.json --bucket {bucket} --source {" ".join(sources)}
echo "job finished with exit code $?"
sleep 5
upload_log
shutdown -h now
"""


def _latest_ubuntu_ami() -> str:
    param = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
    import boto3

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
    s3 = _s3()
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
    from botocore.exceptions import ClientError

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


def download(bucket: str, key: str, dest: Path) -> None:
    """Download one object from the run bucket."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _s3().download_file(bucket, key, str(dest))


def delete_bucket(bucket: str) -> int:
    """Empty and delete the run bucket; return the number of objects deleted."""
    s3 = _s3()
    deleted = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objects:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": objects})
            deleted += len(objects)
    s3.delete_bucket(Bucket=bucket)
    return deleted


def utc_now() -> str:
    """Return the current UTC time as text."""
    return datetime.now(UTC).isoformat(timespec="seconds")


###############################################################################


def main() -> None:
    """Instance entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fetch", "fetch-one", "score"])
    parser.add_argument("--source", nargs="+", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--urls", required=True)
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()
    if args.mode == "fetch-one":
        fetch_one(args.source[0], args.workdir, args.urls, args.bucket)
    elif args.mode == "fetch":
        fetch_all(args.source, args.workdir, args.urls, args.bucket)
    else:
        score(args.source, args.workdir, args.urls, args.bucket)


if __name__ == "__main__":
    main()
