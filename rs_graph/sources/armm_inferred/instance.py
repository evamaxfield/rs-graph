"""What runs on the EC2 server: fetch papers or score pairs, using only presigned URLs.

The instance runs `python -m rs_graph.sources.armm_inferred.instance fetch|score|fetch-one` and
needs only a plain environment: no AWS keys, no IAM role, no tokens, no sci-soft-models code
and no RS-Graph tables. `aws.py` (on the Mac) builds the bucket, the URL file and the launch
script. Presigned URLs are secrets: they are never printed, logged or written to git.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

from . import extract, http_fetch, sources

###############################################################################

ARMM_MODEL = "evamxb/binary-article-repo-em-clf-optimized"
ARMM_BATCH_SIZE = 64
ARMM_SNAPSHOT_DIR = "models--evamxb--binary-article-repo-em-clf-optimized"

###############################################################################


def read_url_map(path: str) -> dict[str, Any]:
    """Read the URL file the launcher uploaded: presigned `objects`, `put` and `weights`."""
    with open(path) as f:
        return json.load(f)


def fetch_one(source_name: str, workdir: str, urls_path: str, bucket: str) -> None:
    """Fetch and read one source's frame, then upload its links and fetch tables."""
    urls = read_url_map(urls_path)
    work = Path(workdir)
    frame_path = work / "frames" / f"{source_name}.parquet"
    http_fetch.download_url_to(
        urls["objects"][f"{bucket}/frames/{source_name}.parquet"], frame_path
    )
    links_df, fetch_df = extract.extract_links(
        sources.SOURCES[source_name], pl.read_parquet(frame_path), urls["objects"]
    )
    for table_name, table in (("links", links_df), ("fetch", fetch_df)):
        out = work / "out" / f"{source_name}-{table_name}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(out)
        http_fetch.upload_to_url(urls["put"][f"{source_name}-{table_name}"], out)
    print(f"{source_name}: {len(links_df)} links from {len(fetch_df)} articles", flush=True)


def fetch_all(source_names: list[str], workdir: str, urls_path: str, bucket: str) -> None:
    """Run every source as its own process, in parallel, and wait for all of them."""
    processes = {
        name: subprocess.Popen(
            [
                sys.executable,
                "-m",
                __spec__.name if __spec__ else "rs_graph.sources.armm_inferred.instance",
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
        for name in source_names
    }
    for name, process in processes.items():
        print(f"{name} exited with {process.wait()}", flush=True)


def score_pairs(source_names: list[str], workdir: str, urls_path: str, bucket: str) -> None:
    """Load the ARMM from presigned weights and score every source's input texts."""
    work = Path(workdir)
    # Hugging Face reads these when it is imported, so they must be set before the import
    # below. torch and transformers are imported here, and not at the top, for that reason.
    os.environ.update(HF_HOME=str(work / "hf"), HF_HUB_OFFLINE="1")
    import torch
    from transformers import pipeline as hf_pipeline

    urls = read_url_map(urls_path)
    # Put the model files where Hugging Face's offline cache expects them
    hub = work / "hf" / "hub" / ARMM_SNAPSHOT_DIR
    for relative_path, url in urls["weights"].items():
        http_fetch.download_url_to(url, hub / relative_path)
    classifier = hf_pipeline(
        "text-classification",
        model=ARMM_MODEL,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
    )
    for name in source_names:
        path = work / "inputs" / f"{name}.parquet"
        http_fetch.download_url_to(urls["objects"][f"{bucket}/inputs/{name}.parquet"], path)
        inputs = pl.read_parquet(path)
        # Longest texts last so each batch pads to a similar length
        inputs = inputs.with_columns(pl.col("text").str.len_chars().alias("_n")).sort("_n")
        pair_ids, texts = inputs["pair_id"].to_list(), inputs["text"].to_list()
        labels: list[str] = []
        confidences: list[float] = []
        for start in tqdm(range(0, len(texts), ARMM_BATCH_SIZE), desc=name, mininterval=30):
            for result in classifier(texts[start : start + ARMM_BATCH_SIZE]):
                labels.append(result["label"])
                confidences.append(float(result["score"]))
        out = work / "out" / f"{name}-armm-scores.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {"pair_id": pair_ids, "label": labels, "score": confidences}
        ).write_parquet(out)
        http_fetch.upload_to_url(urls["put"][f"{name}-armm-scores"], out)
        print(f"{name}: scored {len(pair_ids)}", flush=True)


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
        score_pairs(args.source, args.workdir, args.urls, args.bucket)


if __name__ == "__main__":
    main()
