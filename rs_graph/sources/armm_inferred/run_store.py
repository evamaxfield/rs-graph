"""Read and write the run bucket: parquet tables, whole files, and "done" markers.

Used by the Mac, the orchestrator, the fetch servers and the scoring servers alike. Each one
reaches the bucket with its own credentials (the Mac's, or the server's IAM role), so nothing
here holds a key.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import boto3
import polars as pl
from botocore.exceptions import ClientError

###############################################################################

REGION = "us-east-1"


class RunStore:
    """One S3 bucket, with helpers for the few kinds of file a run keeps in it."""

    def __init__(self, bucket: str) -> None:
        self.bucket = bucket
        self._client: Any = boto3.client("s3", region_name=REGION)

    def list_keys(self, prefix: str) -> list[str]:
        """Return every key under a prefix."""
        keys: list[str] = []
        for page in self._client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            keys.extend(o["Key"] for o in page.get("Contents", []))
        return keys

    def exists(self, key: str) -> bool:
        """Return whether a key exists."""
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def read_bytes(self, key: str) -> bytes:
        """Return one object's bytes."""
        return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def write_bytes(self, data: bytes, key: str) -> None:
        """Write bytes to a key."""
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def read_parquet(self, key: str) -> pl.DataFrame:
        """Read one parquet table."""
        return pl.read_parquet(io.BytesIO(self.read_bytes(key)))

    def write_parquet(self, table: pl.DataFrame, key: str) -> None:
        """Write one parquet table."""
        buffer = io.BytesIO()
        table.write_parquet(buffer)
        self.write_bytes(buffer.getvalue(), key)

    def upload_file(self, path: Path, key: str) -> None:
        """Upload a local file (in parts when it is large)."""
        self._client.upload_file(str(path), self.bucket, key)

    def download_file(self, key: str, path: Path) -> None:
        """Download a key to a local file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, key, str(path))


@contextmanager
def upload_log_while_running(
    store: RunStore, log_path: Path, key: str, every_seconds: int = 60
) -> Iterator[None]:
    """Copy a growing log file to the bucket every minute, and once more at the end.

    A server ends itself when its job ends, so the log is the only record of what happened.
    """
    stop = threading.Event()

    def upload() -> None:
        if log_path.exists():
            store.write_bytes(log_path.read_bytes(), key)

    def upload_until_stopped() -> None:
        while not stop.wait(every_seconds):
            upload()

    thread = threading.Thread(target=upload_until_stopped, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        upload()
