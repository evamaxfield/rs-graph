"""HTTP for the readers and lookups: one retrying GET, a shared rate limiter, and ranged reads
of S3 objects.

Runs on the fetch servers as well as on the Mac, so it imports only `requests`, `fsspec`,
`boto3`, `backoff` and the standard library.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import backoff
import boto3
import fsspec
import requests
from botocore.config import Config

###############################################################################

USER_AGENT = "rs-graph-research-client (https://github.com/evamaxfield/rs-graph)"
HTTP_TIMEOUT_SECONDS = 60
# Statuses that mean "this file is not public (or is gone)", so there is nothing to retry
NOT_PUBLIC_STATUSES = (403, 404)

S3_REGION = "us-east-1"
# Seconds a just-in-time presigned URL stays valid; it only has to outlive one object's reads
PRESIGNED_URL_SECONDS = 3600
S3_RANGE_BLOCK_BYTES = 1 << 18
# `encoded=True` stops fsspec from re-encoding the signature in a presigned URL's query string
HTTP_FILESYSTEM = fsspec.filesystem("http", encoded=True)

# Each thread keeps its own requests session (sessions are not safely shared across threads)
_THREAD_LOCAL = threading.local()

###############################################################################
# Plain requests: a session per thread, a rate limiter, and one retrying GET


class TransientHttpError(requests.RequestException):
    """A response worth trying again: a rate limit (429) or a server error (5xx)."""


def thread_session() -> requests.Session:
    """Return this thread's requests session, creating it on first use."""
    if not hasattr(_THREAD_LOCAL, "session"):
        _THREAD_LOCAL.session = requests.Session()
        _THREAD_LOCAL.session.headers["User-Agent"] = USER_AGENT
    return _THREAD_LOCAL.session


class RateLimiter:
    """Space requests across all threads, and push everyone back after a 429."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        """Block until this thread's request slot."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def pause(self, seconds: float) -> None:
        """Push every thread's next slot back, after a 429."""
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


def get_with_retries(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    limiter: RateLimiter | None = None,
    not_public_statuses: tuple[int, ...] = NOT_PUBLIC_STATUSES,
    tries: int = 4,
    error_wait_seconds: float = 5.0,
    rate_limit_wait_seconds: float = 30.0,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> requests.Response | None:
    """GET a URL, retrying network errors, server errors (5xx) and rate limits (429).

    Returns None when the server says the file is not public (`not_public_statuses`). Any other
    client error raises `requests.HTTPError`. When every try failed the last error is raised
    (a `requests.RequestException`). A shared `limiter` spaces out requests across threads and
    is pushed back after a 429; without one, a 429 just waits.
    """

    def get_once() -> requests.Response | None:
        if limiter is not None:
            limiter.wait()
        response = thread_session().get(url, params=params, timeout=timeout)
        if response.status_code == 429:
            if limiter is not None:
                limiter.pause(rate_limit_wait_seconds)
            else:
                time.sleep(rate_limit_wait_seconds)
            raise TransientHttpError(f"429 rate limited: {url}")
        if response.status_code in not_public_statuses:
            return None
        if response.status_code >= 500:
            raise TransientHttpError(f"{response.status_code} server error: {url}")
        response.raise_for_status()
        return response

    # Network errors and the transient statuses above are retried, waiting longer each time
    retrying = backoff.on_exception(
        backoff.expo,
        (requests.ConnectionError, requests.Timeout, TransientHttpError),
        max_tries=tries,
        factor=error_wait_seconds,
        jitter=None,
        logger=None,
    )
    return retrying(get_once)()


###############################################################################
# S3 objects, read in ranges (the server's IAM role signs each URL as it is opened)


def s3_client() -> Any:
    """Return an S3 client (credentials come from the environment or the server's IAM role)."""
    return boto3.client("s3", region_name=S3_REGION)


def open_s3_object(
    bucket: str, key: str, size: int, requester_pays: bool = True
) -> fsspec.spec.AbstractBufferedFile:
    """Open one S3 object as a seekable file that reads with ranged GETs.

    A fresh presigned URL is made for each object, so it never expires mid-run (a role's
    credentials rotate, and the URL is only used by this process). Giving the size stops fsspec
    from sending a HEAD request, which a presigned GET URL refuses.
    """
    params: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if requester_pays:
        params["RequestPayer"] = "requester"
    client = boto3.client(
        "s3",
        region_name=S3_REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    url = client.generate_presigned_url(
        "get_object", Params=params, ExpiresIn=PRESIGNED_URL_SECONDS
    )
    # A requester-pays URL was signed with this header, so it must be sent too
    headers = {"x-amz-request-payer": "requester"} if requester_pays else {}
    return HTTP_FILESYSTEM.open(
        url, "rb", size=size, block_size=S3_RANGE_BLOCK_BYTES, headers=headers
    )
