"""HTTP for the readers and lookups: one retrying GET, a shared rate limiter, OSF downloads
and ranged reads of S3 objects through presigned URLs.

Runs on the fetch instance as well as on the Mac, so it imports only `requests`, `fsspec` and
the standard library.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import fsspec
import requests

###############################################################################

USER_AGENT = "rs-graph-research-client (https://github.com/evamaxfield/rs-graph)"
HTTP_TIMEOUT_SECONDS = 60
# Statuses that mean "this file is not public (or is gone)", so there is nothing to retry
NOT_PUBLIC_STATUSES = (403, 404)

# OSF (PsyArXiv, SocArXiv) serves files and a JSON API, both with a strict rate limit
OSF_BATCH = 50
OSF_DOWNLOAD = "https://osf.io/download/{file_id}/"
OSF_FILES = "https://files.osf.io/v1/resources/{preprint_id}/providers/osfstorage/{file_id}"
OSF_TIMEOUT_SECONDS = 120
OSF_MAX_FILE_BYTES = 80_000_000
OSF_RATE_LIMIT_PAUSE_SECONDS = 90.0

# One thread-safe filesystem for every ranged read. `encoded=True` stops fsspec from
# re-encoding the signature in a presigned URL's query string, which would break it.
HTTP_FILESYSTEM = fsspec.filesystem("http", encoded=True)
S3_RANGE_BLOCK_BYTES = 1 << 18
DOWNLOAD_CHUNK_BYTES = 1 << 22

# Presigned URLs for the objects an instance may read, keyed "bucket/key"
ObjectUrls = dict[str, str]

# Each thread keeps its own requests session (sessions are not safely shared across threads)
_THREAD_LOCAL = threading.local()

###############################################################################
# Plain requests: a session per thread, a rate limiter, and one retrying GET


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
    client error raises. Raises RuntimeError when every try failed. A shared `limiter` spaces
    out requests across threads and is pushed back after a 429; without one, a 429 just waits.
    """
    for _ in range(tries):
        if limiter is not None:
            limiter.wait()
        try:
            response = thread_session().get(url, params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(error_wait_seconds)
            continue
        if response.status_code == 429:
            if limiter is not None:
                limiter.pause(rate_limit_wait_seconds)
            else:
                time.sleep(rate_limit_wait_seconds)
            continue
        if response.status_code in not_public_statuses:
            return None
        if response.status_code >= 500:
            time.sleep(error_wait_seconds)
            continue
        response.raise_for_status()
        return response
    raise RuntimeError(f"GET failed after {tries} tries: {url}")


###############################################################################
# OSF


def download_osf_file(
    file_id: str, limiter: RateLimiter, preprint_id: str | None = None, tries: int = 8
) -> bytes | None:
    """Download an OSF file within OSF's rate limit; None when it is gone or not public."""
    # files.osf.io is where osf.io/download redirects, so going there halves the requests
    url = (
        OSF_FILES.format(preprint_id=preprint_id, file_id=file_id)
        if preprint_id
        else OSF_DOWNLOAD.format(file_id=file_id)
    )
    response = get_with_retries(
        url,
        limiter=limiter,
        not_public_statuses=(401, 403, 404, 410),
        tries=tries,
        error_wait_seconds=10.0,
        rate_limit_wait_seconds=OSF_RATE_LIMIT_PAUSE_SECONDS,
        timeout=OSF_TIMEOUT_SECONDS,
    )
    if response is None:
        return None
    if len(response.content) > OSF_MAX_FILE_BYTES:
        raise ValueError(f"file too large: {len(response.content)} bytes")
    return response.content


def osf_get_json(
    url: str, limiter: RateLimiter, params: dict[str, Any] | None = None, tries: int = 6
) -> dict[str, Any]:
    """GET one OSF API page as JSON, pausing on 429 and retrying server errors."""
    response = get_with_retries(
        url,
        params,
        limiter=limiter,
        not_public_statuses=(),
        tries=tries,
        rate_limit_wait_seconds=OSF_RATE_LIMIT_PAUSE_SECONDS,
        timeout=OSF_TIMEOUT_SECONDS,
    )
    assert response is not None
    return response.json()


###############################################################################
# S3 objects, read through presigned URLs (the instance has no AWS credentials)


def requester_pays_header(url: str) -> dict[str, str]:
    """Return the header a requester-pays URL was signed with, which must be sent too."""
    signed_headers = parse_qs(urlparse(url).query).get("X-Amz-SignedHeaders", [""])[0]
    if "x-amz-request-payer" in signed_headers:
        return {"x-amz-request-payer": "requester"}
    return {}


def open_s3_object(url: str, size: int) -> fsspec.spec.AbstractBufferedFile:
    """Open one S3 object by presigned URL as a seekable file that reads with ranged GETs.

    Giving the size stops fsspec from sending a HEAD request, which a presigned GET URL refuses.
    """
    return HTTP_FILESYSTEM.open(
        url,
        "rb",
        size=size,
        block_size=S3_RANGE_BLOCK_BYTES,
        headers=requester_pays_header(url),
    )


def download_url_to(url: str, destination: Path) -> None:
    """Stream one whole object from a presigned URL to a file (via a .part file)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_suffix(destination.suffix + ".part")
    with requests.get(
        url, headers=requester_pays_header(url), stream=True, timeout=600
    ) as response:
        response.raise_for_status()
        with open(partial_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                f.write(chunk)
    partial_path.replace(destination)


def upload_to_url(url: str, path: Path) -> None:
    """PUT one file to a presigned upload URL."""
    with open(path, "rb") as f:
        requests.put(url, data=f, timeout=600).raise_for_status()
