"""Cache each API response on disk and record every call in the API-response table, so a run
can be audited and resumed.

Every lookup (Semantic Scholar, OpenAlex, GitHub and each source's published-DOI APIs) saves
its raw answer as one gzipped JSON file per key, and adds one row to the API-response table
(`RESPONSES_SCHEMA` in `extract.py`) whether the call worked or not. A rerun reads the files
instead of calling the API again.

Two kinds of failure are told apart, because they need different handling on a long run:
- A **definite failure** is the API saying for certain that the key has no answer (a missing
  repository, a repository blocked for legal reasons). It is cached as a "negative" entry, so
  it is not asked again, unless the run is started with `retry_negative`.
- A **temporary failure** (a timeout, a 5xx, a rate limit) is recorded in the response table but
  never cached, so the next run tries the key again.

Cache files written by earlier runs are plain `.json`; they are still read.
"""

from __future__ import annotations

import gzip
import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import requests
from lxml import etree
from tqdm import tqdm

###############################################################################

# Errors a lookup is expected to raise; anything else is a bug and should stop the run
LOOKUP_ERRORS = (requests.RequestException, RuntimeError, ValueError, etree.XMLSyntaxError)
ERROR_TEXT_CHARS = 300
GZIP_SUFFIX = ".json.gz"
PLAIN_SUFFIX = ".json"
# A negative entry is stored as {NEGATIVE_KEY: "why the API said there is no answer"}
NEGATIVE_KEY = "__definite_failure__"


class DefiniteFailureError(Exception):
    """Raised by a fetch function when the API says for certain that the key has no answer."""


class CachedEntry(NamedTuple):
    """What the cache holds for one key: data (or negative reason) and when it was saved."""

    data: Any
    saved_at: str
    negative_reason: str | None = None


###############################################################################


def utc_timestamp() -> str:
    """Return the current UTC time as text, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def safe_name(key: str) -> str:
    """Return a string safe to use as a file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def write_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a .tmp file beside the target, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # One .tmp name per thread, since two lookups of one key can finish at the same time
    tmp_path = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def error_text(error: BaseException) -> str:
    """Return a short "ErrorType: message" text for the response table."""
    return f"{type(error).__name__}: {error}"[:ERROR_TEXT_CHARS]


def response_row(
    api: str,
    key: str,
    ok: bool,
    error: str | None,
    retrieved_at: str,
    response: Any,
    negative: bool = False,
) -> dict[str, Any]:
    """Return one row of the API-response table."""
    return {
        "api": api,
        "key": key,
        "ok": ok,
        "negative": negative,
        "error": error,
        "retrieved_at": retrieved_at,
        "response_json": json.dumps(response) if response is not None else None,
    }


###############################################################################
# One file per key


def read_cache(folder: Path, key: str) -> CachedEntry | None:
    """Return the cache entry for a key, or None if the key has never been answered."""
    for suffix in (GZIP_SUFFIX, PLAIN_SUFFIX):
        path = folder / f"{safe_name(key)}{suffix}"
        if not path.exists():
            continue
        raw = path.read_bytes()
        data = json.loads(gzip.decompress(raw) if suffix == GZIP_SUFFIX else raw)
        saved_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(
            timespec="seconds"
        )
        if isinstance(data, dict) and NEGATIVE_KEY in data:
            return CachedEntry(None, saved_at, str(data[NEGATIVE_KEY]))
        return CachedEntry(data, saved_at)
    return None


def write_cache(folder: Path, key: str, data: Any) -> None:
    """Save one answer (or, for a `{NEGATIVE_KEY: reason}` dict, one definite failure)."""
    write_atomic(
        folder / f"{safe_name(key)}{GZIP_SUFFIX}", gzip.compress(json.dumps(data).encode())
    )


def cached_api_call(
    api: str,
    key: str,
    folder: Path,
    fetch: Callable[[], Any],
    responses: list[dict[str, Any]],
    catch: tuple[type[BaseException], ...] = LOOKUP_ERRORS,
    retry_negative: bool = False,
) -> tuple[bool, Any]:
    """Return (ok, raw response) from the on-disk copy, or from `fetch()` and then save it.

    A row for the call is appended to `responses` either way:
    - `fetch()` raising `DefiniteFailureError` gives (False, None), is saved as a negative
      entry and is not asked again (unless `retry_negative`);
    - `fetch()` raising one of the `catch` errors gives (False, None), is recorded and not
      saved.
    """
    cached = read_cache(folder, key)
    if cached is not None and (cached.negative_reason is None or not retry_negative):
        failed = cached.negative_reason is not None
        responses.append(
            response_row(
                api,
                key,
                not failed,
                cached.negative_reason,
                cached.saved_at,
                cached.data,
                failed,
            )
        )
        return not failed, cached.data
    now = utc_timestamp()
    try:
        data = fetch()
    except DefiniteFailureError as error:
        write_cache(folder, key, {NEGATIVE_KEY: error_text(error)})
        responses.append(response_row(api, key, False, error_text(error), now, None, True))
        return False, None
    except catch as error:
        responses.append(response_row(api, key, False, error_text(error), now, None))
        return False, None
    write_cache(folder, key, data)
    responses.append(response_row(api, key, True, None, now, data))
    return True, data


def cached_batch_call(
    api: str,
    keys: list[str],
    folder: Path,
    fetch_batch: Callable[[list[str]], list[Any]],
    responses: list[dict[str, Any]],
    batch_size: int,
    catch: tuple[type[BaseException], ...] = LOOKUP_ERRORS,
) -> dict[str, Any]:
    """Look up many keys, `batch_size` per request, with the same per-key cache.

    `fetch_batch(batch)` returns one answer per key, in order; an answer of None means the API
    answered "not found" (cached like any other answer). A batch that raises one of the `catch`
    errors is recorded as failed for every key in it, not cached, and left out of the result,
    so those keys read as "not looked up" and not as "not found".
    """
    answers: dict[str, Any] = {}
    uncached_keys: list[str] = []
    for key in keys:
        cached = read_cache(folder, key)
        if cached is None:
            uncached_keys.append(key)
            continue
        answers[key] = cached.data
        responses.append(response_row(api, key, True, None, cached.saved_at, cached.data))
    for start in range(0, len(uncached_keys), batch_size):
        batch = uncached_keys[start : start + batch_size]
        now = utc_timestamp()
        try:
            batch_answers = fetch_batch(batch)
        except catch as error:
            responses.extend(
                response_row(api, key, False, error_text(error), now, None) for key in batch
            )
            continue
        for key, answer in zip(batch, batch_answers, strict=True):
            answers[key] = answer
            write_cache(folder, key, answer)
            responses.append(response_row(api, key, True, None, now, answer))
    return answers


###############################################################################
# Published-DOI lookups


class LookupResult(NamedTuple):
    """What one published-DOI lookup found: whether it worked, and the DOI (None if none)."""

    succeeded: bool
    published_doi: str | None = None


def run_lookups(
    rows: list[dict[str, Any]],
    lookup_one: Callable[[dict[str, Any]], LookupResult],
    workers: int,
    description: str,
) -> dict[str, str | None]:
    """Run `lookup_one(row)` over rows in threads; keep {article_id: DOI} for those that worked.

    A row whose lookup failed is left out, so it reads as "not looked up" and not as "no DOI".
    One row raising an expected error does not stop the others.
    """

    def lookup_without_crashing(row: dict[str, Any]) -> LookupResult:
        try:
            return lookup_one(row)
        except LOOKUP_ERRORS:
            return LookupResult(False)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            tqdm(
                executor.map(lookup_without_crashing, rows),
                total=len(rows),
                desc=description,
                mininterval=30,
            )
        )
    return {
        row["article_id"]: result.published_doi
        for row, result in zip(rows, results, strict=True)
        if result.succeeded
    }
