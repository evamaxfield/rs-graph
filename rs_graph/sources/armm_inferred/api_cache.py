"""Cache each API response on disk and record every call in the API-response table, so a run
can be audited and resumed.

Every lookup (Semantic Scholar, OpenAlex, GitHub and each source's published-DOI APIs) saves
its raw answer as one JSON file per key, and adds one row to the API-response table
(`RESPONSES_SCHEMA` in `extract.py`) whether the call worked or not. A rerun reads the files
instead of calling the API again. Failures are never cached, so they are retried next time.
"""

from __future__ import annotations

import json
import re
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
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def response_row(
    api: str,
    key: str,
    ok: bool,
    error: str | None,
    retrieved_at: str,
    response: Any,
) -> dict[str, Any]:
    """Return one row of the API-response table."""
    return {
        "api": api,
        "key": key,
        "ok": ok,
        "error": error,
        "retrieved_at": retrieved_at,
        "response_json": json.dumps(response) if response is not None else None,
    }


def read_cached_json(path: Path) -> tuple[Any, str] | None:
    """Return (saved JSON, time it was saved) for a cache file, or None if there is none."""
    if not path.exists():
        return None
    saved_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    return json.loads(path.read_text()), saved_at


def error_text(error: BaseException) -> str:
    """Return a short "ErrorType: message" text for the response table."""
    return f"{type(error).__name__}: {error}"[:ERROR_TEXT_CHARS]


def cached_api_call(
    api: str,
    key: str,
    folder: Path,
    fetch: Callable[[], Any],
    responses: list[dict[str, Any]],
    catch: tuple[type[BaseException], ...] = LOOKUP_ERRORS,
) -> tuple[bool, Any]:
    """Return (ok, raw response) from the on-disk copy, or from `fetch()` and then save it.

    A row for the call is appended to `responses` either way. A failed `fetch()` (one of the
    `catch` errors) gives (False, None), is recorded, and is not saved.
    """
    cached = read_cached_json(folder / f"{safe_name(key)}.json")
    if cached is not None:
        data, saved_at = cached
        responses.append(response_row(api, key, True, None, saved_at, data))
        return True, data
    now = utc_timestamp()
    try:
        data = fetch()
    except catch as error:
        responses.append(response_row(api, key, False, error_text(error), now, None))
        return False, None
    write_atomic(folder / f"{safe_name(key)}.json", json.dumps(data).encode())
    responses.append(response_row(api, key, True, None, now, data))
    return True, data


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
    """
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(executor.map(lookup_one, rows), total=len(rows), desc=description))
    return {
        row["article_id"]: result.published_doi
        for row, result in zip(rows, results, strict=True)
        if result.succeeded
    }
