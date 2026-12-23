"""Back up the orchestrator's API cache to the run bucket, and restore it after a lost server.

The cache is millions of small files, so each backup packs only the files saved since the last
backup into one tar (`cache-backup/<time>.tar`). Restoring unpacks every backup in time order.
"""

from __future__ import annotations

import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .run_store import RunStore

###############################################################################

BACKUP_PREFIX = "cache-backup/"


def backup_cache(store: RunStore, cache_dir: Path, since: float) -> tuple[str | None, int]:
    """Upload a tar of the cache files saved after `since` (a timestamp); return (key, count).

    The key is None when there is nothing new to back up.
    """
    new_files = [p for p in cache_dir.rglob("*") if p.is_file() and p.stat().st_mtime > since]
    if not new_files:
        return None, 0
    key = f"{BACKUP_PREFIX}{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}.tar"
    with tempfile.TemporaryDirectory() as folder:
        archive_path = Path(folder) / "backup.tar"
        with tarfile.open(archive_path, "w") as archive:
            for path in new_files:
                archive.add(path, arcname=str(path.relative_to(cache_dir)))
        store.upload_file(archive_path, key)
    return key, len(new_files)


def restore_cache(store: RunStore, cache_dir: Path) -> int:
    """Unpack every backup, oldest first, into the cache folder; return how many there were."""
    keys = sorted(k for k in store.list_keys(BACKUP_PREFIX) if k.endswith(".tar"))
    with tempfile.TemporaryDirectory() as folder:
        for key in keys:
            archive_path = Path(folder) / "backup.tar"
            store.download_file(key, archive_path)
            with tarfile.open(archive_path) as archive:
                archive.extractall(cache_dir, filter="data")
    return len(keys)
