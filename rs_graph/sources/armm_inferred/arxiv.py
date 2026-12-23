"""arXiv: LaTeX source, read from the bulk source tars on S3 (requester pays, us-east-1).

arXiv publishes its source as about 5,000 tars. Each tar holds many submissions, and each
submission is a gzip of a LaTeX source tar (or a single .tex, or a PDF). Tars have no index,
so a tar is downloaded whole and scanned, and every sampled paper in it is read in one pass.
The published DOI comes from the arXiv API's `arxiv:doi` field. Outputs and run scripts live
in research/rs-graph-arxiv/.
"""

from __future__ import annotations

import re
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import polars as pl

from . import api_cache, documents, extract, http_fetch
from .http_fetch import ObjectUrls

###############################################################################

SOURCE_NAME = "arxiv"
ARXIV_BUCKET = "arxiv"
OLD_STYLE_ID = re.compile(r"^([a-z-]+(?:\.[A-Z]{2})?)(\d{7})$")


def arxiv_doi(arxiv_id: str) -> str:
    """Return the DOI arXiv assigns to a paper, lowercased."""
    return f"10.48550/arxiv.{arxiv_id}".lower()


def arxiv_id_from_member(name: str) -> str:
    """Return the arXiv ID a tar member's file name stands for.

    Members are named like `2101/2101.00001.gz` or, for old papers, `hep-th/9901001.gz`, which
    is flattened to `hep-th9901001`. The old-style pattern turns that back to `hep-th/9901001`.
    """
    stem = name.rsplit("/", 1)[-1]
    for suffix in (".gz", ".pdf"):
        stem = stem.removesuffix(suffix)
    if match := OLD_STYLE_ID.match(stem):
        return f"{match.group(1)}/{match.group(2)}"
    return stem


def list_articles(cache_dir: Path) -> pl.DataFrame:
    """Return one row per tar from the bulk-source manifest (cache/arXiv_src_manifest.xml).

    Papers are only known once a tar is opened, so the full-run frame holds the tars.
    """
    root = ET.parse(cache_dir / "arXiv_src_manifest.xml").getroot()
    rows = [
        {
            "article_id": f.findtext("filename"),
            "source_doi": None,
            "tar": f.findtext("filename"),
        }
        for f in root.findall("file")
    ]
    return pl.DataFrame(
        rows, schema={"article_id": pl.String, "source_doi": pl.String, "tar": pl.String}
    )


def _scan_tar(
    tar_name: str, wanted: dict[str, dict[str, Any]], object_urls: ObjectUrls
) -> list[extract.PaperResult]:
    """Download one bulk tar, read each wanted paper in it, and report the ones not found."""
    results: list[extract.PaperResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "src.tar"
        http_fetch.download_url_to(object_urls[f"{ARXIV_BUCKET}/{tar_name}"], path)
        with tarfile.open(path) as outer:
            for member in outer:
                arxiv_id = arxiv_id_from_member(member.name)
                if not member.isfile() or arxiv_id not in wanted:
                    continue
                row = wanted.pop(arxiv_id)
                handle = outer.extractfile(member)
                if member.size > documents.MAX_MEMBER_BYTES or handle is None:
                    results.append((row, None, "member_unreadable"))
                    continue
                files = (
                    [] if member.name.endswith(".pdf") else documents.latex_files(handle.read())
                )
                if not files:
                    results.append((row, None, "no_latex_source"))
                    continue
                paper = documents.read_latex(files)
                paper.doi = arxiv_doi(arxiv_id)
                results.append((row, paper, None))
    results.extend((row, None, "not_in_tar") for row in wanted.values())
    return results


def read_in_bulk(
    rows: list[dict[str, Any]], object_urls: ObjectUrls, workers: int
) -> Iterator[extract.PaperResult]:
    """Download each tar once and read every framed paper in it, tars in parallel."""
    by_tar: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_tar.setdefault(row["tar"], {})[str(row["article_id"])] = row
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_scan_tar, tar, wanted, object_urls)
            for tar, wanted in by_tar.items()
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"[{done}/{len(futures)}] tars read", flush=True)
            yield from future.result()


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_API_BATCH = 100
ARXIV_API_DELAY_SECONDS = 3
ARXIV_API_RETRIES = 4
ARXIV_API_RATE_LIMIT_WAIT_SECONDS = 30
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _arxiv_api_entries(batch: list[str]) -> dict[str, str]:
    """Return each ID's raw Atom entry (an empty string when arXiv has none)."""
    response = http_fetch.get_with_retries(
        ARXIV_API_URL,
        {"id_list": ",".join(batch), "max_results": len(batch)},
        tries=ARXIV_API_RETRIES,
        rate_limit_wait_seconds=ARXIV_API_RATE_LIMIT_WAIT_SECONDS,
    )
    assert response is not None
    found = dict.fromkeys(batch, "")
    for entry in ET.fromstring(response.content).findall("atom:entry", ATOM_NS):
        entry_id = (entry.findtext("atom:id", "", ATOM_NS) or "").split("/abs/")[-1]
        found[re.sub(r"v\d+$", "", entry_id)] = ET.tostring(entry, encoding="unicode")
    return found


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up the journal DOI arXiv records for each paper, a batch of IDs per request."""
    folder = cache / "published_doi" / "arxiv_api"
    ids = sorted({r["article_id"] for r in rows})
    result: dict[str, str | None] = {}
    uncached_ids = [i for i in ids if not (folder / f"{api_cache.safe_name(i)}.json").exists()]
    entries: dict[str, str] = {}
    for start in range(0, len(uncached_ids), ARXIV_API_BATCH):
        batch = uncached_ids[start : start + ARXIV_API_BATCH]
        try:
            entries.update(_arxiv_api_entries(batch))
        except api_cache.LOOKUP_ERRORS as error:
            responses.extend(
                api_cache.response_row(
                    "arxiv_api", i, False, api_cache.error_text(error), "", None
                )
                for i in batch
            )
        time.sleep(ARXIV_API_DELAY_SECONDS)
    for arxiv_id in ids:
        if arxiv_id in uncached_ids and arxiv_id not in entries:
            continue
        ok, data = api_cache.cached_api_call(
            "arxiv_api",
            arxiv_id,
            folder,
            lambda arxiv_id=arxiv_id: {"entry": entries[arxiv_id]},
            responses,
        )
        if not ok:
            continue
        doi = None
        if data["entry"]:
            doi = ET.fromstring(data["entry"]).findtext("arxiv:doi", None, ATOM_NS)
        result[arxiv_id] = documents.clean_doi(doi)
    return result


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-arxiv",
    article_url="https://arxiv.org/abs/{article_id}",
    list_articles=list_articles,
    read_in_bulk=read_in_bulk,
    workers=12,
    published_dois=published_dois,
)
