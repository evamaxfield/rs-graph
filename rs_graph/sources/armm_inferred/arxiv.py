"""arXiv: LaTeX source, read from the bulk source tars on S3 (requester pays, us-east-1).

arXiv publishes its source as about 14,000 tars. Each tar holds many submissions, and each
submission is a gzip of a LaTeX source tar (or a single .tex, or a PDF). Tars have no index, so
a tar is streamed through memory once and every paper in it (or every sampled paper, for the
sample) is read in that one pass.
The published DOI comes from the arXiv API's `arxiv:doi` field. Outputs and run scripts live
in research/rs-graph-arxiv/.
"""

from __future__ import annotations

import functools
import re
import tarfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import IO, Any

import backoff
import botocore.exceptions
import polars as pl

from . import api_cache, documents, extract, http_fetch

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
    """Return one row per bulk tar, from arXiv's manifest (cache/arXiv_src_manifest.xml).

    The papers inside a tar are only known once it is opened (the manifest gives just the first
    and last ID and a count), so a full run scans each listed tar whole: `whole_tar` marks the
    row, and `read_in_bulk` then returns one result per paper it finds, with that paper's own
    ID and DOI. `article_id` here is the tar's name, so a tar is also a unit of sharding.
    """
    root = ET.parse(cache_dir / "arXiv_src_manifest.xml").getroot()
    tar_names = sorted(f.findtext("filename") or "" for f in root.findall("file"))
    return pl.DataFrame(
        {
            "article_id": tar_names,
            "source_doi": [None] * len(tar_names),
            "tar": tar_names,
            "whole_tar": [True] * len(tar_names),
        },
        schema={
            "article_id": pl.String,
            "source_doi": pl.String,
            "tar": pl.String,
            "whole_tar": pl.Boolean,
        },
    )


def _read_member(member: tarfile.TarInfo, handle: IO[bytes] | None) -> documents.Paper | str:
    """Read one tar member to a Paper, or return the error text for why it cannot be read."""
    if member.size > documents.MAX_MEMBER_BYTES or handle is None:
        return "member_unreadable"
    files = [] if member.name.endswith(".pdf") else documents.latex_files(handle.read())
    if not files:
        return "no_latex_source"
    return documents.read_latex(files)


# A dropped connection mid-stream restarts the whole tar, which is the only safe thing to do
@backoff.on_exception(
    backoff.expo,
    (botocore.exceptions.BotoCoreError, OSError, tarfile.ReadError),
    max_tries=3,
    factor=30,
)
def _scan_tar(
    tar_name: str, wanted: dict[str, dict[str, Any]] | None
) -> list[extract.PaperResult]:
    """Stream one bulk tar through memory and read its papers.

    With `wanted` ({arXiv ID: frame row}, the sample path) only those papers are read and any
    not found are reported. With `wanted=None` every paper in the tar is read and given a new
    frame row of its own.
    """
    results: list[extract.PaperResult] = []
    wanted = dict(wanted) if wanted is not None else None
    # The tar is read as a stream (mode "r|"), so nothing is written to disk and only one
    # member is in memory at a time
    body = http_fetch.s3_client().get_object(
        Bucket=ARXIV_BUCKET, Key=tar_name, RequestPayer="requester"
    )["Body"]
    with tarfile.open(fileobj=body, mode="r|") as outer:
        for member in outer:
            arxiv_id = arxiv_id_from_member(member.name)
            if not member.isfile():
                continue
            if wanted is None:
                row = {
                    "article_id": arxiv_id,
                    "source_doi": arxiv_doi(arxiv_id),
                    "tar": tar_name,
                }
            elif arxiv_id in wanted:
                row = wanted.pop(arxiv_id)
            else:
                continue
            read = _read_member(member, outer.extractfile(member))
            if isinstance(read, str):
                results.append((row, None, read))
            else:
                read.doi = arxiv_doi(arxiv_id)
                results.append((row, read, None))
    if wanted:
        results.extend((row, None, "not_in_tar") for row in wanted.values())
    return results


def read_in_bulk(rows: list[dict[str, Any]], workers: int) -> Iterator[extract.PaperResult]:
    """Read every framed tar once, tars in parallel, and yield one result per paper."""
    whole_tars = {row["tar"] for row in rows if row.get("whole_tar")}
    wanted_by_tar: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if not row.get("whole_tar"):
            wanted_by_tar.setdefault(row["tar"], {})[str(row["article_id"])] = row
    jobs: list[tuple[str, dict[str, dict[str, Any]] | None]] = [
        *((tar, None) for tar in sorted(whole_tars)),
        *wanted_by_tar.items(),
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_scan_tar, tar, wanted) for tar, wanted in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"[{done}/{len(futures)}] tars read", flush=True)
            yield from future.result()


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_API_BATCH = 100
ARXIV_API_DELAY_SECONDS = 3
ARXIV_API_RETRIES = 4
ARXIV_API_RATE_LIMIT_WAIT_SECONDS = 30
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _arxiv_api_entries(batch: list[str]) -> list[dict[str, str]]:
    """Return each ID's raw Atom entry in a `{"entry": text}` dict ("" when arXiv has none)."""
    response = http_fetch.get_with_retries(
        ARXIV_API_URL,
        {"id_list": ",".join(batch), "max_results": len(batch)},
        tries=ARXIV_API_RETRIES,
        rate_limit_wait_seconds=ARXIV_API_RATE_LIMIT_WAIT_SECONDS,
    )
    assert response is not None
    entries = dict.fromkeys(batch, "")
    for entry in ET.fromstring(response.content).findall("atom:entry", ATOM_NS):
        entry_id = (entry.findtext("atom:id", "", ATOM_NS) or "").split("/abs/")[-1]
        entries[re.sub(r"v\d+$", "", entry_id)] = ET.tostring(entry, encoding="unicode")
    # arXiv asks for one request every three seconds
    time.sleep(ARXIV_API_DELAY_SECONDS)
    return [{"entry": entries[arxiv_id]} for arxiv_id in batch]


def published_dois(
    rows: list[dict[str, Any]], cache: Path, responses: list[dict[str, Any]]
) -> dict[str, str | None]:
    """Look up the journal DOI arXiv records for each paper, a batch of IDs per request."""
    answers = api_cache.cached_batch_call(
        "arxiv_api",
        sorted({r["article_id"] for r in rows}),
        cache / "published_doi" / "arxiv_api",
        _arxiv_api_entries,
        responses,
        ARXIV_API_BATCH,
    )
    return {
        arxiv_id: documents.clean_doi(
            ET.fromstring(answer["entry"]).findtext("arxiv:doi", None, ATOM_NS)
            if answer["entry"]
            else None
        )
        for arxiv_id, answer in answers.items()
    }


SOURCE = extract.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-arxiv",
    list_articles=list_articles,
    read_in_bulk=read_in_bulk,
    workers=1,
    published_dois=published_dois,
    # One chunk is one bulk tar (about 2,350 papers), read by one process
    chunk_size=1,
    reads_from_s3=True,
)

# Writes this source's GitHub links to a parquet (see `extract.extract_github_links`)
extract_github_links = functools.partial(extract.extract_github_links, SOURCE)
