"""arXiv: LaTeX source, read from the bulk source tars on S3 (requester pays, us-east-1).

Outputs and run scripts live in research/rs-graph-arxiv/.
"""

from __future__ import annotations

import re
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import polars as pl

from . import documents, pipeline

###############################################################################

SOURCE_NAME = "arxiv"
ARXIV_BUCKET = "arxiv"
OLD_STYLE_ID = re.compile(r"^([a-z-]+(?:\.[A-Z]{2})?)(\d{7})$")


def arxiv_doi(arxiv_id: str) -> str:
    """Return the DOI arXiv assigns to a paper, lowercased."""
    return f"10.48550/arxiv.{arxiv_id}".lower()


def arxiv_id_from_member(name: str) -> str:
    """Return the arXiv ID a tar member's file name stands for."""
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
    tar_name: str, wanted: dict[str, dict[str, Any]], presigned: dict[str, str] | None
) -> list[pipeline.PaperResult]:
    reader = documents.Reader(presigned)
    results: list[pipeline.PaperResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "src.tar"
        reader.download(ARXIV_BUCKET, tar_name, path)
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


def iter_papers(
    rows: list[dict[str, Any]], reader: documents.Reader, workers: int
) -> Iterator[pipeline.PaperResult]:
    """Download each tar once and read every framed paper in it, tars in parallel."""
    by_tar: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_tar.setdefault(row["tar"], {})[str(row["article_id"])] = row
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_scan_tar, tar, wanted, reader.presigned)
            for tar, wanted in by_tar.items()
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"[{done}/{len(futures)}] tars read", flush=True)
            yield from future.result()


SOURCE = pipeline.Source(
    name=SOURCE_NAME,
    data_folder="rs-graph-arxiv",
    article_url="https://arxiv.org/abs/{article_id}",
    list_articles=list_articles,
    iter_papers=iter_papers,
    workers=12,
)
