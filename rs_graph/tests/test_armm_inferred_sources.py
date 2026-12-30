"""Tests for the readers, listers, caches and extraction helpers of armm_inferred. No network:
S3 and API calls are replaced with local stand-ins."""

import gzip
import io
import json
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from rs_graph.sources.armm_inferred import (
    api_cache,
    arxiv,
    documents,
    eartharxiv,
    europepmc,
    extract,
    http_fetch,
    osf,
    pmc,
)

###############################################################################
# The API cache


def test_cached_api_call_saves_and_reuses_an_answer(tmp_path: Path) -> None:
    calls: list[int] = []
    responses: list[dict[str, Any]] = []

    def fetch() -> dict[str, int]:
        calls.append(1)
        return {"a": 1}

    assert api_cache.cached_api_call("api", "key/1", tmp_path, fetch, responses) == (
        True,
        {"a": 1},
    )
    assert api_cache.cached_api_call("api", "key/1", tmp_path, fetch, responses) == (
        True,
        {"a": 1},
    )
    assert len(calls) == 1
    assert [r["ok"] for r in responses] == [True, True]
    # The saved file is gzipped
    assert (tmp_path / "key_1.json.gz").exists()


def test_cached_api_call_reads_plain_json_from_earlier_runs(tmp_path: Path) -> None:
    (tmp_path / "k.json").write_text(json.dumps({"old": True}))
    ok, data = api_cache.cached_api_call(
        "api", "k", tmp_path, lambda: pytest.fail("called"), []
    )
    assert (ok, data) == (True, {"old": True})


def test_a_definite_failure_is_cached_and_a_temporary_one_is_not(tmp_path: Path) -> None:
    responses: list[dict[str, Any]] = []

    def missing() -> None:
        raise api_cache.DefiniteFailureError("404 Not Found")

    def flaky() -> None:
        raise RuntimeError("503")

    assert api_cache.cached_api_call("api", "gone", tmp_path, missing, responses) == (
        False,
        None,
    )
    assert api_cache.cached_api_call("api", "flaky", tmp_path, flaky, responses) == (
        False,
        None,
    )
    assert (tmp_path / "gone.json.gz").exists()
    assert not (tmp_path / "flaky.json.gz").exists()
    # The missing key is not asked again, unless the run says to retry negatives
    assert api_cache.cached_api_call("api", "gone", tmp_path, pytest.fail, responses) == (
        False,
        None,
    )
    ok, data = api_cache.cached_api_call(
        "api", "gone", tmp_path, lambda: {"back": 1}, responses, retry_negative=True
    )
    assert (ok, data) == (True, {"back": 1})
    assert [r["negative"] for r in responses] == [True, False, True, False]


def test_cached_batch_call_batches_caches_and_marks_failed_batches(tmp_path: Path) -> None:
    batches: list[list[str]] = []

    def fetch_batch(batch: list[str]) -> list[Any]:
        batches.append(batch)
        if "bad" in batch:
            raise RuntimeError("batch failed")
        return [None if key == "none" else key.upper() for key in batch]

    responses: list[dict[str, Any]] = []
    answers = api_cache.cached_batch_call(
        "api", ["a", "b", "none", "bad"], tmp_path, fetch_batch, responses, batch_size=3
    )
    # "bad" is alone in the second batch; it failed, so it is left out and not cached
    assert answers == {"a": "A", "b": "B", "none": None}
    assert batches == [["a", "b", "none"], ["bad"]]
    assert [r["ok"] for r in responses] == [True, True, True, False]
    again = api_cache.cached_api_call("api", "none", tmp_path, pytest.fail, [])
    assert again == (True, None)


def test_run_lookups_leaves_out_failures_and_survives_errors() -> None:
    def lookup(row: dict[str, Any]) -> api_cache.LookupResult:
        if row["article_id"] == "boom":
            raise RuntimeError("fetch failed")
        return api_cache.LookupResult(row["article_id"] != "fail", "10.1/x")

    rows = [{"article_id": a} for a in ("ok", "fail", "boom")]
    assert api_cache.run_lookups(rows, lookup, 2, "test") == {"ok": "10.1/x"}


###############################################################################
# Word footnotes (review item M2)


def docx_with_footnote_link() -> bytes:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    def part(link_id: str, text: str) -> str:
        return (
            f'<w:root xmlns:w="{w}" xmlns:r="{r}"><w:p><w:r><w:t>{text}</w:t></w:r>'
            f'<w:hyperlink r:id="{link_id}"/></w:p></w:root>'
        )

    def rels(target: str) -> str:
        return (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Target="{target}" TargetMode="External"/></Relationships>'
        )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        # Both parts use the id rId1, for different targets
        z.writestr("word/document.xml", part("rId1", "body text"))
        z.writestr("word/_rels/document.xml.rels", rels("https://example.org/body"))
        z.writestr("word/footnotes.xml", part("rId1", "footnote text"))
        z.writestr("word/_rels/footnotes.xml.rels", rels("https://github.com/foo/bar"))
    return buffer.getvalue()


def test_footnote_links_resolve_against_the_footnotes_own_relationships() -> None:
    paper = documents.read_docx(docx_with_footnote_link())
    assert [target for target, _ in paper.hyperlinks] == ["https://github.com/foo/bar"]


###############################################################################
# OSF files that cannot be read (review item M1)


def test_an_unreadable_osf_file_is_an_error_not_an_empty_paper() -> None:
    with pytest.raises(ValueError, match="unreadable_file"):
        osf.read_primary_file(b"just some old .doc bytes", [], "OSF data link")


def test_a_missing_osf_file_still_gives_the_data_links() -> None:
    paper = osf.read_primary_file(None, ["https://github.com/foo/bar"], "OSF data link")
    assert [url for url, _ in paper.platform_links] == ["https://github.com/foo/bar"]


###############################################################################
# PMC: no "none" cached when the paper was not read (review item H3)


def test_pmc_lookup_does_not_cache_a_failed_fetch(tmp_path: Path) -> None:
    responses: list[dict[str, Any]] = []
    rows = [
        {"article_id": "PMC1", "fetch_ok": False, "published_article_refs": None},
        {
            "article_id": "PMC2",
            "fetch_ok": True,
            "published_article_refs": json.dumps([["doi", "10.1/ABC"]]),
        },
        {"article_id": "PMC3", "fetch_ok": True, "published_article_refs": None},
    ]
    result = pmc.published_dois(rows, tmp_path, responses)
    # PMC1 is "not looked up"; PMC3 is looked up and has no published article
    assert result == {"PMC2": "10.1/abc", "PMC3": None}
    cache = tmp_path / "published_doi" / "pmc_related_article"
    assert not (cache / "PMC1.json.gz").exists()
    assert (cache / "PMC3.json.gz").exists()


###############################################################################
# arXiv: the lister and the tar reader (review item H1)


MANIFEST = """<?xml version='1.0' standalone='yes'?>
<arXivSRC>
  <file><filename>src/arXiv_src_0001_001.tar</filename><num_items>2</num_items></file>
  <file><filename>src/arXiv_src_2101_001.tar</filename><num_items>3</num_items></file>
</arXivSRC>
"""


def test_arxiv_lister_gives_one_row_per_tar_marked_to_scan_whole(tmp_path: Path) -> None:
    (tmp_path / "arXiv_src_manifest.xml").write_text(MANIFEST)
    frame = arxiv.list_articles(tmp_path)
    assert frame["tar"].to_list() == [
        "src/arXiv_src_0001_001.tar",
        "src/arXiv_src_2101_001.tar",
    ]
    assert frame["whole_tar"].all()
    assert ET.parse(tmp_path / "arXiv_src_manifest.xml")


@pytest.mark.parametrize(
    ("member", "arxiv_id"),
    [
        ("2101/2101.00001.gz", "2101.00001"),
        ("9901/hep-th9901001.gz", "hep-th/9901001"),
        ("hep-th9901001.gz", "hep-th/9901001"),
        ("math.GT0309136.gz", "math.GT/0309136"),
        ("2101/2101.00002.pdf", "2101.00002"),
    ],
)
def test_arxiv_ids_from_tar_member_names(member: str, arxiv_id: str) -> None:
    assert arxiv.arxiv_id_from_member(member) == arxiv_id


def fake_arxiv_tar() -> bytes:
    """A tar like arXiv's: one gzipped .tex per paper, one with GitHub and one without."""
    outer = io.BytesIO()
    with tarfile.open(fileobj=outer, mode="w") as tar:
        for name, tex in (
            ("2101/2101.00001.gz", b"see https://github.com/foo/bar for code"),
            ("2101/2101.00002.gz", b"no link in this paper at all"),
        ):
            payload = gzip.compress(tex)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return outer.getvalue()


class FakeS3:
    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        return {"Body": io.BytesIO(fake_arxiv_tar())}


def test_scanning_a_whole_tar_gives_every_paper_its_own_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(http_fetch, "s3_client", lambda: FakeS3())
    results = arxiv._scan_tar("src/arXiv_src_2101_001.tar", None)
    by_id = {row["article_id"]: (row, paper, error) for row, paper, error in results}
    assert set(by_id) == {"2101.00001", "2101.00002"}
    row, paper, error = by_id["2101.00001"]
    assert error is None and paper is not None
    assert row["source_doi"] == "10.48550/arxiv.2101.00001"
    assert "github.com/foo/bar" in paper.text
    # A paper with no GitHub text has no source text kept
    assert by_id["2101.00002"][1] is not None and by_id["2101.00002"][1].text == ""


def test_scanning_wanted_papers_reports_the_ones_not_in_the_tar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(http_fetch, "s3_client", lambda: FakeS3())
    wanted = {
        "2101.00001": {"article_id": "2101.00001"},
        "2101.99999": {"article_id": "2101.99999"},
    }
    results = arxiv._scan_tar("src/arXiv_src_2101_001.tar", wanted)
    errors = {row["article_id"]: error for row, _, error in results}
    assert errors == {"2101.00001": None, "2101.99999": "not_in_tar"}


def test_arxiv_lister_reads_the_real_manifest_when_it_is_on_disk() -> None:
    cache = extract.DATA_ROOT / "rs-graph-arxiv" / "cache"
    if not (cache / "arXiv_src_manifest.xml").exists():
        pytest.skip("the arXiv manifest is not on this machine")
    frame = arxiv.list_articles(cache)
    assert len(frame) == len(
        ET.parse(cache / "arXiv_src_manifest.xml").getroot().findall("file")
    )
    assert frame["tar"].str.starts_with("src/arXiv_src_").all()


###############################################################################
# Europe PMC: bulk files


def fake_bulk_article(ppr_id: str, body: str) -> str:
    return (
        f'<article><front><article-meta><article-id pub-id-type="archive">{ppr_id}</article-id>'
        f'<article-id pub-id-type="doi">10.1/{ppr_id}</article-id></article-meta></front>'
        f"<body><p>{body}</p></body></article>"
    )


def test_scanning_a_bulk_file_reads_wanted_preprints_and_returns_the_rest(
    tmp_path: Path,
) -> None:
    link = '<ext-link xlink:href="https://github.com/foo/bar" xmlns:xlink="x">code</ext-link>'
    path = tmp_path / "PPR1_PPR9.xml.gz"
    articles = (
        fake_bulk_article("PPR1", f"see {link}"),
        fake_bulk_article("PPR2", "not wanted"),
        fake_bulk_article("PPR3", "also not wanted"),
    )
    path.write_bytes(gzip.compress(f"<articles>{''.join(articles)}</articles>".encode()))
    wanted = {"PPR1": {"article_id": "PPR1"}, "PPR9": {"article_id": "PPR9"}}
    results, missing = europepmc.scan_bulk_file(path, wanted)
    assert [row["article_id"] for row, _, _ in results] == ["PPR1"]
    _, paper, error = results[0]
    assert error is None and paper is not None
    assert paper.doi == "10.1/ppr1"
    assert any("github.com/foo/bar" in target for target, _ in paper.hyperlinks)
    assert missing == [{"article_id": "PPR9"}]


def test_bulk_file_for_picks_the_file_whose_range_holds_the_id() -> None:
    files = [(1, 100, Path("a.xml.gz")), (200, 300, Path("b.xml.gz"))]
    assert europepmc.bulk_file_for("PPR250", files) == Path("b.xml.gz")
    assert europepmc.bulk_file_for("PPR150", files) is None


def test_preprint_of_reads_the_first_preprint_of_link() -> None:
    record = {
        "commentCorrectionList": {
            "commentCorrection": [
                {"type": "Comment on", "source": "MED", "id": "1"},
                {"type": "Preprint of", "source": "MED", "id": "36646960"},
            ]
        }
    }
    assert europepmc.preprint_of(record) == "MED:36646960"
    assert europepmc.preprint_of({}) is None


###############################################################################
# EarthArXiv: the published DOI comes from the frame


def test_eartharxiv_keeps_the_api_doi_in_its_frame_row(tmp_path: Path) -> None:
    row = eartharxiv.article_row(
        {
            "pk": 7,
            "preprint_doi": "10.31223/X1",
            "doi": "https://doi.org/10.1/JOURNAL",
            "files": [],
        }
    )
    assert row["api_published_doi"] == "10.1/journal"
    # The lookup reads the frame's field, with no API call
    assert eartharxiv.published_dois([row], tmp_path, []) == {"7": "10.1/journal"}


###############################################################################
# Extraction helpers


def test_keep_latest_version_drops_older_packages_of_a_doi() -> None:
    pairs = pl.DataFrame(
        {
            "article_id": ["k1", "k2", "k3"],
            "source_doi": ["10.1/a", "10.1/a", "10.1/b"],
            "repo_identifier": ["o/r", "o/r", "o/r"],
            "last_modified": [1, 2, 1],
        }
    )
    result = extract.keep_latest_version(pairs).sort("article_id")
    assert result["article_id"].to_list() == ["k2", "k3"]


def test_keep_latest_version_leaves_other_sources_alone() -> None:
    pairs = pl.DataFrame({"article_id": ["a"]})
    assert extract.keep_latest_version(pairs).equals(pairs)


def test_published_doi_becomes_the_paper_doi_and_the_preprint_an_alternate() -> None:
    pairs = pl.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "source_doi": ["10.1/pre-a", "10.1/pre-b", "10.1/pre-c"],
            "repo_url": ["https://github.com/o/r"] * 3,
        }
    )
    published = {"a": "https://doi.org/10.1/Journal-A", "b": "10.1/pre-b", "c": None}
    result = extract.build_github_links_table(pairs, published).sort("github_link", "paper_doi")
    assert result["paper_doi"].to_list() == ["10.1/journal-a", "10.1/pre-b", "10.1/pre-c"]
    assert result["alternate_dois"].to_list() == [["10.1/pre-a"], [], []]


def test_a_paper_repository_pair_appears_once() -> None:
    pairs = pl.DataFrame(
        {
            "article_id": ["a", "b"],
            "source_doi": ["10.1/x", "10.1/x"],
            "repo_url": ["https://github.com/o/r"] * 2,
        }
    )
    assert len(extract.build_github_links_table(pairs, {})) == 1


def test_a_source_must_read_one_way_or_the_other() -> None:
    with pytest.raises(ValueError, match="either fetch and read"):
        extract.Source(
            name="x",
            data_folder="x",
            list_articles=lambda cache: pl.DataFrame(),
        )
