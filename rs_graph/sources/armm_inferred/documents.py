"""Format readers: JATS XML, MECA zips, LaTeX, PDF and Word to text plus link targets.

Every reader returns a `Paper`: the plain text, the GitHub hyperlink targets with the text
around each, and the DOI the paper gives for itself. Nothing here touches the network: the
bytes (or an open file) come from the source adapters.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import unicodedata
import zipfile
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import pymupdf
from fsspec.spec import AbstractBufferedFile
from lxml import etree

from ...utils.identifier_normalization import normalize_doi
from .links import CONTEXT_CHARS

###############################################################################

# A line that ends a link with one of these continues the link on the next line
LINK_CUT_ENDINGS = ("/", "_", "-", "~", "=")
# A line holding only a page or line number (common in PDFs of manuscripts)
LINE_NUMBER_PATTERN = re.compile(r"^\s*\d{1,4}\s*$")
MAX_MEMBER_BYTES = 200_000_000
TEXT_SUFFIXES = (".tex", ".ltx", ".latex", ".bbl")

Element = etree._Element
# (url, text around the url)
LinkWithContext = tuple[str, str]

###############################################################################
# The result of reading one paper


@dataclass
class Paper:
    """A paper read to text.

    `hyperlinks` are the GitHub targets of real hyperlinks found in the file (as opposed to
    links typed in the text), and `platform_links` are GitHub links the preprint server itself
    records (such as OSF data links). Both are (url, context) pairs. `published_article_refs`
    are the (id type, id) pairs of a JATS preprint's "published as" links.
    """

    text: str
    hyperlinks: list[LinkWithContext] = field(default_factory=list)
    doi: str | None = None
    platform_links: list[LinkWithContext] = field(default_factory=list)
    published_article_refs: list[tuple[str, str]] = field(default_factory=list)


###############################################################################
# Small helpers


def clean_doi(value: Any) -> str | None:
    """Return a DOI lowercased without its doi.org URL or "doi:" prefix; None when empty."""
    if not isinstance(value, str):
        return None
    return normalize_doi(value) or None


def new_xml_parser() -> etree.XMLParser:
    """Return a forgiving XML parser: recovers from errors and never loads external entities."""
    return etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)


def context_around(text: str, needle: str, width: int = CONTEXT_CHARS) -> str:
    """Return `width` characters of text around the first copy of `needle` (or the start)."""
    flat = " ".join(text.split())
    # Search for the start of the link without its scheme, which the text may have dropped
    search_key = re.sub(r"^https?://(www\.)?", "", needle.lower())[:60]
    index = flat.lower().find(search_key)
    start = max(0, index + len(search_key) // 2 - width // 2) if index >= 0 else 0
    return flat[start : start + width]


def ends_in_cut_link(line: str) -> bool:
    """Return True when the line ends in a GitHub link cut over the line break."""
    tokens = line.split()
    tail = tokens[-1].lower() if tokens else ""
    if not tail.endswith(LINK_CUT_ENDINGS):
        return False
    # Either a half-written GitHub link, or a bare "https://" that lost its host
    return "github" in tail or re.fullmatch(r"https?://(www\.)?", tail) is not None


def join_lines(lines: list[str], separator: str = " ") -> str:
    """Join text lines, gluing a link cut over a line break back together.

    PDF and Word text arrives line by line, and a long link can wrap, for example
    "github.com/foo/" then "bar". Joining those two lines with no space restores the link.
    """
    pieces: list[str] = []
    for i, line in enumerate(lines):
        if i > 0:
            pieces.append("" if ends_in_cut_link(lines[i - 1]) else separator)
        pieces.append(line)
    return "".join(pieces)


###############################################################################
# JATS XML (PMC, bioRxiv, medRxiv, Europe PMC)


def _is_href(attribute_name: str) -> bool:
    return attribute_name.lower().endswith("href")


def _tag_name(el: Element) -> str:
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def read_jats(xml: bytes) -> Paper | None:
    """Read JATS XML to text, GitHub hyperlinks and the article's DOI; None if unparseable."""
    try:
        root = etree.fromstring(xml, new_xml_parser())
    except etree.XMLSyntaxError:
        return None
    if root is None:
        return None
    text = " ".join("".join(root.itertext()).split())
    hyperlinks: list[LinkWithContext] = []
    doi: str | None = None
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if doi is None and _tag_name(el) == "article-id" and el.get("pub-id-type") == "doi":
            doi = clean_doi(el.text)
        for key, value in el.attrib.items():
            if _is_href(key) and "github" in value.lower():
                # The text of the parent element (usually the paragraph) is the link's context
                enclosing_element = el.getparent() if el.getparent() is not None else el
                enclosing_text = "".join(enclosing_element.itertext())
                hyperlinks.append((value, context_around(enclosing_text, value)))
    return Paper(
        text=text,
        hyperlinks=hyperlinks,
        doi=doi,
        published_article_refs=jats_published_article_refs(root),
    )


def jats_published_article_refs(root: Element) -> list[tuple[str, str]]:
    """Return (id type, id) for each published-article link in a parsed JATS preprint record.

    JATS marks "this preprint was later published as X" with a
    `<related-article related-article-type="published-article">` element.
    """
    refs: list[tuple[str, str]] = []
    for el in root.iter("{*}related-article"):
        if el.get("related-article-type") != "published-article":
            continue
        href = next((v for k, v in el.attrib.items() if k.endswith("href")), None)
        if href:
            refs.append(((el.get("ext-link-type") or "").lower(), href.strip()))
    return refs


def read_meca_xml(meca_file: BinaryIO | AbstractBufferedFile) -> bytes | None:
    """Read the article XML out of one bioRxiv or medRxiv MECA zip.

    A MECA is the zip package these servers keep for each preprint. `meca_file` is a seekable
    file over an S3 object read with ranged GETs, so only the zip's directory and the one XML
    member are downloaded, not the whole package.
    """
    with zipfile.ZipFile(meca_file) as zf:
        names = [n for n in zf.namelist() if re.fullmatch(r"content/[^/]+\.xml", n)]
        # The article is content/<number>.xml; fall back to any other XML under content/
        digit_names = [n for n in names if re.fullmatch(r"content/\d+\.xml", n)]
        if digit_names or names:
            return zf.read((digit_names or names)[0])
    return None


###############################################################################
# LaTeX source (arXiv)

# A % starts a comment unless it is escaped as \%
COMMENT_PATTERN = re.compile(r"(?<!\\)%.*")
# LaTeX spellings that would split or hide a link, with what they stand for:
# underscore, hash, ampersand, percent, tilde, soft hyphens and line-break hints, empty braces
LATEX_ESCAPES = [
    (re.compile(r"\\(?:_|textunderscore(?:\{\})?\s?)"), "_"),
    (re.compile(r"\\#"), "#"),
    (re.compile(r"\\&"), "&"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"\\(?:~|textasciitilde)(?:\{\})?"), "~"),
    (re.compile(r"\\-|\\allowbreak(?:\{\})?|\\linebreak(?:\[\d\])?|\\penalty0"), ""),
    (re.compile(r"\{\}"), ""),
]


def _clean_latex(raw: str) -> str:
    """Drop comments and undo the escapes in `LATEX_ESCAPES`."""
    text = "\n".join(COMMENT_PATTERN.sub("", line) for line in raw.split("\n"))
    for pattern, replacement in LATEX_ESCAPES:
        text = pattern.sub(replacement, text)
    return text


def latex_files(payload: bytes) -> list[tuple[str, str]]:
    """Return the (name, text) LaTeX and .bbl files in one arXiv submission.

    arXiv stores each submission as a gzip file holding one of four things: a tar of source
    files, a single .tex file, a PDF, or an HTML page. Only the first two hold LaTeX.
    """
    try:
        data = gzip.decompress(payload)
    except (OSError, EOFError):
        return []
    if data[:4] == b"%PDF":
        return []
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as inner:
            files = []
            for member in inner.getmembers():
                if not member.isfile() or not member.name.lower().endswith(TEXT_SUFFIXES):
                    continue
                handle = inner.extractfile(member)
                if handle is not None:
                    files.append((member.name, handle.read().decode("utf-8", "replace")))
            return files
    except tarfile.TarError:
        pass
    # Not a tar: an HTML page has no LaTeX, anything else is taken to be one .tex file
    if data[:5] == b"<?xml" or data[:6].lower().startswith(b"<html"):
        return []
    return [("main.tex", data.decode("utf-8", "replace"))]


def read_latex(files: list[tuple[str, str]]) -> Paper:
    """Read LaTeX and .bbl files to one text with comments and escapes removed."""
    texts = [_clean_latex(raw) for _, raw in files if "github" in raw.lower()]
    return Paper(text="\n".join(texts))


###############################################################################
# PDF (PsyArXiv, SocArXiv, EarthArXiv)


def _page_lines(text: str) -> list[str]:
    """Split a block of PDF text into stripped lines, without bare page or line numbers."""
    cleaned = unicodedata.normalize("NFKC", text)
    return [
        line.strip()
        for line in cleaned.split("\n")
        if line.strip() and not LINE_NUMBER_PATTERN.match(line)
    ]


def read_pdf(data: bytes) -> Paper:
    """Read a PDF to text (cut links rejoined) and its GitHub link annotations.

    A PDF link is a rectangle on the page with a target URL. The text block that overlaps the
    rectangle is that link's context.
    """
    lines: list[str] = []
    hyperlinks: list[LinkWithContext] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0]
            for block in blocks:
                lines.extend(_page_lines(block[4]))
            for link in page.get_links():
                uri = re.sub(r"\s+", "", unicodedata.normalize("NFKC", link.get("uri") or ""))
                rect = link.get("from")
                if "github" not in uri.lower() or rect is None:
                    continue
                enclosing_text = next(
                    (b[4] for b in blocks if pymupdf.Rect(b[:4]).intersects(rect)), ""
                )
                hyperlinks.append((uri, context_around(enclosing_text, uri)))
    return Paper(text=join_lines(lines), hyperlinks=hyperlinks)


###############################################################################
# DOCX (PsyArXiv, SocArXiv)

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
INSTR_HYPERLINK = re.compile(r'HYPERLINK\s+"([^"]+)"')


def read_docx_relationships(
    archive: zipfile.ZipFile, part: str, parser: etree.XMLParser
) -> dict[str, str]:
    """Return {relationship id: external URL} from the `.rels` file that belongs to one part."""
    directory, _, file_name = part.rpartition("/")
    rels_path = f"{directory}/_rels/{file_name}.rels"
    if rels_path not in archive.namelist():
        return {}
    root = etree.fromstring(archive.read(rels_path), parser)
    return {
        rel.get("Id", ""): rel.get("Target", "")
        for rel in root
        if rel.get("TargetMode") == "External"
    }


def read_docx(data: bytes) -> Paper:
    """Read a Word file to text (body, footnotes, endnotes) and its GitHub hyperlinks.

    Word stores a link in one of two ways, and both are read:
    - a `<w:hyperlink r:id="...">` element, whose target sits in the part's own `.rels` file;
    - a "field code": an `instrText` holding `HYPERLINK "https://..."` (common in pasted links).
    python-docx would give neither field codes nor footnote text, so the XML is read directly.
    """
    lines: list[str] = []
    hyperlinks: list[LinkWithContext] = []
    parser = new_xml_parser()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        parts = [
            "word/document.xml",
            *sorted(n for n in names if re.match(r"word/(foot|end)notes\.xml$", n)),
        ]
        for part in parts:
            # Each part has its own relationship file, and its ids (rId1, rId2, ...) overlap
            # the other parts', so a footnote's link is looked up in the footnote's own file
            relationship_targets = read_docx_relationships(z, part, parser)
            root = etree.fromstring(z.read(part), parser)
            if root is None:
                continue
            for paragraph in root.iter(f"{W_NS}p"):
                text = "".join(t.text or "" for t in paragraph.iter(f"{W_NS}t")).strip()
                if text:
                    lines.append(text)
                targets = [
                    relationship_targets.get(h.get(f"{R_NS}id", ""), "")
                    for h in paragraph.iter(f"{W_NS}hyperlink")
                ]
                targets += [
                    m.group(1)
                    for instr in paragraph.iter(f"{W_NS}instrText")
                    for m in INSTR_HYPERLINK.finditer(instr.text or "")
                ]
                hyperlinks.extend(
                    (target, context_around(text, target))
                    for target in targets
                    if "github" in target.lower()
                )
    return Paper(text=join_lines(lines), hyperlinks=hyperlinks)


def read_pdf_or_docx(data: bytes) -> Paper | None:
    """Read a PDF or Word file by its magic bytes; None for any other kind of file."""
    if b"%PDF-" in data[:1024]:
        return read_pdf(data)
    # A .docx is a zip file, which starts with "PK"
    if data[:2] == b"PK":
        try:
            return read_docx(data)
        except (zipfile.BadZipFile, KeyError):
            return None
    return None
