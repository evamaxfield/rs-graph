"""Find GitHub links in JATS XML (PMC, bioRxiv, medRxiv, Europe PMC) and say where each sits."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import polars as pl
from lxml import etree

from . import utils

###############################################################################

Element = etree._Element

# Columns of a hits table besides each source's own article ID column
HITS_SCHEMA: dict[str, Any] = {
    "doi": pl.String,
    "url": pl.String,
    "section": pl.String,
    "element_tag": pl.String,
    "context": pl.String,
    "parse_status": pl.String,
    "repo_owner": pl.String,
    "repo_name": pl.String,
    "repo_identifier": pl.String,
}

AVAILABILITY_TITLE_PATTERN = re.compile(
    r"(data|code|software|resource) availab|availability of (data|code)"
    r"|accession code|code availability|data and code",
    re.IGNORECASE,
)
CODE_WORD_PATTERN = re.compile(r"\b(code|software)\b", re.IGNORECASE)
# Elements whose text is a good context window around a link
PARAGRAPH_TAGS = frozenset(
    {"p", "mixed-citation", "element-citation", "citation", "td", "th", "caption", "title"}
    | {"li", "fn", "meta-value", "attrib", "kwd"}
)
# Ancestor tag -> section name
TAG_SECTIONS = {
    "ref-list": "reference_list",
    "ref": "reference_list",
    "supplementary-material": "supplementary",
    "fn": "footnote",
    "fn-group": "footnote",
    "table-wrap-foot": "footnote",
    "abstract": "abstract",
    "trans-abstract": "abstract",
    "ack": "acknowledgements",
    "table-wrap": "table",
    "fig": "figure_caption",
    "app": "appendix",
}
# Section title -> section name, checked in order
SEC_TITLE_SECTIONS = [
    (re.compile(r"method|material|implementation", re.IGNORECASE), "methods"),
    (re.compile(r"result|discussion", re.IGNORECASE), "results_discussion"),
    (re.compile(r"introduction|background", re.IGNORECASE), "introduction"),
]
# Fallback when no ancestor says more: the top-level part of the article
OUTER_SECTIONS = {"body": "body_other", "back": "back_other", "front": "front_other"}

###############################################################################
# XML helpers


def tag_name(el: Element) -> str:
    """Return an element's tag without its namespace."""
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def child_text(el: Element, child_tag: str) -> str:
    """Return the whitespace-collapsed text of an element's children with this tag."""
    return " ".join(
        " ".join("".join(c.itertext()).split()) for c in el if tag_name(c) == child_tag
    )


def is_href(attribute_name: str) -> bool:
    """Return whether an attribute (namespaced or not) is an href."""
    return attribute_name.lower().endswith("href")


def parse_xml(xml_bytes: bytes) -> Element | None:
    """Parse XML leniently; return None if it cannot be parsed at all."""
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    try:
        return etree.fromstring(xml_bytes, parser)
    except etree.XMLSyntaxError:
        return None


def doi_and_year(root: Element) -> tuple[str | None, int | None]:
    """Return the article's DOI and first publication year from its XML."""
    doi: str | None = None
    year: int | None = None
    for el in root.iter():
        tag = tag_name(el)
        if doi is None and tag == "article-id" and el.get("pub-id-type") == "doi" and el.text:
            doi = el.text
        elif year is None and tag == "pub-date":
            value = child_text(el, "year")
            year = int(value) if value.isdigit() else None
    return doi, year


###############################################################################
# Section rules: each takes an ancestor and returns a section name or None


def _availability_rule(el: Element, tag: str) -> str | None:
    """Return code_availability or data_availability for an availability section or field."""
    if tag == "custom-meta":
        label = child_text(el, "meta-name")
        is_availability = "availability" in label.lower()
    elif tag in ("sec", "notes"):
        kind = el.get("sec-type") or el.get("notes-type") or ""
        label = f"{kind} {child_text(el, 'title')}"
        is_availability = "availab" in kind.lower() or bool(
            AVAILABILITY_TITLE_PATTERN.search(label)
        )
    else:
        return None
    if not is_availability:
        return None
    return "code_availability" if CODE_WORD_PATTERN.search(label) else "data_availability"


def _tag_rule(el: Element, tag: str) -> str | None:
    return TAG_SECTIONS.get(tag)


def _sec_title_rule(el: Element, tag: str) -> str | None:
    if tag != "sec":
        return None
    label = f"{el.get('sec-type') or ''} {child_text(el, 'title')}"
    for pattern, section in SEC_TITLE_SECTIONS:
        if pattern.search(label):
            return section
    return None


SECTION_RULES: list[Callable[[Element, str], str | None]] = [
    _availability_rule,
    _tag_rule,
    _sec_title_rule,
]


def _classify_section(ancestors: list[Element]) -> str:
    """Name the section of a link from its ancestors, innermost meaningful ancestor first."""
    for el in ancestors:
        tag = tag_name(el)
        for rule in SECTION_RULES:
            if section := rule(el, tag):
                return section
    tags = {tag_name(el) for el in ancestors}
    for tag, section in OUTER_SECTIONS.items():
        if tag in tags:
            return section
    return "other"


def _context(ancestors: list[Element], url: str) -> str:
    """Return the text around the link inside its nearest paragraph-like ancestor."""
    holder = next((el for el in ancestors if tag_name(el) in PARAGRAPH_TAGS), ancestors[0])
    text = " ".join("".join(holder.itertext()).split())
    url_without_scheme = re.sub(r"^https?://", "", url.lower())
    index = text.lower().find(url_without_scheme)
    start = max(0, index - utils.CONTEXT_CHARS // 2) if index >= 0 else 0
    return text[start : start + utils.CONTEXT_CHARS]


###############################################################################


def extract_github_links(root: Element) -> list[dict[str, str]]:
    """Find GitHub URLs in every element's text, tail and href attributes, once per section."""
    hits: dict[tuple[str, str], dict[str, str]] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        # Each (text, element it sits in): the element's text, its hrefs, and its tail
        texts: list[tuple[str | None, Element | None]] = [(el.text, el)]
        texts.extend((value, el) for key, value in el.attrib.items() if is_href(key))
        texts.append((el.tail, el.getparent()))
        for text, container in texts:
            urls = utils.find_github_urls(text)
            if not urls or container is None:
                continue
            ancestors = [container, *container.iterancestors()]
            section = _classify_section(ancestors)
            for url in urls:
                if (url, section) not in hits:
                    hits[(url, section)] = {
                        "url": url,
                        "section": section,
                        "element_tag": tag_name(el),
                        "context": _context(ancestors, url),
                    }
    return list(hits.values())
