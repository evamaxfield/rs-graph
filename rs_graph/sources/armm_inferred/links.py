"""Find GitHub URLs in text.

Cleaning a URL down to `owner/repo` is done by `rs_graph.utils.code_host_parsing`, which is
too heavy to import on the fetch instance (it pulls in pandas, sqlmodel and sci-soft-models).
So the instance only finds raw URLs here, and `extract.reclean_links` cleans them.
"""

from __future__ import annotations

import re

###############################################################################

CONTEXT_CHARS = 300
GITHUB_HOST = r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)"
# A link ends at whitespace, quotes, brackets, or the LaTeX and PDF characters in this set
URL_STOP_CHARACTERS = r"\s<>\"'\])}{\\|^`\u200b"
GITHUB_URL_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?{GITHUB_HOST}/[^{URL_STOP_CHARACTERS}]*",
    re.IGNORECASE,
)
# Sentence punctuation after a link; brackets and quotes already end a link
TRAILING_PUNCTUATION = ".,;:~\u201d\u2019"

###############################################################################


def find_github_urls(text: str | None) -> list[str]:
    """Return every GitHub or github.io URL in the text, without trailing punctuation."""
    return [url for url, _ in find_github_urls_with_context(text, width=0)]


def find_github_urls_with_context(
    text: str | None, width: int = CONTEXT_CHARS
) -> list[tuple[str, str]]:
    """Return (url, context) for each GitHub URL, with `width` characters of text around it."""
    if not text or "github" not in text.lower():
        return []
    found: list[tuple[str, str]] = []
    for match in GITHUB_URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(TRAILING_PUNCTUATION)
        if not url:
            continue
        # Centre the context window on the middle of the match
        start = max(0, (match.start() + match.end()) // 2 - width // 2)
        found.append((url, " ".join(text[start : start + width].split())))
    return found
