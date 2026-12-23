"""Find GitHub URLs in text and clean each one to `owner/repo`.

`find_github_urls` and `find_with_context` locate links. `clean_link` reduces one link to its
owner and repository and says why when it cannot: the statuses are `ok`, `owner_only`,
`reserved_path`, `subdomain`, `invalid_name` and `not_github`.
"""

from __future__ import annotations

import re

###############################################################################

MAX_OWNER_CHARS = 39
MAX_REPO_CHARS = 100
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
RESERVED_FIRST_SEGMENTS = frozenset(
    {
        "orgs",
        "sponsors",
        "topics",
        "features",
        "marketplace",
        "apps",
        "settings",
        "about",
        "collections",
        "login",
        "search",
        "site",
        "enterprise",
        "pricing",
        "security",
        "trending",
    }
)
OWNER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
REPO_PATTERN = re.compile(r"^[a-z0-9._-]+$")
PAGE_FILE_SUFFIXES = (".html", ".htm", ".pdf", ".php")

###############################################################################


def find_github_urls(text: str | None) -> list[str]:
    """Return every GitHub or github.io URL in the text, without trailing punctuation."""
    if not text or "github" not in text.lower():
        return []
    urls = (m.group(0).rstrip(TRAILING_PUNCTUATION) for m in GITHUB_URL_PATTERN.finditer(text))
    return [url for url in urls if url]


def find_with_context(text: str | None, width: int = CONTEXT_CHARS) -> list[tuple[str, str]]:
    """Return (url, context) for each GitHub URL, with `width` characters of context."""
    if not text or "github" not in text.lower():
        return []
    found: list[tuple[str, str]] = []
    for match in GITHUB_URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(TRAILING_PUNCTUATION)
        if not url:
            continue
        start = max(0, (match.start() + match.end()) // 2 - width // 2)
        found.append((url, " ".join(text[start : start + width].split())))
    return found


def clean_link(url: str) -> tuple[str | None, str | None, str]:
    """Return (owner, repo, status) for a link; owner and repo are None unless status is ok."""
    # Typeset hyphens (U+2010 to U+2015, U+2212) are hyphens in the repository name
    cleaned = re.sub("[\u2010-\u2015\u2212]", "-", url.strip().lower())
    cleaned = re.sub(r"^https?://", "", cleaned)
    cleaned = re.sub(r"^www\.", "", cleaned)
    cleaned = re.split(r"[?#]", cleaned)[0].rstrip("/").rstrip(TRAILING_PUNCTUATION + ")/")
    host, _, path = cleaned.partition("/")
    segments = [s for s in path.split("/") if s]

    if host == "github.com":
        if not segments:
            return None, None, "owner_only"
        owner = segments[0]
        if owner in RESERVED_FIRST_SEGMENTS:
            return None, None, "reserved_path"
        if len(segments) < 2:
            return None, None, "owner_only"
        # Software Heritage (";visit=...") and commit ("@hash") suffixes follow the name
        repo = re.split(r"[;@]", segments[1])[0].removesuffix(".git")
        repo = re.sub(r"[^a-z0-9_-]+$", "", repo)
    elif host.endswith(".github.io"):
        owner = host.removesuffix(".github.io")
        first = segments[0] if segments else ""
        is_user_site = not first or first.endswith(PAGE_FILE_SUFFIXES)
        repo = host if is_user_site else first
    elif host.endswith(".github.com"):
        return None, None, "subdomain"
    else:
        return None, None, "not_github"

    if not OWNER_PATTERN.match(owner) or not REPO_PATTERN.match(repo) or repo in (".", ".."):
        return None, None, "invalid_name"
    # GitHub caps owner names at 39 characters and repository names at 100
    if len(owner) > MAX_OWNER_CHARS or len(repo) > MAX_REPO_CHARS:
        return None, None, "invalid_name"
    return owner, repo, "ok"


def clean_github_link(url: str) -> tuple[str, str] | None:
    """Return (owner, repo) for a link, or None when it does not point to a repository."""
    owner, repo, _ = clean_link(url)
    return (owner, repo) if owner and repo else None
