#!/usr/bin/env python
"""Parse code host URLs (GitHub, GitLab, Bitbucket, SourceForge) into host, owner and name.

All hosts share one cleanup step (`_validate_and_normalize_url`). GitHub then gets its own
path-based parser because its links appear in many messy forms in papers: trailing punctuation,
typeset hyphens, `/tree/main/...` suffixes, Software Heritage suffixes, user sites on
`github.io` and so on. The other hosts use the simpler `parse` templates below.
"""

import re
import traceback

from parse import Parser
from tqdm import tqdm

from .. import types

#######################################################################################

# GitHub naming rules: owners are at most 39 characters and repositories at most 100
GITHUB_MAX_OWNER_CHARS = 39
GITHUB_MAX_REPO_CHARS = 100
GITHUB_OWNER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
GITHUB_REPO_PATTERN = re.compile(r"^[a-z0-9._-]+$")

# First path segments on github.com that are site pages and not owners
GITHUB_RESERVED_FIRST_SEGMENTS = frozenset(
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

# Subdomains of github.com that are GitHub services rather than a typo for `<user>.github.io`.
# Any other `<name>.github.com/<repo>` is read as the typo and maps to `<name>/<repo>`.
GITHUB_SERVICE_SUBDOMAINS = frozenset(
    {
        "gist",
        "docs",
        "raw",
        "api",
        "support",
        "education",
        "status",
        "help",
        "lab",
        "blog",
        "cli",
        "desktop",
        "pages",
        "skills",
        "partner",
        "resources",
        "copilot",
        "community",
        "enterprise",
        "uploads",
        "codeload",
        "avatars",
        "gist-ucontent",
        "cloud",
        "guides",
        "git-lfs",
    }
)

# Leading `www.`, `http.` or `https.` labels that slipped in front of github.com
GITHUB_URL_SLIP_PREFIX_PATTERN = re.compile(r"^(?:(?:www|https?)\.)+(?=github\.com$)")

# A `<user>.github.io/index.html` style path points at the user's own site, not a repository
GITHUB_PAGE_FILE_SUFFIXES = (".html", ".htm", ".pdf", ".php")

# Sentence punctuation (and closing bracket or slash) that can trail a link in running text
TRAILING_PUNCTUATION = ".,;:~\u201d\u2019)/"

# Typeset hyphens (U+2010 to U+2015 and U+2212) are plain hyphens in a repository name
TYPESET_HYPHENS_PATTERN = re.compile("[\u2010-\u2015\u2212]")

# GitLab Parsers
GITLAB_COM_REPO_PARSER = Parser(
    "gitlab.com/{owner}/{repo}/",
)
GITLAB_IO_REPO_PARSER = Parser(
    "{owner}.gitlab.io/{repo}/",
)
GITLAB_IO_REPO_PARSER_TYPO = Parser(
    "{owner}.gitlab.com/{repo}/",
)
GITLAB_COM_OWNER_PARSER = Parser(
    "gitlab.com/{owner}/",
)
GITLAB_IO_OWNER_PARSER = Parser(
    "{owner}.gitlab.io/",
)
GITLAB_IO_OWNER_PARSER_TYPO = Parser(
    "{owner}.gitlab.com/",
)

# Bitbucket Parsers
BITBUCKET_ORG_REPO_PARSER = Parser(
    "bitbucket.org/{owner}/{repo}/",
)

# SourceForge Parsers
SOURCEFORGE_REPO_PARSER = Parser(
    "sourceforge.net/projects/{repo}/",
)

#######################################################################################


class CodeHostParseError(ValueError):
    """A URL that could not be reduced to a repository, with a short machine-readable reason.

    The reason is one of `invalid_url`, `not_code_host`, `not_github`, `owner_only`,
    `reserved_path`, `subdomain` or `invalid_name`.
    """

    def __init__(self, reason: str, message: str | None = None) -> None:
        super().__init__(message or "Could not parse code host URL")
        self.reason = reason


def _parse_github_urls(url: str) -> types.CodeHostResult | None:
    """Parse a normalized URL on github.com, `<user>.github.io` or `<user>.github.com`.

    Returns None when the host is not a GitHub host. Raises CodeHostParseError when it is a
    GitHub host but the path does not name a repository.
    """
    host, _, path = url.partition("/")
    segments = [segment for segment in path.split("/") if segment]

    # Pasted-URL slips such as "http.github.com/foo/bar" or "www.www.github.com" are github.com
    host = GITHUB_URL_SLIP_PREFIX_PATTERN.sub("", host)

    if host == "github.com":
        # Path is owner/repo/..., so the repo is the second segment
        if not segments:
            raise CodeHostParseError("owner_only")
        owner = segments[0]
        if owner in GITHUB_RESERVED_FIRST_SEGMENTS:
            raise CodeHostParseError("reserved_path")
        if len(segments) < 2:
            raise CodeHostParseError("owner_only")
        # Software Heritage (";visit=...") and commit ("@hash") suffixes follow the name,
        # and a stray trailing dot or bracket is not part of it
        repo = re.split(r"[;@]", segments[1])[0].removesuffix(".git")
        repo = re.sub(r"[^a-z0-9_-]+$", "", repo)
    elif host.endswith(".github.io"):
        # <owner>.github.io/<repo>/ is a project site; the bare host (or a page such as
        # index.html) is the owner's user site, which lives in the repo named after the host
        owner = host.removesuffix(".github.io")
        first_segment = segments[0] if segments else ""
        is_user_site = not first_segment or first_segment.endswith(GITHUB_PAGE_FILE_SUFFIXES)
        repo = host if is_user_site else first_segment
    elif host.endswith(".github.com"):
        # <owner>.github.com/<repo> is a typo for github.io, but gist.github.com and the other
        # GitHub services are not users
        owner = host.removesuffix(".github.com")
        if owner in GITHUB_SERVICE_SUBDOMAINS:
            raise CodeHostParseError("subdomain")
        if not segments:
            raise CodeHostParseError("owner_only")
        repo = segments[0]
    else:
        return None

    if (
        not GITHUB_OWNER_PATTERN.match(owner)
        or not GITHUB_REPO_PATTERN.match(repo)
        or repo in (".", "..")
        or len(owner) > GITHUB_MAX_OWNER_CHARS
        or len(repo) > GITHUB_MAX_REPO_CHARS
    ):
        raise CodeHostParseError("invalid_name")

    return types.CodeHostResult("github", owner, repo)


def _parse_gitlab_urls(url: str) -> types.CodeHostResult | None:
    if result := GITLAB_COM_REPO_PARSER.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], result["repo"])  # type: ignore[index]
    if result := GITLAB_IO_REPO_PARSER.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], result["repo"])  # type: ignore[index]
    if result := GITLAB_IO_REPO_PARSER_TYPO.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], result["repo"])  # type: ignore[index]
    if result := GITLAB_COM_OWNER_PARSER.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], None)  # type: ignore[index]
    if result := GITLAB_IO_OWNER_PARSER.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], None)  # type: ignore[index]
    if result := GITLAB_IO_OWNER_PARSER_TYPO.parse(url):
        return types.CodeHostResult("gitlab", result["owner"], None)  # type: ignore[index]

    return None


def _parse_bitbucket_urls(url: str) -> types.CodeHostResult | None:
    if result := BITBUCKET_ORG_REPO_PARSER.parse(url):
        return types.CodeHostResult("bitbucket", result["owner"], result["repo"])  # type: ignore[index]

    return None


def _parse_sourceforge_urls(url: str) -> types.CodeHostResult | None:
    if result := SOURCEFORGE_REPO_PARSER.parse(url):
        return types.CodeHostResult("sourceforge", None, result["repo"])  # type: ignore[index]

    return None


def _clean_repo_name(repo: str) -> str:
    name = repo.split("/")[0]
    name = name.removesuffix(".git")

    return name


# Maximum URL length to prevent processing extremely long strings
MAX_URL_LENGTH = 2048


def _validate_and_normalize_url(url: str) -> str:
    """Validate and normalize a URL for code host parsing.

    Returns the normalized URL ready for parsing: no scheme or `www.`, lower case, typeset
    hyphens replaced, query, fragment and trailing punctuation cut off, and one trailing slash.
    Raises CodeHostParseError (a ValueError) if the URL is invalid.
    """
    if not url or not isinstance(url, str):
        raise CodeHostParseError("invalid_url", "URL must be a non-empty string")

    if len(url) > MAX_URL_LENGTH:
        raise CodeHostParseError(
            "invalid_url", f"URL exceeds maximum length of {MAX_URL_LENGTH} characters"
        )

    # Standardize the URL
    url = TYPESET_HYPHENS_PATTERN.sub("-", url.strip().lower())
    if not url:
        raise CodeHostParseError(
            "invalid_url", "URL must be a non-empty string after stripping whitespace"
        )

    # Remove the protocol and www only at the start (not inside a repository name)
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)

    # Cut the query string and fragment, then trailing sentence punctuation and slashes
    url = re.split(r"[?#]", url)[0].rstrip(TRAILING_PUNCTUATION)
    if not url:
        raise CodeHostParseError(
            "invalid_url", "URL contains only protocol prefix (http/https)"
        )

    # Ensure trailing slash for parser matching
    return url + "/"


def parse_code_host_url(url: str) -> types.CodeHostResult:
    """Parse a code host URL and extract host, owner, and repository name.

    Parameters
    ----------
    url : str
        The URL to parse. Must be a valid HTTP/HTTPS URL pointing to a
        supported code host (GitHub, GitLab, Bitbucket, SourceForge).

    Returns
    -------
    CodeHostResult
        Parsed result with host, owner, and name fields.

    Raises
    ------
    CodeHostParseError
        A ValueError subclass with a `reason` attribute, raised if the URL is empty, too
        long, cannot be parsed as a supported code host, or is a GitHub link that does not
        name a repository.
    """
    url = _validate_and_normalize_url(url)

    # GitHub has its own path-based parser, which raises with a reason when it is a GitHub URL
    # that does not name a repository
    result = _parse_github_urls(url)

    # Otherwise run the template parsers for the other hosts
    if result is None:
        result = (
            _parse_gitlab_urls(url)
            or _parse_bitbucket_urls(url)
            or _parse_sourceforge_urls(url)
        )

    # If no result, raise an error
    if result is None:
        raise CodeHostParseError("not_code_host")

    # Clean the repo name (GitHub names were already cleaned by their parser)
    if result.name and result.host != "github":
        result.name = _clean_repo_name(result.name)

    # For all hosts except SourceForge, the owner is required
    if result.host != "sourceforge" and result.owner is None:
        raise CodeHostParseError("not_code_host")

    # For SourceForge, the name is required
    if result.host == "sourceforge" and result.name is None:
        raise CodeHostParseError("not_code_host")

    return result


def clean_github_url(url: str) -> tuple[str, str]:
    """Reduce a GitHub link to its (owner, repo), or raise CodeHostParseError with a reason.

    Used where only GitHub repositories are wanted; a link to any other code host raises with
    the reason `not_github`.
    """
    result = parse_code_host_url(url)
    if result.host != "github" or result.owner is None or result.name is None:
        raise CodeHostParseError("not_github", "Not a GitHub repository")

    return result.owner, result.name


def _wrapped_parse_code_host_url(
    pair: types.BasicRepositoryDocumentPair,
) -> types.ExpandedRepositoryDocumentPair | types.ErrorResult:
    try:
        code_host_res = parse_code_host_url(pair.repo_url)

        # Check if github
        if (
            code_host_res.host != "github"
            or code_host_res.owner is None
            or code_host_res.name is None
        ):
            return types.ErrorResult(
                source=pair.source,
                step="code-host-parsing",
                identifier=pair.paper_doi,
                error="Not a GitHub repository",
                traceback="",
            )

        return types.ExpandedRepositoryDocumentPair(
            source=pair.source,
            repo_parts=types.RepoParts(
                host=code_host_res.host,
                owner=code_host_res.owner,
                name=code_host_res.name,
            ),
            paper_doi=pair.paper_doi,
            paper_extra_data=pair.paper_extra_data,
            paper_alternate_dois=pair.paper_alternate_dois,
        )

    except ValueError as e:
        return types.ErrorResult(
            source=pair.source,
            step="code-host-parsing",
            identifier=pair.paper_doi,
            error=str(e),
            traceback=traceback.format_exc(),
        )


def filter_repo_paper_pairs(
    pairs: list[types.BasicRepositoryDocumentPair],
    **kwargs: dict,
) -> types.SuccessAndErroredResultsLists[types.ExpandedRepositoryDocumentPair]:
    # Filter each repo pair
    # Accepting only GitHub full repository results
    results = [
        _wrapped_parse_code_host_url(pair)
        for pair in tqdm(
            pairs,
            desc="Filtering Repository Pairs",
        )
    ]

    # Split results
    split_results = types.SuccessAndErroredResultsLists(
        successful_results=[
            result
            for result in results
            if isinstance(result, types.ExpandedRepositoryDocumentPair)
        ],
        errored_results=[result for result in results if isinstance(result, types.ErrorResult)],
    )

    # Log total succeeded and errored
    print(f"Total succeeded: {len(split_results.successful_results)}")
    print(f"Total errored: {len(split_results.errored_results)}")

    return split_results
