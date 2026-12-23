"""API tokens shared by the threads of a run: a round-robin pool, and a GitHub pool that checks
its tokens and keeps lookups under GitHub's hourly limit.

GitHub allows 5,000 requests an hour per token and a repository costs about three requests
(the repository, its README and its commit count), so the pool paces repositories to what the
working tokens allow. A token GitHub rejects (401) is dropped. When fewer than
`MIN_GITHUB_TOKENS` work, `next_token` raises `NotEnoughTokensError` so the run can stop
that source
and tell someone, rather than quietly marking every repository as failed.
"""

from __future__ import annotations

import functools
import itertools
import threading
import time

import requests
from gh_tokens_loader import load_gh_tokens

from ...bin import pipeline_utils
from ...utils.github_token_names import github_token_name, remember_github_token_names
from . import http_fetch

###############################################################################

MIN_GITHUB_TOKENS = 3
GITHUB_RATE_LIMIT_URL = "https://api.github.com/rate_limit"
CHECK_EVERY_SECONDS = 3600
GITHUB_REQUESTS_PER_TOKEN_HOUR = 5000
GITHUB_REQUESTS_PER_REPOSITORY = 3
# Stay a little under the limit, since other work may share a token
GITHUB_QUOTA_SHARE = 0.9


class NotEnoughTokensError(RuntimeError):
    """Fewer than `MIN_GITHUB_TOKENS` GitHub tokens work."""


class TokenPool:
    """Hand out tokens in turn; safe to share between threads."""

    def __init__(self, tokens: list[str]) -> None:
        self._cycle = itertools.cycle(tokens)
        self._lock = threading.Lock()

    def next_token(self) -> str:
        """Return the next token in the cycle."""
        with self._lock:
            return next(self._cycle)


def load_open_alex_pool(tokens_file: str) -> TokenPool:
    """Return a pool over the OpenAlex tokens in a tokens file."""
    return TokenPool(pipeline_utils._load_open_alex_tokens(tokens_file))


class GitHubTokenPool:
    """A pool of GitHub tokens that are checked when first used, and again every hour."""

    def __init__(self, tokens_file: str) -> None:
        self._candidates = sorted(load_gh_tokens(tokens_file))
        # So messages can name a token (never show it)
        remember_github_token_names(tokens_file)
        self._working: list[str] = []
        self._pool: TokenPool | None = None
        self._limiter: http_fetch.RateLimiter | None = None
        self._checked_at = float("-inf")
        self._lock = threading.Lock()

    def _check(self) -> None:
        """Ask GitHub which candidate tokens it accepts (a 401 means revoked or expired)."""
        working = []
        for token in self._candidates:
            response = requests.get(
                GITHUB_RATE_LIMIT_URL, headers={"Authorization": f"Bearer {token}"}, timeout=20
            )
            if response.status_code != 401:
                working.append(token)
            else:
                name = github_token_name(token)
                print(f"GitHub token '{name}' was rejected (401)", flush=True)
        self._working = working
        self._pool = TokenPool(working) if working else None
        # Repositories a second that the working tokens allow, over their hourly quota
        per_second = (
            len(working)
            * GITHUB_REQUESTS_PER_TOKEN_HOUR
            * GITHUB_QUOTA_SHARE
            / 3600
            / GITHUB_REQUESTS_PER_REPOSITORY
        )
        self._limiter = http_fetch.RateLimiter(per_second) if working else None
        self._checked_at = time.monotonic()
        print(f"GitHub tokens: {len(working)} working of {len(self._candidates)}", flush=True)

    @property
    def n_working(self) -> int:
        """Return how many tokens worked at the last check (checking first if never checked)."""
        with self._lock:
            if self._checked_at == float("-inf"):
                self._check()
            return len(self._working)

    def next_token(self) -> str:
        """Return a working token after waiting for this repository's slot under the limit."""
        with self._lock:
            if time.monotonic() - self._checked_at > CHECK_EVERY_SECONDS:
                self._check()
            if len(self._working) < MIN_GITHUB_TOKENS or self._pool is None:
                raise NotEnoughTokensError(
                    f"only {len(self._working)} GitHub tokens work; renew .github-tokens.yml"
                )
            pool, limiter = self._pool, self._limiter
        assert limiter is not None
        limiter.wait()
        return pool.next_token()


@functools.cache
def github_pool(tokens_file: str) -> GitHubTokenPool:
    """Return the one GitHub pool for a tokens file, shared by every thread and source.

    Sharing it keeps all the sources of a run under the tokens' hourly limit together.
    """
    return GitHubTokenPool(tokens_file)
