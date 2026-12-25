"""Names for GitHub tokens, so messages can say which token failed without showing its value.

`.github-tokens.yml` gives every token a short name (for example `eva` or `izzy`). The token
loaders (`gh_tokens_loader`) return only the values, so this module reads the same file for the
names. Call `remember_github_token_names` once after choosing a tokens file; anywhere that must
report on a token then uses `github_token_name(token)`, which never returns any part of the
token itself.
"""

from __future__ import annotations

import os
from pathlib import Path

import msgspec
from gh_tokens_loader.types import MultipleTokenDetails

###############################################################################

DEFAULT_TOKENS_FILE = Path(".github-tokens.yml")
UNKNOWN_TOKEN_NAME = "a token that is not in the tokens file"

# token value -> name, filled by `remember_github_token_names`
_names_by_token: dict[str, str] = {}


def read_github_token_names(tokens_file: os.PathLike | str | Path) -> dict[str, str]:
    """Return {token value: name} for every token in a tokens file, expired ones included."""
    with open(tokens_file, "rb") as open_file:
        details = msgspec.yaml.decode(open_file.read(), type=MultipleTokenDetails)
    return {token.token: name for name, token in (details.tokens or {}).items()}


def remember_github_token_names(tokens_file: os.PathLike | str | Path) -> None:
    """Remember the names in a tokens file, for later calls to `github_token_name`."""
    _names_by_token.update(read_github_token_names(tokens_file))


def github_token_name(token: str | None) -> str:
    """Return the name a token has in the tokens file; never any part of the token's value.

    If no tokens file was remembered yet, this reads the default one (`.github-tokens.yml` in
    the working folder) once, and gives up quietly if it is not there.
    """
    if not token:
        return "no token"
    if not _names_by_token and DEFAULT_TOKENS_FILE.exists():
        remember_github_token_names(DEFAULT_TOKENS_FILE)
    return _names_by_token.get(token, UNKNOWN_TOKEN_NAME)
