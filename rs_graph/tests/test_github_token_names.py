"""A bad-credentials path must report the token's name and never its value."""

from pathlib import Path
from unittest.mock import patch

import pytest

from rs_graph import types
from rs_graph.enrichment import github
from rs_graph.sources.armm_inferred import enrich
from rs_graph.utils import github_token_names

SECRET = "github_pat_SECRETVALUE0123456789abcdef"
TOKENS_YAML = f"""tokens:
  eva:
    token: "{SECRET}"
    expiration_date: null
  izzy:
    token: "ghp_OTHERSECRET0123456789abcdefghijkl"
    expiration_date: "2020-01-01"
"""


@pytest.fixture
def tokens_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / ".github-tokens.yml"
    path.write_text(TOKENS_YAML)
    monkeypatch.setattr(github_token_names, "_names_by_token", {})
    return path


def test_names_come_from_the_tokens_file_expired_ones_included(tokens_file: Path) -> None:
    github_token_names.remember_github_token_names(tokens_file)
    assert github_token_names.github_token_name(SECRET) == "eva"
    assert (
        github_token_names.github_token_name("ghp_OTHERSECRET0123456789abcdefghijkl") == "izzy"
    )


def test_an_unknown_token_is_never_echoed(tokens_file: Path) -> None:
    github_token_names.remember_github_token_names(tokens_file)
    described = github_token_names.github_token_name("ghp_not_in_the_file_0123456789")
    assert "ghp_" not in described and "0123456789" not in described
    assert github_token_names.github_token_name(None) == "no token"


def test_bad_credentials_prints_the_name_and_not_the_token(
    tokens_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    github_token_names.remember_github_token_names(tokens_file)
    with patch.object(github, "_setup_gh_api", side_effect=RuntimeError("Bad credentials")):
        github.process_github_repo(
            source="test",
            repo_parts=types.RepoParts(host="github", owner="foo", name="bar"),
            github_api_key=SECRET,
        )
    printed = capsys.readouterr()
    assert "eva" in printed.out
    assert SECRET not in printed.out + printed.err


def test_a_rejected_token_is_named_and_not_printed(
    tokens_file: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Response:
        status_code = 401

    monkeypatch.setattr(enrich.requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(enrich.NotEnoughGitHubTokensError):
        enrich.working_github_tokens(str(tokens_file))
    printed = capsys.readouterr()
    assert "'eva' was rejected" in printed.out
    assert SECRET not in printed.out + printed.err
