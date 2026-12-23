"""Tests for the code host URL parser, mainly its GitHub handling of messy links in papers."""

import pytest

from rs_graph.utils.code_host_parsing import (
    CodeHostParseError,
    clean_github_url,
    parse_code_host_url,
)

###############################################################################


@pytest.mark.parametrize(
    ("url", "owner", "repo"),
    [
        ("https://github.com/foo/bar", "foo", "bar"),
        ("github.com/foo/bar.git", "foo", "bar"),
        ("GitHub.com/Foo/Bar/", "foo", "bar"),
        ("https://www.github.com/foo/bar", "foo", "bar"),
        ("github.com/foo/foo.github.io", "foo", "foo.github.io"),
        ("github.com/foo/bar/tree/main/src", "foo", "bar"),
        ("github.com/foo/bar/blob/main/README.md", "foo", "bar"),
        ("github.com/foo/bar?tab=readme", "foo", "bar"),
        ("github.com/foo/bar#readme", "foo", "bar"),
        ("github.com/foo/bar.", "foo", "bar"),
        ("github.com/foo/bar),", "foo", "bar"),
        ("github.com/foo/bar\u2010baz", "foo", "bar-baz"),
        ("github.com/foo/bar;visit=swh:1:dir:abc", "foo", "bar"),
        ("github.com/foo/bar@abc123", "foo", "bar"),
        ("github.com/foo/www.site", "foo", "www.site"),
        ("foo.github.io/bar/", "foo", "bar"),
        ("foo.github.io/", "foo", "foo.github.io"),
        ("foo.github.io/index.html", "foo", "foo.github.io"),
        # The deliberate typo rule: foo.github.com/bar is read as foo.github.io/bar
        ("foo.github.com/bar", "foo", "bar"),
        # Pasted-URL slips in front of github.com are still github.com
        ("http.github.com/foo/bar", "foo", "bar"),
        ("https.github.com/foo/bar", "foo", "bar"),
        ("https://www.www.github.com/foo/bar", "foo", "bar"),
    ],
)
def test_github_urls_reduce_to_owner_and_repo(url: str, owner: str, repo: str) -> None:
    """Messy GitHub links reduce to the owner and repository they name."""
    assert clean_github_url(url) == (owner, repo)


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("github.com/foo", "owner_only"),
        ("github.com/", "owner_only"),
        ("foo.github.com/", "owner_only"),
        ("github.com/orgs/foo", "reserved_path"),
        ("github.com/topics/ml", "reserved_path"),
        ("gist.github.com/foo/abc123", "subdomain"),
        ("docs.github.com/en/actions", "subdomain"),
        ("guides.github.com/activities/hello-world", "subdomain"),
        ("git-lfs.github.com/foo", "subdomain"),
        (f"github.com/{'a' * 40}/bar", "invalid_name"),
        (f"github.com/foo/{'a' * 101}", "invalid_name"),
        ("github.com/foo/bar%20", "invalid_name"),
        ("gitlab.com/foo/bar", "not_github"),
        ("example.com/foo/bar", "not_code_host"),
        ("", "invalid_url"),
    ],
)
def test_unusable_github_urls_say_why(url: str, reason: str) -> None:
    """Links that do not name a repository raise with a machine-readable reason."""
    with pytest.raises(CodeHostParseError) as error:
        clean_github_url(url)
    assert error.value.reason == reason
    # The main pipeline catches ValueError, so the new error must stay one
    assert isinstance(error.value, ValueError)


def test_other_code_hosts_still_parse() -> None:
    """GitLab, Bitbucket and SourceForge keep working."""
    gitlab = parse_code_host_url("https://gitlab.com/foo/bar")
    assert (gitlab.host, gitlab.owner, gitlab.name) == ("gitlab", "foo", "bar")
    bitbucket = parse_code_host_url("bitbucket.org/foo/bar")
    assert (bitbucket.host, bitbucket.owner, bitbucket.name) == ("bitbucket", "foo", "bar")
    sourceforge = parse_code_host_url("https://sourceforge.net/projects/bar/")
    assert (sourceforge.host, sourceforge.owner, sourceforge.name) == (
        "sourceforge",
        None,
        "bar",
    )
