#!/usr/bin/env python

"""Helpers shared by the armm_inferred sources: RS-Graph dedup, enrichment and ARMM scoring."""

from __future__ import annotations

import functools
import itertools
import os
import pickle
import re
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import backoff
import polars as pl
import requests
from tqdm import tqdm

# Heavy imports load inside the functions that use them, so scan steps run without them
if TYPE_CHECKING:
    from sci_soft_models import binary_article_repo_em, dev_author_em

    from ... import types

###############################################################################

RS_GRAPH_HF_DATASET = "sci-soft-collections/rs-graph-v2-full"
USER_AGENT = "rs-graph-research-client (https://github.com/evamaxfield/rs-graph)"
OPEN_ALEX_MAX_THREADS = 4
ARMM_BATCH_SIZE = 64
ARMM_HF_MODEL = "evamxb/binary-article-repo-em-clf-optimized"
ADAMM_MATCH_THRESHOLD = 0.97
ARMM_THRESHOLD = 0.9994
HTTP_TIMEOUT_SECONDS = 60

PairKey = tuple[str, str]

GITHUB_HOST = r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)"
# A link ends at whitespace, quotes, brackets, or the LaTeX and PDF characters in this set
URL_STOP_CHARACTERS = r"\s<>\"'\])}{\\|^`\u200b"
GITHUB_URL_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?{GITHUB_HOST}/[^{URL_STOP_CHARACTERS}]*",
    re.IGNORECASE,
)
# Punctuation that belongs to the sentence around a link, not to the link
TRAILING_PUNCTUATION = ".,;:)]}'\"~\u201d\u2019>"

README_FLAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "readme_mentions_unofficial": re.compile(r"\bun-?official\b", re.IGNORECASE),
    "readme_mentions_reimplementation": re.compile(r"re-?implement", re.IGNORECASE),
    "readme_mentions_official": re.compile(r"(?<!un)(?<!un-)\bofficial\b", re.IGNORECASE),
    "readme_mentions_implementation_of": re.compile(
        r"(pytorch|tensorflow|keras|jax|paddle|mindspore|mxnet|chainer)"
        r"\s+(re-?)?implementation\s+of",
        re.IGNORECASE,
    ),
}

###############################################################################
# RS-Graph dedup


@functools.cache
def load_rs_graph_table(table: str) -> pl.DataFrame:
    """Return one RS-Graph table from Hugging Face (cached on disk after the first download)."""
    from datasets import Dataset, load_dataset

    dataset = load_dataset(RS_GRAPH_HF_DATASET, table, split="train")
    assert isinstance(dataset, Dataset)
    return pl.DataFrame(dataset.data.table)


def rs_graph_pairs() -> pl.DataFrame:
    """Return RS-Graph's lowercased (doi, repo_identifier) pairs, alternate DOIs included."""
    documents = load_rs_graph_table("document").select(pl.col("id").alias("document_id"), "doi")
    alternates = load_rs_graph_table("document_alternate_doi").select("document_id", "doi")
    repositories = load_rs_graph_table("repository").select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links = load_rs_graph_table("document_repository_link").select(
        "document_id", "repository_id"
    )
    return (
        links.join(pl.concat([documents, alternates]), on="document_id")
        .join(repositories, on="repository_id")
        .select(pl.col("doi").str.to_lowercase(), "repo_identifier")
        .unique()
    )


def drop_pairs_already_in_rs_graph(
    pairs: pl.DataFrame, doi_columns: tuple[str, ...] = ("doi",)
) -> pl.DataFrame:
    """Drop pairs RS-Graph has under any DOI column; flag kept pairs sharing a paper or repo."""
    existing = rs_graph_pairs()
    print(f"RS-Graph (doi, repo) pairs, alternate DOIs included: {len(existing)}")

    kept = pairs
    for doi_column in doi_columns:
        kept = kept.join(
            existing.rename({"doi": doi_column}), on=[doi_column, "repo_identifier"], how="anti"
        )
    print(f"Dropped as already in RS-Graph: {len(pairs) - len(kept)}; remaining: {len(kept)}")

    # A kept pair can still share its paper or its repository with a different RS-Graph pair
    return kept.with_columns(
        pl.any_horizontal(
            pl.col(c).is_in(existing["doi"].implode()) for c in doi_columns
        ).alias("paper_in_rs_graph"),
        pl.col("repo_identifier")
        .is_in(existing["repo_identifier"].implode())
        .alias("repo_in_rs_graph"),
    )


###############################################################################
# Cached enrichment


def safe_name(key: str) -> str:
    """Return a string safe to use as a cache file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def run_cached(
    cache_path: Path | None,
    fetch: Callable[[], Any],
) -> Any:
    """Return the pickled result at `cache_path` if there is one; else fetch and pickle it."""
    if cache_path is not None and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    result = fetch()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(cache_path, pickle.dumps(result))
    return result


def fetch_articles(
    dois: list[str],
    open_alex_tokens_file: str,
    cache_dir: Path | None,
    source: str,
) -> dict[str, types.OpenAlexResultModels | types.ErrorResult]:
    from ... import types
    from ...bin import pipeline_utils
    from ...enrichment import article

    tokens = pipeline_utils._load_open_alex_tokens(open_alex_tokens_file)
    token_cycle = itertools.cycle(tokens)
    token_lock = threading.Lock()

    def _fetch_one_article(doi: str) -> types.OpenAlexResultModels | types.ErrorResult:
        def _fetch() -> types.OpenAlexResultModels | types.ErrorResult:
            with token_lock:
                token = next(token_cycle)
            try:
                return article.process_article(
                    paper_doi=doi,
                    source=source,
                    open_alex_token=token,
                    semantic_scholar_api_key="",
                    fetch_author_details=True,
                    fetch_grant_details=False,
                    skip_semantic_scholar=True,
                )
            except Exception as e:
                return types.ErrorResult(
                    source=source,
                    step="open-alex-article",
                    identifier=doi,
                    error=str(e),
                    traceback=traceback.format_exc(),
                )

        path = cache_dir / "articles" / f"{safe_name(doi)}.pkl" if cache_dir else None
        return run_cached(path, _fetch)

    with ThreadPoolExecutor(max_workers=OPEN_ALEX_MAX_THREADS) as executor:
        results = list(
            tqdm(
                executor.map(_fetch_one_article, dois),
                total=len(dois),
                desc="Fetching OpenAlex articles",
            )
        )
    return dict(zip(dois, results, strict=True))


def fetch_repos(
    repos: list[tuple[str, str]],
    github_tokens_file: str,
    cache_dir: Path | None,
    source: str,
) -> dict[str, types.GitHubResultModels | types.ErrorResult]:
    from gh_tokens_loader import GitHubTokensCycler

    from ... import types
    from ...enrichment import github

    cycler = GitHubTokensCycler(gh_tokens_file=github_tokens_file)
    n_tokens = len(cycler)
    token_lock = threading.Lock()

    def _fetch_one_repo(
        owner_and_name: tuple[str, str],
    ) -> types.GitHubResultModels | types.ErrorResult:
        owner, name = owner_and_name

        def _fetch() -> types.GitHubResultModels | types.ErrorResult:
            with token_lock:
                token = next(cycler)
            try:
                return github.process_github_repo(
                    source=source,
                    repo_parts=types.RepoParts(host="github", owner=owner, name=name),
                    github_api_key=token,
                    fetch_repo_data=True,
                    fetch_repo_languages=False,
                    fetch_repo_readme=True,
                    fetch_repo_contributors=True,
                    fetch_repo_commits_count=True,
                    fetch_repo_files=False,
                )
            except Exception as e:
                return types.ErrorResult(
                    source=source,
                    step="github-repo",
                    identifier=f"{owner}/{name}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )

        path = (
            cache_dir / "repos" / f"{safe_name(f'{owner}/{name}'.lower())}.pkl"
            if cache_dir
            else None
        )
        return run_cached(path, _fetch)

    with ThreadPoolExecutor(max_workers=n_tokens) as executor:
        results = list(
            tqdm(
                executor.map(_fetch_one_repo, repos),
                total=len(repos),
                desc="Fetching GitHub repos",
            )
        )
    return {
        f"{owner}/{name}".lower(): r for (owner, name), r in zip(repos, results, strict=True)
    }


###############################################################################
# Model inputs


def build_armm_input(
    article_models: types.OpenAlexResultModels,
    github_models: types.GitHubResultModels,
) -> binary_article_repo_em.InferenceReadyArticleRepositoryPair:
    from sci_soft_models import binary_article_repo_em

    doc = article_models.document_model
    repo = github_models.repository_model
    readme = github_models.repository_readme_model

    return binary_article_repo_em.InferenceReadyArticleRepositoryPair(
        article_details=binary_article_repo_em.ArticleDetails(
            title=doc.title,
            doi=doc.doi,
            publication_date=doc.publication_date,
            abstract_content=article_models.document_abstract_model.content,
        ),
        repository_details=binary_article_repo_em.RepositoryDetails(
            owner=repo.owner,
            name=repo.name,
            description=repo.description,
            primary_language=repo.primary_language,
            is_fork=repo.is_fork,
            creation_datetime=repo.creation_datetime,
            last_pushed_datetime=repo.last_pushed_datetime,
            stargazers_count=repo.stargazers_count,
            forks_count=repo.forks_count,
            open_issues_count=repo.open_issues_count,
            commits_count=repo.commits_count,
            size_kb=repo.size_kb,
            topics=repo.topics.split(";") if repo.topics else [],
            readme_content=readme.content if readme else None,
        ),
    )


def build_adamm_input(
    article_models: types.OpenAlexResultModels,
    github_models: types.GitHubResultModels,
) -> tuple[list[dev_author_em.DeveloperDetails], list[str]]:
    from sci_soft_models import dev_author_em

    devs = [
        dev_author_em.DeveloperDetails(
            username=c.developer_account_model.username,
            name=c.developer_account_model.name,
            email=c.developer_account_model.email,
        )
        for c in (github_models.repository_contributor_details or [])
    ]
    authors = [r.researcher_model.name for r in (article_models.researcher_details or [])]
    return devs, authors


###############################################################################
# Scoring


def score_on_worker(
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    adamm_inputs: dict[PairKey, tuple[list[dev_author_em.DeveloperDetails], list[str]]],
) -> dict[str, dict[PairKey, dict[str, Any]]]:
    from sci_soft_models import dev_author_em

    from rs_graph.enrichment import entity_matching

    armm_model = entity_matching._get_article_repo_model()
    adamm_model = entity_matching._get_dev_author_model()

    keys = list(armm_inputs.keys())
    matched = match_armm_batches(armm_inputs, armm_model, progress=True)

    armm_out = armm_results_for_keys(keys, matched)

    # Run the ADAMM per pair
    adamm_out: dict[PairKey, dict[str, Any]] = {}
    for key, (devs, authors) in tqdm(adamm_inputs.items(), desc="ADAMM pairs"):
        if not devs or not authors:
            adamm_out[key] = {"max_confidence": None, "matches": []}
            continue
        matches = dev_author_em.match_devs_and_authors(
            devs=devs,
            authors=authors,
            loaded_dev_author_em_model=adamm_model,
        )
        adamm_out[key] = {
            "max_confidence": max((m.confidence for m in matches), default=None),
            "matches": [(m.author, m.dev.username, m.confidence) for m in matches],
        }

    return {"armm": armm_out, "adamm": adamm_out}


def score_pairs(
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    adamm_inputs: dict[PairKey, tuple[list[dev_author_em.DeveloperDetails], list[str]]],
    use_coiled: bool,
    coiled_region: str = "us-west-2",
) -> dict[str, dict[PairKey, dict[str, Any]]]:
    """Score all pairs with the ARMM and ADAMM, on one Coiled GPU worker or in-process."""
    if not use_coiled:
        return score_on_worker(armm_inputs, adamm_inputs)

    import coiled

    environ = {"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else None
    remote_score = coiled.function(
        vm_type="g4dn.xlarge",
        n_workers=1,
        spot_policy="spot_with_fallback",
        idle_timeout="30 minutes",
        keepalive="2m",
        region=coiled_region,
        environ=environ,
        name="armm-inferred-scoring",
    )(score_on_worker)

    start = time.perf_counter()
    try:
        results = remote_score(armm_inputs, adamm_inputs)
    finally:
        print(f"Remote scoring wall clock: {time.perf_counter() - start:.1f}s")
        # Stop the cluster now instead of waiting for the idle timeout
        remote_score.cluster.close()
    return results


###############################################################################
# Batched ARMM matching and result shapes


def match_armm_batches(
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair],
    model: Any,
    progress: bool = False,
) -> dict[PairKey, dict[str, Any]]:
    """Run the loaded ARMM in batches; return confidence and model info for matches only."""
    from sci_soft_models import binary_article_repo_em

    keys = list(armm_inputs.keys())
    matched: dict[PairKey, dict[str, Any]] = {}
    starts = range(0, len(keys), ARMM_BATCH_SIZE)
    for start in tqdm(starts, desc="ARMM batches") if progress else starts:
        batch_keys = keys[start : start + ARMM_BATCH_SIZE]
        id_to_key = {id(armm_inputs[k].article_details): k for k in batch_keys}
        results = binary_article_repo_em.match_articles_and_repositories(
            inference_ready_article_repository_pairs=[armm_inputs[k] for k in batch_keys],
            model_choice="optimized",
            loaded_binary_article_repo_em_model=model,
            skip_pairs_with_missing_or_short_readme=False,
        )
        for result in results:
            matched[id_to_key[id(result.article_details)]] = {
                "confidence": result.confidence,
                "model_name": result.model_name,
                "model_version": result.model_version,
            }
    return matched


def armm_results_for_keys(
    keys: list[PairKey], matched: dict[PairKey, dict[str, Any]]
) -> dict[PairKey, dict[str, Any]]:
    """Return an ARMM result per key; keys the model did not return are no-match."""
    from sci_soft_models import binary_article_repo_em

    details = binary_article_repo_em.get_model_details("optimized")
    out: dict[PairKey, dict[str, Any]] = {}
    for key in keys:
        hit = matched.get(key)
        out[key] = armm_result(
            "match" if hit else "no-match",
            hit["confidence"] if hit else None,
            hit["model_name"] if hit else details.name,
            hit["model_version"] if hit else details.version,
        )
    return out


def armm_input_text(pair: binary_article_repo_em.InferenceReadyArticleRepositoryPair) -> str:
    """Return the string the optimized ARMM reads for one article-repository pair."""
    from sci_soft_models.binary_article_repo_em import main as armm_main

    return armm_main._prepare_input(
        article_details=pair.article_details,
        repository_details=pair.repository_details,
        model_choice="optimized",
    )


def armm_result(
    label: str, score: float | None, model_name: str, model_version: str
) -> dict[str, Any]:
    """Return one ARMM result row; only a "match" carries a confidence."""
    is_match = label == "match"
    return {
        "label": "match" if is_match else "no-match",
        "confidence": score if is_match else None,
        "model_name": model_name,
        "model_version": model_version,
    }


def score_armm_texts(texts: list[str]) -> list[tuple[str, float]]:
    """Run the ARMM's Hugging Face pipeline over prepared input texts; return (label, score)."""
    import torch
    from transformers import pipeline

    classifier = pipeline(
        "text-classification",
        model=ARMM_HF_MODEL,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
    )
    results: list[tuple[str, float]] = []
    for start in tqdm(range(0, len(texts), ARMM_BATCH_SIZE), desc="ARMM batches"):
        batch = classifier(texts[start : start + ARMM_BATCH_SIZE])
        results.extend((r["label"], float(r["score"])) for r in batch)
    return results


###############################################################################
# Model inputs for one pair


@dataclass(frozen=True)
class ModelInputs:
    """ARMM input, enriched fields, and optionally the ADAMM input and ARMM text of one pair."""

    armm: binary_article_repo_em.InferenceReadyArticleRepositoryPair
    fields: dict[str, Any]
    adamm: tuple[list[dev_author_em.DeveloperDetails], list[str]] | None
    text: str | None


def build_model_inputs(
    key: PairKey,
    article: types.OpenAlexResultModels,
    repo: types.GitHubResultModels,
    source_name: str,
    arxiv_id: str | None = None,
    with_adamm: bool = False,
    with_text: bool = False,
) -> ModelInputs | types.ErrorResult:
    """Build every model input for one pair; any exception becomes a build-model-inputs error.

    With `arxiv_id` None the `readme_mentions_arxiv_id` flag is dropped from the fields.
    """
    from ... import types

    try:
        armm = build_armm_input(article, repo)
        adamm = build_adamm_input(article, repo) if with_adamm else None
        text = armm_input_text(armm) if with_text else None
        fields = enriched_fields({"arxiv_id": arxiv_id or ""}, article, repo)
        if arxiv_id is None:
            fields.pop("readme_mentions_arxiv_id", None)
    except Exception as e:
        return types.ErrorResult(
            source=source_name,
            step="build-model-inputs",
            identifier=f"{key[0]} {key[1]}",
            error=str(e),
            traceback=traceback.format_exc(),
        )
    return ModelInputs(armm=armm, fields=fields, adamm=adamm, text=text)


###############################################################################
# DOIs, links, HTTP sessions and atomic writes


def clean_doi(value: Any) -> str | None:
    """Lowercase a DOI and strip any doi.org URL or "doi:" prefix; None when nothing is left."""
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", value.strip().lower())
    return cleaned or None


def find_github_urls(text: str | None) -> list[str]:
    """Return every GitHub or github.io URL in the text, without trailing punctuation."""
    if not text or "github" not in text.lower():
        return []
    urls = (m.group(0).rstrip(TRAILING_PUNCTUATION) for m in GITHUB_URL_PATTERN.finditer(text))
    return [url for url in urls if url]


def parse_github_link(url: str) -> tuple[str, str | None, str | None]:
    """Return (status, owner, name) for a link; owner and name are None unless status is ok."""
    from ...utils import code_host_parsing

    url = re.split(r"[?#]", url)[0]
    try:
        parsed = code_host_parsing.parse_code_host_url(url)
    except ValueError:
        return "error", None, None
    if parsed.host != "github":
        return "not_github", None, None
    if not (parsed.owner and parsed.name):
        return "owner_only", None, None
    # Repository names cannot end in ".git", so the suffix is a clone-URL leftover
    return "ok", parsed.owner, parsed.name.removesuffix(".git")


def parse_links(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run each hit's URL through the code host parser and record how it went."""
    out: list[dict[str, Any]] = []
    for hit in hits:
        status, owner, name = parse_github_link(hit["url"])
        ok = status == "ok"
        out.append(
            {
                **hit,
                "parse_status": status,
                "repo_owner": owner,
                "repo_name": name,
                "repo_identifier": f"{owner}/{name}".lower() if ok else None,
            }
        )
    return out


_THREAD_LOCAL = threading.local()


def thread_session() -> requests.Session:
    """Return this thread's requests session, creating it on first use."""
    if not hasattr(_THREAD_LOCAL, "session"):
        _THREAD_LOCAL.session = requests.Session()
        _THREAD_LOCAL.session.headers["User-Agent"] = USER_AGENT
    return _THREAD_LOCAL.session


@backoff.on_exception(backoff.expo, requests.RequestException, max_tries=3)
def get(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
    """GET with retries; return None for a missing or non-public URL (403, 404), else raise."""
    response = thread_session().get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
    if response.status_code in (403, 404):
        return None
    response.raise_for_status()
    return response


class RateLimiter:
    """Space requests across all threads, and push everyone back after a 429."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.n_429 = 0

    def wait(self) -> None:
        """Block until this thread's request slot."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def pause(self, seconds: float) -> None:
        """Push every thread's next slot back, after a 429."""
        with self.lock:
            self.n_429 += 1
            self.next_at = max(self.next_at, time.monotonic() + seconds)


def write_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a .tmp file beside the target, then move it into place."""
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


###############################################################################
# Enriched fields


def readme_flags(readme: str | None, arxiv_id: str) -> dict[str, bool | None]:
    if readme is None:
        return dict.fromkeys([*README_FLAG_PATTERNS, "readme_mentions_arxiv_id"])
    flags: dict[str, bool | None] = {
        name: pattern.search(readme) is not None
        for name, pattern in README_FLAG_PATTERNS.items()
    }
    flags["readme_mentions_arxiv_id"] = arxiv_id in readme
    return flags


def to_date(value: date | datetime | None) -> date | None:
    return value.date() if isinstance(value, datetime) else value


def enriched_fields(
    link: dict[str, Any],
    article_models: types.OpenAlexResultModels,
    github_models: types.GitHubResultModels,
) -> dict[str, Any]:
    doc = article_models.document_model
    repo = github_models.repository_model
    readme = (
        github_models.repository_readme_model.content
        if github_models.repository_readme_model
        else None
    )
    contributors = github_models.repository_contributor_details or []
    created = to_date(repo.creation_datetime)
    published = to_date(doc.publication_date)

    return {
        "openalex_title": doc.title,
        "publication_date": published,
        "abstract": article_models.document_abstract_model.content,
        "author_names": [
            r.researcher_model.name for r in article_models.researcher_details or []
        ],
        "repo_description": repo.description,
        "repo_created": repo.creation_datetime,
        "repo_last_pushed": repo.last_pushed_datetime,
        "stars": repo.stargazers_count,
        "forks": repo.forks_count,
        "is_fork": repo.is_fork,
        "commits_count": repo.commits_count,
        "primary_language": repo.primary_language,
        "topics": repo.topics.split(";") if repo.topics else [],
        "readme": readme,
        "contributor_usernames": [c.developer_account_model.username for c in contributors],
        "contributor_names": [
            c.developer_account_model.name
            for c in contributors
            if c.developer_account_model.name is not None
        ],
        "repo_created_minus_pub_days": (
            (created - published).days if created and published else None
        ),
        **readme_flags(readme, link["arxiv_id"]),
    }
