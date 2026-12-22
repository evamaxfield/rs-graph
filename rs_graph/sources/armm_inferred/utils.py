#!/usr/bin/env python

"""Helpers shared by the new-source GitHub link modules (enrichment, scoring)."""

from __future__ import annotations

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

import polars as pl
import requests
from tqdm import tqdm

# types, code_host_parsing and sci_soft_models load lazily so scan steps run without them
if TYPE_CHECKING:
    from sci_soft_models import binary_article_repo_em, dev_author_em

    from ... import types

###############################################################################

ENRICHMENT_SOURCE = "pwc-unofficial"
DEFAULT_RS_GRAPH_FULL_DIR = "rs-graph-v2-hf-upload/full"
OPEN_ALEX_MAX_THREADS = 4
ARMM_BATCH_SIZE = 64
ADAMM_MATCH_THRESHOLD = 0.97
ARMM_THRESHOLD = 0.9994

PairKey = tuple[str, str]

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
# Existing RS-Graph pairs


def load_existing_pairs(full_dir: Path, include_alternate_dois: bool = False) -> pl.DataFrame:
    """Return RS-Graph's unique (doi, repo_identifier) pairs, lowercased."""
    documents = pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"]).rename(
        {"id": "document_id"}
    )
    if include_alternate_dois:
        alternates = pl.read_parquet(
            full_dir / "document_alternate_doi.parquet", columns=["document_id", "doi"]
        )
        documents = pl.concat([documents, alternates])
    repositories = pl.read_parquet(
        full_dir / "repository.parquet", columns=["id", "owner", "name"]
    ).select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links = pl.read_parquet(
        full_dir / "document_repository_link.parquet", columns=["document_id", "repository_id"]
    )
    return (
        links.join(documents.with_columns(pl.col("doi").str.to_lowercase()), on="document_id")
        .join(repositories, on="repository_id")
        .select("doi", "repo_identifier")
        .unique()
    )


def drop_existing_rs_graph_pairs(
    df: pl.DataFrame,
    rs_graph_full_dir: str | None = None,
) -> pl.DataFrame:
    """Drop pairs already in RS-Graph and flag paper and repo overlap."""
    full_dir = Path(rs_graph_full_dir or DEFAULT_RS_GRAPH_FULL_DIR)

    documents = pl.read_parquet(full_dir / "document.parquet", columns=["id", "doi"]).rename(
        {"id": "document_id"}
    )
    repositories = pl.read_parquet(
        full_dir / "repository.parquet", columns=["id", "owner", "name"]
    ).rename({"id": "repository_id"})
    links = pl.read_parquet(
        full_dir / "document_repository_link.parquet",
        columns=["document_id", "repository_id", "dataset_source_id"],
    )
    sources = pl.read_parquet(full_dir / "dataset_source.parquet", columns=["id", "name"])

    documents = documents.with_columns(pl.col("doi").str.to_lowercase())
    repositories = repositories.with_columns(
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier")
    )

    existing_pairs = (
        links.join(documents, on="document_id")
        .join(repositories, on="repository_id")
        .select("doi", "repo_identifier")
        .unique()
    )
    pwc_source_ids = sources.filter(pl.col("name") == "pwc")["id"].to_list()
    pwc_doc_ids = links.filter(pl.col("dataset_source_id").is_in(pwc_source_ids))[
        "document_id"
    ].unique()
    pwc_dois = documents.filter(pl.col("document_id").is_in(pwc_doc_ids))["doi"]
    print(f"RS-Graph existing (doi, repo) pairs: {len(existing_pairs)}")

    kept = df.join(existing_pairs, on=["doi", "repo_identifier"], how="anti")
    print(f"Dropped as already in RS-Graph: {len(df) - len(kept)}; remaining: {len(kept)}")

    kept = kept.with_columns(
        pl.col("doi").is_in(documents["doi"].implode()).alias("paper_in_rs_graph"),
        pl.col("doi").is_in(pwc_dois.implode()).alias("paper_has_rs_graph_pwc_link"),
        pl.col("repo_identifier")
        .is_in(repositories["repo_identifier"].implode())
        .alias("repo_in_rs_graph"),
    )
    print(
        f"Paper in RS-Graph: {kept['paper_in_rs_graph'].sum()}; "
        f"paper has RS-Graph pwc link: {kept['paper_has_rs_graph_pwc_link'].sum()}; "
        f"repo in RS-Graph: {kept['repo_in_rs_graph'].sum()}"
    )
    return kept


###############################################################################
# Cached enrichment


def safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def run_cached(
    cache_path: Path | None,
    fetch: Callable[[], Any],
) -> Any:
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
    source: str = ENRICHMENT_SOURCE,
) -> dict[str, types.OpenAlexResultModels | types.ErrorResult]:
    from ... import types
    from ...bin import pipeline_utils
    from ...enrichment import article

    tokens = pipeline_utils._load_open_alex_tokens(open_alex_tokens_file)
    token_cycle = itertools.cycle(tokens)
    token_lock = threading.Lock()

    def _one(doi: str) -> types.OpenAlexResultModels | types.ErrorResult:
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
            tqdm(executor.map(_one, dois), total=len(dois), desc="Fetching OpenAlex articles")
        )
    return dict(zip(dois, results, strict=True))


def fetch_repos(
    repos: list[tuple[str, str]],
    github_tokens_file: str,
    cache_dir: Path | None,
    source: str = ENRICHMENT_SOURCE,
) -> dict[str, types.GitHubResultModels | types.ErrorResult]:
    from gh_tokens_loader import GitHubTokensCycler

    from ... import types
    from ...enrichment import github

    cycler = GitHubTokensCycler(gh_tokens_file=github_tokens_file)
    n_tokens = len(cycler)
    token_lock = threading.Lock()

    def _one(owner_and_name: tuple[str, str]) -> types.GitHubResultModels | types.ErrorResult:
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
            tqdm(executor.map(_one, repos), total=len(repos), desc="Fetching GitHub repos")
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
        name="pwc-unofficial-armm",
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


def clean_doi(value: Any, strip_doi_scheme: bool = False) -> str | None:
    """Lowercase a DOI and strip its doi.org URL prefix (and a "doi:" prefix if asked)."""
    if not isinstance(value, str):
        return None
    pattern = r"^https?://(dx\.)?doi\.org/"
    if strip_doi_scheme:
        pattern = r"^(https?://(dx\.)?doi\.org/|doi:\s*)"
    cleaned = re.sub(pattern, "", value.strip().lower())
    return cleaned or None


def parse_github_link(
    url: str, strip_git_suffix: bool = False
) -> tuple[str, str | None, str | None]:
    """Return (status, owner, name) for a link; owner and name are None unless status is ok."""
    from ...utils import code_host_parsing

    url = re.split(r"[?#]", url)[0]
    owner: str | None = None
    name: str | None = None
    try:
        parsed = code_host_parsing.parse_code_host_url(url)
    except ValueError:
        status = "error"
    else:
        owner, name = parsed.owner, parsed.name
        if parsed.host != "github":
            status = "not_github"
        elif owner and name:
            status = "ok"
        else:
            status = "owner_only"
    if status != "ok":
        return status, None, None
    if strip_git_suffix and name and name.lower().endswith(".git"):
        name = name[:-4]
    return status, owner, name


def parse_links(
    hits: list[dict[str, Any]], strip_git_suffix: bool = False
) -> list[dict[str, Any]]:
    """Run each hit's URL through the code host parser and record how it went."""
    out: list[dict[str, Any]] = []
    for hit in hits:
        status, owner, name = parse_github_link(hit["url"], strip_git_suffix)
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


def thread_session(user_agent: str | None = None) -> requests.Session:
    """Return this thread's requests session for a user agent, creating it on first use."""
    if not hasattr(_THREAD_LOCAL, "sessions"):
        _THREAD_LOCAL.sessions = {}
    sessions: dict[str | None, requests.Session] = _THREAD_LOCAL.sessions
    if user_agent not in sessions:
        session = requests.Session()
        if user_agent is not None:
            session.headers["User-Agent"] = user_agent
        sessions[user_agent] = session
    return sessions[user_agent]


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
