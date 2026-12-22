#!/usr/bin/env python

"""Helpers shared by the armm_inferred sources: RS-Graph dedup, enrichment and ARMM scoring."""

from __future__ import annotations

import functools
import io
import itertools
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
DOI_PREFIX_PATTERN = r"^(https?://(dx\.)?doi\.org/|doi:\s*)"
# One sampling seed and one context window for every source
DEFAULT_SEED = 20261222
CONTEXT_CHARS = 200
S3_POOL_CONNECTIONS = 10

PairKey = tuple[str, str]

GITHUB_HOST = r"(?:[a-z0-9-]+\.github\.(?:io|com)|github\.com)"
# A link ends at whitespace, quotes, brackets, or the LaTeX and PDF characters in this set
URL_STOP_CHARACTERS = r"\s<>\"'\])}{\\|^`\u200b"
GITHUB_URL_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9@])(?:https?://)?(?:www\.)?{GITHUB_HOST}/[^{URL_STOP_CHARACTERS}]*",
    re.IGNORECASE,
)
# Sentence punctuation after a link; brackets and quotes already end a link
TRAILING_PUNCTUATION = ".,;:~\u201d\u2019"
# A line that ends a link with one of these continues the link on the next line
LINK_CUT_ENDINGS = ("/", "_", "-", "~", "=")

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


def normalized_doi(doi: pl.Expr) -> pl.Expr:
    """Lowercase a DOI column and strip any doi.org URL or "doi:" prefix."""
    return doi.str.strip_chars().str.to_lowercase().str.replace(DOI_PREFIX_PATTERN, "")


def add_primary_and_alternate_dois(
    pairs: pl.DataFrame,
    preprint_doi: str = "doi",
    published_doi: str = "published_doi",
    strip_version: bool = False,
) -> pl.DataFrame:
    """Add primary_doi (the published DOI when there is a different one) and alternate_doi.

    The alternate DOI is the preprint DOI; `strip_version` drops its OSF "_vN" suffix.
    """
    preprint = pl.col(preprint_doi)
    if strip_version:
        preprint = preprint.str.replace(r"_v\d+$", "")
    has_published = (
        pl.col(published_doi).is_not_null()
        & (pl.col(published_doi) != "")
        & (pl.col(published_doi) != preprint)
    )
    return pairs.with_columns(
        pl.when(has_published)
        .then(pl.col(published_doi))
        .otherwise(preprint)
        .alias("primary_doi"),
        pl.when(has_published).then(preprint).alias("alternate_doi"),
    )


def drop_pairs_already_in_rs_graph(pairs: pl.DataFrame) -> pl.DataFrame:
    """Drop pairs whose repository RS-Graph already links to the paper, under any of its DOIs.

    `pairs` needs primary_doi, alternate_doi and repo_identifier columns. A pair is dropped when
    its primary or alternate DOI matches a document DOI or a document_alternate_doi DOI of an
    RS-Graph document linked to the same repository.
    """
    documents = load_rs_graph_table("document").select(pl.col("id").alias("document_id"), "doi")
    alternates = load_rs_graph_table("document_alternate_doi").select("document_id", "doi")
    repositories = load_rs_graph_table("repository").select(
        pl.col("id").alias("repository_id"),
        (pl.col("owner") + "/" + pl.col("name")).str.to_lowercase().alias("repo_identifier"),
    )
    links = load_rs_graph_table("document_repository_link").select(
        "document_id", "repository_id"
    )
    existing = (
        links.join(pl.concat([documents, alternates]), on="document_id")
        .join(repositories, on="repository_id")
        .select(normalized_doi(pl.col("doi")).alias("_doi"), "repo_identifier")
        .unique()
    )

    kept = pairs
    for doi_column in ("primary_doi", "alternate_doi"):
        kept = (
            kept.with_columns(normalized_doi(pl.col(doi_column)).alias("_doi"))
            .join(existing, on=["_doi", "repo_identifier"], how="anti")
            .drop("_doi")
        )
    print(f"Dropped as already in RS-Graph: {len(pairs) - len(kept)}; remaining: {len(kept)}")
    return kept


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
    """Fetch OpenAlex details per DOI (threaded, cached on disk); failures stay as errors."""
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
    """Fetch GitHub details per (owner, name), keyed by lowercase "owner/name"; as above."""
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
# Model inputs and enriched fields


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


def readme_flags(readme: str | None, arxiv_id: str | None = None) -> dict[str, bool | None]:
    """Flag README phrases (unofficial, official, re-implementation...); None without a README.

    The arXiv ID check is only included when `arxiv_id` is given.
    """
    flags = {
        name: None if readme is None else pattern.search(readme) is not None
        for name, pattern in README_FLAG_PATTERNS.items()
    }
    if arxiv_id is not None:
        flags["readme_mentions_arxiv_id"] = None if readme is None else arxiv_id in readme
    return flags


def to_date(value: date | datetime | None) -> date | None:
    """Return the date part of a datetime; dates and None pass through."""
    return value.date() if isinstance(value, datetime) else value


def enriched_fields(
    article_models: types.OpenAlexResultModels,
    github_models: types.GitHubResultModels,
    arxiv_id: str | None = None,
) -> dict[str, Any]:
    """Return the article and repository details kept next to each scored pair."""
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
        **readme_flags(readme, arxiv_id),
    }


###############################################################################
# Enrich every pair through OpenAlex and GitHub


@dataclass(frozen=True)
class Enrichment:
    """Enriched pairs: the table (one row per pair), model inputs per pair, and the errors."""

    table: pl.DataFrame
    armm_inputs: dict[PairKey, binary_article_repo_em.InferenceReadyArticleRepositoryPair]
    adamm_inputs: dict[PairKey, tuple[list[dev_author_em.DeveloperDetails], list[str]]]
    errors: list[types.ErrorResult]


def enrich_pairs(
    pairs: pl.DataFrame,
    source_name: str,
    github_tokens_file: str,
    open_alex_tokens_file: str,
    cache_dir: Path | None,
    pair_id_column: str = "doi",
    candidate_dois: Callable[[dict[str, Any]], list[str]] | None = None,
    with_adamm: bool = False,
    arxiv_id_column: str | None = None,
) -> Enrichment:
    """Fetch OpenAlex and GitHub details for each pair and build the ARMM (and ADAMM) inputs.

    A pair is keyed by (`pair_id_column`, repo_identifier). `candidate_dois` gives the DOIs to
    try in order for a pair (default: its "doi"); the first OpenAlex can fetch is used.
    `pairs` needs repo_owner, repo_name and repo_identifier columns.
    """
    from ... import types

    rows = pairs.to_dicts()
    candidates = candidate_dois or (lambda row: [row["doi"]])
    articles = fetch_articles(
        sorted({doi for row in rows for doi in candidates(row)}),
        open_alex_tokens_file,
        cache_dir,
        source_name,
    )
    repos = fetch_repos(
        sorted({(row["repo_owner"], row["repo_name"]) for row in rows}),
        github_tokens_file,
        cache_dir,
        source_name,
    )

    armm_inputs: dict[PairKey, Any] = {}
    adamm_inputs: dict[PairKey, Any] = {}
    errors: list[types.ErrorResult] = []
    table_rows: list[dict[str, Any]] = []
    for row in rows:
        key = (row[pair_id_column], row["repo_identifier"])
        out: dict[str, Any] = {**row, "enrichment_ok": False, "openalex_doi_used": None}
        tried = [(doi, articles[doi]) for doi in candidates(row)]
        doi_used, article = next(
            ((d, a) for d, a in tried if not isinstance(a, types.ErrorResult)), (None, None)
        )
        repo = repos[row["repo_identifier"]]

        # The first failure of the pair (article, repository, or building inputs) is its error
        error: types.ErrorResult | None = None
        if article is None:
            error = next((a for _, a in tried if isinstance(a, types.ErrorResult)), None)
            out["error_step"] = error.step if error else "open-alex-article"
        elif isinstance(repo, types.ErrorResult):
            error = repo
        else:
            try:
                armm_inputs[key] = build_armm_input(article, repo)
                if with_adamm:
                    adamm_inputs[key] = build_adamm_input(article, repo)
                arxiv_id = row[arxiv_id_column] if arxiv_id_column else None
                out.update(enriched_fields(article, repo, arxiv_id))
                out.update(enrichment_ok=True, openalex_doi_used=doi_used)
            except Exception as e:
                armm_inputs.pop(key, None)
                error = types.ErrorResult(
                    source=source_name,
                    step="build-model-inputs",
                    identifier=f"{key[0]} {key[1]}",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
        if error is not None:
            errors.append(error)
            out["error_step"] = error.step
        out.setdefault("error_step", None)
        table_rows.append(out)

    print(f"Enriched ok: {len(armm_inputs)}; enrichment errors: {len(errors)}")
    return Enrichment(
        table=pl.DataFrame(table_rows, infer_schema_length=None),
        armm_inputs=armm_inputs,
        adamm_inputs=adamm_inputs,
        errors=errors,
    )


###############################################################################
# Scoring


def armm_input_text(pair: binary_article_repo_em.InferenceReadyArticleRepositoryPair) -> str:
    """Return the string the optimized ARMM reads for one article-repository pair."""
    from sci_soft_models.binary_article_repo_em import main as armm_main

    return armm_main._prepare_input(
        article_details=pair.article_details,
        repository_details=pair.repository_details,
        model_choice="optimized",
    )


def score_armm(texts: dict[PairKey, str]) -> dict[PairKey, tuple[str, float]]:
    """Run the ARMM's Hugging Face pipeline over prepared input texts; return (label, score).

    Needs only torch and transformers, so it runs offline on a machine with the model cached.
    """
    import torch
    from transformers import pipeline

    classifier = pipeline(
        "text-classification",
        model=ARMM_HF_MODEL,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
    )
    keys = list(texts)
    scores: dict[PairKey, tuple[str, float]] = {}
    for start in tqdm(range(0, len(keys), ARMM_BATCH_SIZE), desc="ARMM batches"):
        batch_keys = keys[start : start + ARMM_BATCH_SIZE]
        results = classifier([texts[key] for key in batch_keys])
        for key, result in zip(batch_keys, results, strict=True):
            scores[key] = (result["label"], float(result["score"]))
    return scores


def add_column_by_pair(
    pairs: pl.DataFrame,
    name: str,
    values: dict[PairKey, Any],
    dtype: pl.DataType | type[pl.DataType],
    pair_id_column: str = "doi",
) -> pl.DataFrame:
    """Add a column holding `values[(pair_id_column, repo_identifier)]`, null where missing."""
    return pairs.with_columns(
        pl.struct(pair_id_column, "repo_identifier")
        .map_elements(
            lambda pair: values.get((pair[pair_id_column], pair["repo_identifier"])),
            return_dtype=dtype,
        )
        .alias(name)
    )


def add_armm_columns(
    pairs: pl.DataFrame,
    scores: dict[PairKey, tuple[str, float]],
    pair_id_column: str = "doi",
) -> pl.DataFrame:
    """Add armm_label, armm_confidence, model name and version, and the pass_09994 flag.

    `scores` is keyed by (pair_id_column, repo_identifier). Only a "match" has a confidence.
    """
    from sci_soft_models import binary_article_repo_em

    assert all(label in ("match", "no-match") for label, _ in scores.values())
    details = binary_article_repo_em.get_model_details("optimized")
    score_table = pl.DataFrame(
        [(key[0], key[1], label, score) for key, (label, score) in scores.items()],
        schema={
            pair_id_column: pl.String,
            "repo_identifier": pl.String,
            "armm_label": pl.String,
            "score": pl.Float64,
        },
        orient="row",
    )
    return (
        pairs.join(score_table, on=[pair_id_column, "repo_identifier"], how="left")
        .with_columns(
            pl.when(pl.col("armm_label") == "match")
            .then(pl.col("score"))
            .alias("armm_confidence"),
            pl.lit(details.name).alias("armm_model_name"),
            pl.lit(details.version).alias("armm_model_version"),
        )
        .with_columns(
            ((pl.col("armm_label") == "match") & (pl.col("armm_confidence") >= ARMM_THRESHOLD))
            .fill_null(False)
            .alias("pass_09994")
        )
        .drop("score")
    )


def score_adamm(
    adamm_inputs: dict[PairKey, tuple[list[dev_author_em.DeveloperDetails], list[str]]],
) -> dict[PairKey, dict[str, Any]]:
    """Run the ADAMM per pair; return the best confidence and every (author, user, score)."""
    from sci_soft_models import dev_author_em

    from rs_graph.enrichment import entity_matching

    model = entity_matching._get_dev_author_model()
    scores: dict[PairKey, dict[str, Any]] = {}
    for key, (devs, authors) in tqdm(adamm_inputs.items(), desc="ADAMM pairs"):
        matches = (
            dev_author_em.match_devs_and_authors(
                devs=devs, authors=authors, loaded_dev_author_em_model=model
            )
            if devs and authors
            else []
        )
        scores[key] = {
            "max_confidence": max((m.confidence for m in matches), default=None),
            "matches": [(m.author, m.dev.username, m.confidence) for m in matches],
        }
    return scores


###############################################################################
# DOIs, links, HTTP, S3 and atomic writes


def clean_doi(value: Any) -> str | None:
    """Lowercase a DOI and strip any doi.org URL or "doi:" prefix; None when nothing is left."""
    if not isinstance(value, str):
        return None
    cleaned = re.sub(DOI_PREFIX_PATTERN, "", value.strip().lower())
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
def http_get(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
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


def ends_in_cut_link(line: str, hosts: tuple[str, ...] = ("github",)) -> bool:
    """Return True when the line ends in a link (to one of `hosts`) cut over the line break."""
    tokens = line.split()
    tail = tokens[-1].lower() if tokens else ""
    if not tail.endswith(LINK_CUT_ENDINGS):
        return False
    return (
        any(host in tail for host in hosts)
        or re.fullmatch(r"https?://(www\.)?", tail) is not None
    )


def join_lines(
    lines: list[str], separator: str = " ", hosts: tuple[str, ...] = ("github",)
) -> tuple[str, list[int]]:
    """Join text lines, gluing a link cut over a line break back together.

    Returns the text and each line's start offset in it. The character the line ended on stays.
    """
    pieces: list[str] = []
    starts: list[int] = []
    offset = 0
    for i, line in enumerate(lines):
        if i > 0:
            glue = "" if ends_in_cut_link(lines[i - 1], hosts) else separator
            pieces.append(glue)
            offset += len(glue)
        starts.append(offset)
        pieces.append(line)
        offset += len(line)
    return "".join(pieces), starts


def s3_client() -> Any:
    """Return this thread's S3 client, created on first use."""
    import boto3
    from botocore.config import Config

    if not hasattr(_THREAD_LOCAL, "s3"):
        config = Config(
            max_pool_connections=S3_POOL_CONNECTIONS,
            retries={"max_attempts": 10, "mode": "adaptive"},
        )
        _THREAD_LOCAL.s3 = boto3.client("s3", region_name="us-east-1", config=config)
    return _THREAD_LOCAL.s3


class S3RangeFile(io.RawIOBase):
    """Seekable read-only view of a requester-pays S3 object, fetched with ranged GETs."""

    def __init__(self, bucket: str, key: str, size: int) -> None:
        self._bucket = bucket
        self._key = key
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        """Report that reading is supported."""
        return True

    def seekable(self) -> bool:
        """Report that seeking is supported."""
        return True

    def tell(self) -> int:
        """Return the current offset."""
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to an offset, as io does."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        """Fill the buffer with one ranged read."""
        if self._pos >= self._size:
            return 0
        end = min(self._pos + len(buffer), self._size) - 1
        response = s3_client().get_object(
            Bucket=self._bucket,
            Key=self._key,
            Range=f"bytes={self._pos}-{end}",
            RequestPayer="requester",
        )
        data = response["Body"].read()
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)
