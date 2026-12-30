#!/usr/bin/env python

from __future__ import annotations

import os
import time
import traceback
from functools import lru_cache

from sci_soft_models import binary_article_repo_em, dev_author_em
from sci_soft_models.binary_article_repo_em import main as armm_main

from .. import types
from ..db import models as db_models

HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", "/tmp/hf-cache")

# Number of texts per GPU forward pass of the dev-author model
DEV_AUTHOR_MODEL_BATCH_SIZE = 64

# Number of texts per GPU forward pass of the article-repository model (long texts, so fewer)
ARTICLE_REPO_MODEL_BATCH_SIZE = 16


@lru_cache(maxsize=1)
def _get_dev_author_model():
    return dev_author_em.load_dev_author_em_model(
        cache_dir=HF_CACHE_DIR,
        batch_size=DEV_AUTHOR_MODEL_BATCH_SIZE,
    )


@lru_cache(maxsize=1)
def _get_article_repo_model():
    return binary_article_repo_em.load_binary_article_repository_em_model(
        model_choice="optimized",
        cache_dir=HF_CACHE_DIR,
        batch_size=ARTICLE_REPO_MODEL_BATCH_SIZE,
    )


###############################################################################


def _match_stored_pairs(pairs: list[types.StoredRepositoryDocumentPair]) -> None:
    """Match devs and researchers for all pairs in one model call, raising on failure."""
    if not pairs:
        return

    # Get start time
    start_time = time.perf_counter()

    # Get the model details
    model_details = dev_author_em.get_model_details()

    # Convert db types to ml ready types and create LUTs for each pair
    dev_username_to_dev_details_per_pair = []
    dev_username_to_dev_model_per_pair = []
    researcher_name_to_researcher_model_per_pair = []
    for pair in pairs:
        dev_username_to_dev_details_per_pair.append(
            {
                dev_account_model.username: (
                    dev_author_em.DeveloperDetails(
                        username=dev_account_model.username,
                        name=dev_account_model.name,
                        email=dev_account_model.email,
                    )
                )
                for dev_account_model in pair.developer_account_models
            }
        )
        dev_username_to_dev_model_per_pair.append(
            {
                dev_account_model.username: dev_account_model
                for dev_account_model in pair.developer_account_models
            }
        )
        researcher_name_to_researcher_model_per_pair.append(
            {researcher.name: researcher for researcher in pair.researcher_models}
        )

    # Predict matches for all pairs in one batched model call
    matches_per_pair = dev_author_em.match_dev_author_groups(
        [
            (
                list(dev_username_to_dev_details.values()),
                list(researcher_name_to_researcher_model.keys()),
            )
            for dev_username_to_dev_details, researcher_name_to_researcher_model in zip(
                dev_username_to_dev_details_per_pair,
                researcher_name_to_researcher_model_per_pair,
                strict=True,
            )
        ],
        loaded_dev_author_em_model=_get_dev_author_model(),
    )

    # Get end time
    elapsed_seconds = time.perf_counter() - start_time

    for pair, matches, dev_username_to_dev_model, researcher_name_to_researcher_model in zip(
        pairs,
        matches_per_pair,
        dev_username_to_dev_model_per_pair,
        researcher_name_to_researcher_model_per_pair,
        strict=True,
    ):
        # Create the linked pairs
        linked_dev_researcher_pairs: list[db_models.ResearcherDeveloperAccountLink] = []
        for matched_dev_author in matches:
            # Find the matching db models
            dev_username = matched_dev_author.dev.username
            researcher_name = matched_dev_author.author

            # Create formal link
            assert researcher_name_to_researcher_model[researcher_name].id is not None, (
                f"Researcher model for {researcher_name} does not have an ID"
            )
            assert dev_username_to_dev_model[dev_username].id is not None, (
                f"Developer account model for {dev_username} does not have an ID"
            )
            linked_researcher_dev_account = db_models.ResearcherDeveloperAccountLink(
                researcher_id=researcher_name_to_researcher_model[researcher_name].id,
                developer_account_id=dev_username_to_dev_model[dev_username].id,
                predictive_model_name=model_details.name,
                predictive_model_version=model_details.version,
                predictive_model_confidence=matched_dev_author.confidence,
            )
            linked_dev_researcher_pairs.append(linked_researcher_dev_account)

        # Attach
        pair.researcher_developer_links = linked_dev_researcher_pairs

        # The group's time is split evenly across its pairs
        pair.author_developer_matching_time_seconds = elapsed_seconds / len(pairs)


def _match_one_pair(
    pair: types.StoredRepositoryDocumentPair,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    """Match devs and researchers for a single pair, returning an error result on failure."""
    try:
        _match_stored_pairs([pair])
        return pair

    except Exception as e:
        return types.ErrorResult(
            source=pair.dataset_source_model.name,
            step="developer-researcher-linking",
            identifier=pair.document_model.doi,
            error=str(e),
            traceback=traceback.format_exc(),
        )


def match_devs_and_researchers(
    pair: types.StoredRepositoryDocumentPair | types.ErrorResult,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    return pair if isinstance(pair, types.ErrorResult) else _match_one_pair(pair)


def match_devs_and_researchers_batch(
    pairs: list[types.StoredRepositoryDocumentPair | types.ErrorResult],
) -> list[types.StoredRepositoryDocumentPair | types.ErrorResult]:
    try:
        _match_stored_pairs([pair for pair in pairs if not isinstance(pair, types.ErrorResult)])
        return pairs

    except Exception:
        # One bad pair fails the shared call, so retry each pair alone
        return [
            pair if isinstance(pair, types.ErrorResult) else _match_one_pair(pair)
            for pair in pairs
        ]


def to_inference_ready_pair(
    open_alex_models: types.OpenAlexResultModels,
    github_models: types.GitHubResultModels,
) -> binary_article_repo_em.InferenceReadyArticleRepositoryPair:
    """Build the input the article-repository matching model reads for one pair."""
    document = open_alex_models.document_model
    repository = github_models.repository_model
    readme = github_models.repository_readme_model

    article_details = binary_article_repo_em.ArticleDetails(
        title=document.title,
        doi=document.doi,
        publication_date=document.publication_date,
        abstract_content=open_alex_models.document_abstract_model.content,
    )
    repository_details = binary_article_repo_em.RepositoryDetails(
        owner=repository.owner,
        name=repository.name,
        description=repository.description,
        primary_language=repository.primary_language,
        is_fork=repository.is_fork,
        creation_datetime=repository.creation_datetime,
        last_pushed_datetime=repository.last_pushed_datetime,
        stargazers_count=repository.stargazers_count,
        forks_count=repository.forks_count,
        open_issues_count=repository.open_issues_count,
        commits_count=repository.commits_count,
        size_kb=repository.size_kb,
        topics=repository.topics.split(";") if repository.topics else [],
        readme_content=readme.content if readme else None,
    )
    return binary_article_repo_em.InferenceReadyArticleRepositoryPair(
        article_details=article_details,
        repository_details=repository_details,
    )


def _prep_for_article_repository_matching(
    unchecked_possible_pair: types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair,
) -> types.AuthorArticleAndDeveloperRepositoryPairPreppedForMatching | types.ErrorResult:
    try:
        inference_ready_pair = to_inference_ready_pair(
            unchecked_possible_pair.author_article.open_alex_results_models,
            unchecked_possible_pair.developer_repository.github_result_models,
        )

        return types.AuthorArticleAndDeveloperRepositoryPairPreppedForMatching(
            author_developer_link_id=unchecked_possible_pair.author_developer_link_id,
            article_doi=unchecked_possible_pair.article_doi,
            repository_identifier=unchecked_possible_pair.repository_identifier,
            author_article=unchecked_possible_pair.author_article,
            developer_repository=unchecked_possible_pair.developer_repository,
            inference_ready_pair=inference_ready_pair,
        )

    except Exception as e:
        return types.ErrorResult(
            source="author-developer-article-repo-discovery",
            step="prep-article-repo-matching",
            identifier=(
                f"{unchecked_possible_pair.author_developer_link_id}-"
                f"{unchecked_possible_pair.article_doi}-"
                f"{unchecked_possible_pair.repository_identifier}"
            ),
            error=str(e),
            traceback=traceback.format_exc(),
        )


def predict_article_repository_pairs(
    inference_ready_pairs: list[binary_article_repo_em.InferenceReadyArticleRepositoryPair],
) -> list[types.ArticleRepositoryPrediction] | types.ErrorResult:
    """
    Score every pair with the article-repository matching model, matches and non-matches.

    Returns one prediction per pair, in the same order. The model package's own
    `match_articles_and_repositories` keeps only the matches, so this prepares the same input
    text (as that function does, with the "optimized" model) and calls the loaded model on all
    of it at once. Snowball sampling keeps using the package function.
    """
    try:
        model_details = binary_article_repo_em.get_model_details("optimized")
        # `_prepare_input` is private in sci-soft-models; it is the one place the text is built
        texts = [
            armm_main._prepare_input(
                article_details=pair.article_details,
                repository_details=pair.repository_details,
                model_choice="optimized",
            )
            for pair in inference_ready_pairs
        ]
        outputs = _get_article_repo_model()(texts)

        return [
            types.ArticleRepositoryPrediction(
                label=output["label"],
                confidence=float(output["score"]),
                model_name=model_details.name,
                model_version=model_details.version,
            )
            for output in outputs
        ]

    except Exception as e:
        return types.ErrorResult(
            source="article-repository-matching",
            step="article-repository-matching",
            identifier="",
            error=str(e),
            traceback=traceback.format_exc(),
        )


def match_articles_and_repositories(
    inference_ready_article_repository_pairs: list[
        types.AuthorArticleAndDeveloperRepositoryPairPreppedForMatching
    ],
) -> list[types.MatchedAuthorArticleAndDeveloperRepositoryPair] | types.ErrorResult:
    try:
        # Create LUT to match after prediction
        inputs_lut = {
            (pair.article_doi, pair.repository_identifier): pair
            for pair in inference_ready_article_repository_pairs
        }

        # Predict match
        results = binary_article_repo_em.match_articles_and_repositories(
            inference_ready_article_repository_pairs=[
                pair.inference_ready_pair for pair in inference_ready_article_repository_pairs
            ],
            model_choice="optimized",
            loaded_binary_article_repo_em_model=_get_article_repo_model(),
            skip_pairs_with_missing_or_short_readme=False,
        )

        # Results LUT
        results_lut = {
            (
                result.article_details.doi,
                f"{result.repository_details.owner}/{result.repository_details.name}",
            ): result
            for result in results
        }

        # Convert to typed results
        return [
            types.MatchedAuthorArticleAndDeveloperRepositoryPair(
                author_developer_link_id=inputs_lut[key].author_developer_link_id,
                article_doi=inputs_lut[key].article_doi,
                repository_identifier=inputs_lut[key].repository_identifier,
                author_article=inputs_lut[key].author_article,
                developer_repository=inputs_lut[key].developer_repository,
                matched_details=results_lut[key],
            )
            for key in results_lut.keys()
        ]

    except Exception as e:
        return types.ErrorResult(
            source="snowball-sampling-discovery",
            step="article-repository-matching",
            identifier="",
            error=str(e),
            traceback=traceback.format_exc(),
        )
