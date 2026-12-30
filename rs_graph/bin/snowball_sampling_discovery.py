#!/usr/bin/env python

import itertools
import json
import os
import signal
import time
import traceback
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import polars as pl
import typer
from dotenv import load_dotenv
from gh_tokens_loader import GitHubTokensCycler
from prefect import flow, unmapped
from sci_soft_models import binary_article_repo_em
from tqdm import tqdm

from rs_graph import __version__ as rs_graph_version
from rs_graph import types
from rs_graph.bin.pipeline_utils import (
    DEFAULT_GITHUB_TOKENS_FILE,
    DEFAULT_OPEN_ALEX_TOKENS_FILE,
    _balanced_lists,
    _close_coiled_clusters,
    _complete_matched_paper,
    _complete_matched_repository,
    _fill_contributor_profiles,
    _gather_results,
    _get_cluster_kwargs,
    _get_gpu_environ,
    _handle_sigint,
    _load_open_alex_tokens,
    _look_up_contributor_profile,
    _shutdown_requested,
    _stage_two_work,
    _summarize_errors,
    _warm_up_clusters,
    _wrap_func_with_coiled_prefect_task,
)
from rs_graph.data import DATA_FILES_DIR
from rs_graph.db import models as db_models
from rs_graph.db import utils as db_utils
from rs_graph.enrichment import article, entity_matching, github
from rs_graph.utils import api_stats
from rs_graph.utils.dt_and_td import parse_timedelta

###############################################################################

app = typer.Typer()

###############################################################################


def _get_author_articles_for_researcher(
    author_developer_link_id: int,
    researcher_open_alex_id: str,
    open_alex_token: str,
    semantic_scholar_api_key: str,
) -> list[types.AuthorArticleDetails | types.ErrorResult] | types.ErrorResult:
    # Get the articles for the researcher
    researcher_articles = article.get_articles_for_researcher(
        researcher_open_alex_id=researcher_open_alex_id,
        open_alex_token=open_alex_token,
        semantic_scholar_api_key=semantic_scholar_api_key,
    )

    if isinstance(researcher_articles, types.ErrorResult):
        return researcher_articles

    author_article_details_list: list[types.AuthorArticleDetails | types.ErrorResult] = []
    for work_and_oa_results in researcher_articles:
        if isinstance(work_and_oa_results, types.ErrorResult):
            author_article_details_list.append(work_and_oa_results)
        else:
            author_article_details = types.AuthorArticleDetails(
                author_developer_link_id=author_developer_link_id,
                researcher_open_alex_id=researcher_open_alex_id,
                pyalex_work=work_and_oa_results.pyalex_work,
                open_alex_results_models=work_and_oa_results.open_alex_results,
            )
            author_article_details_list.append(author_article_details)

    return author_article_details_list


def _get_developer_repositories_for_developer(
    author_developer_link_id: int,
    developer_account_username: str,
    github_api_key: str,
) -> list[types.DeveloperRepositoryDetails | types.ErrorResult] | types.ErrorResult:
    # Get the repositories for the developer
    developer_repositories = github.get_github_repos_for_developer(
        username=developer_account_username,
        github_api_key=github_api_key,
    )

    if isinstance(developer_repositories, types.ErrorResult):
        return developer_repositories

    developer_repository_details_list: list[
        types.DeveloperRepositoryDetails | types.ErrorResult
    ] = []
    for github_result in developer_repositories:
        if isinstance(github_result, types.ErrorResult):
            developer_repository_details_list.append(github_result)
        else:
            developer_repository_details = types.DeveloperRepositoryDetails(
                author_developer_link_id=author_developer_link_id,
                developer_account_username=developer_account_username,
                github_result_models=github_result,
            )
            developer_repository_details_list.append(developer_repository_details)

    return developer_repository_details_list


def _is_checkable_article(
    item: types.AuthorArticleDetails, ignorable_doi_spans: list[str]
) -> bool:
    """Whether an article has a DOI that is not in an ignorable span."""
    doi = item.open_alex_results_models.document_model.doi
    return doi is not None and not any(span in doi.lower() for span in ignorable_doi_spans)


def _flatten_and_check_articles_in_db(
    all_author_articles_and_errors: list[
        list[types.AuthorArticleDetails | types.ErrorResult] | types.ErrorResult
    ],
    database_path: str,
    ignorable_doi_spans: list[str],
    extended_processing: bool,
) -> list[types.AuthorArticleDetails | types.FilteredResult | types.ErrorResult]:
    possible_count = 0
    to_process_count = 0
    no_doi_count = 0
    ignorable_doi_count = 0
    already_in_db_count = 0
    extended_in_db_count = 0
    flattened_results: list[
        types.AuthorArticleDetails | types.FilteredResult | types.ErrorResult
    ] = []

    # Check every article that gets past the DOI filters against the database in one go
    checkable_articles = {
        (
            item.open_alex_results_models.document_model.doi,
            item.open_alex_results_models.document_model.title,
        )
        for author_articles_and_errors in all_author_articles_and_errors
        if not isinstance(author_articles_and_errors, types.ErrorResult)
        for item in author_articles_and_errors
        if isinstance(item, types.AuthorArticleDetails)
        and _is_checkable_article(item, ignorable_doi_spans)
    }
    link_qualities = dict(
        zip(
            checkable_articles,
            db_utils.check_article_links_quality_in_db(
                articles=list(checkable_articles), database_path=database_path
            ),
            strict=True,
        )
    )

    for author_articles_and_errors in all_author_articles_and_errors:
        if isinstance(author_articles_and_errors, types.ErrorResult):
            flattened_results.append(author_articles_and_errors)
        else:
            for item in author_articles_and_errors:
                if isinstance(item, types.ErrorResult):
                    flattened_results.append(item)
                else:
                    possible_count += 1
                    if item.open_alex_results_models.document_model.doi is None:
                        no_doi_count += 1
                        filtered_result = types.FilteredResult(
                            source=item.researcher_open_alex_id,
                            identifier=item.open_alex_results_models.document_model.title,
                            reason="No DOI available",
                        )
                        flattened_results.append(filtered_result)

                    elif not _is_checkable_article(item, ignorable_doi_spans):
                        ignorable_doi_count += 1
                        filtered_result = types.FilteredResult(
                            source=item.researcher_open_alex_id,
                            identifier=item.open_alex_results_models.document_model.doi,
                            reason=f"DOI in ignorable spans ({', '.join(ignorable_doi_spans)})",
                        )
                        flattened_results.append(filtered_result)

                    else:
                        link_quality = link_qualities[
                            (
                                item.open_alex_results_models.document_model.doi,
                                item.open_alex_results_models.document_model.title,
                            )
                        ]
                        if link_quality == "has_good_link":
                            already_in_db_count += 1
                            filtered_result = types.FilteredResult(
                                source=item.researcher_open_alex_id,
                                identifier=item.open_alex_results_models.document_model.doi,
                                reason="Already in database",
                            )
                            flattened_results.append(filtered_result)
                        elif link_quality == "has_only_poor_links" and extended_processing:
                            extended_in_db_count += 1
                            to_process_count += 1
                            item.is_extended = True
                            flattened_results.append(item)
                        elif link_quality == "has_only_poor_links" and not extended_processing:
                            already_in_db_count += 1
                            filtered_result = types.FilteredResult(
                                source=item.researcher_open_alex_id,
                                identifier=item.open_alex_results_models.document_model.doi,
                                reason="Already in database",
                            )
                            flattened_results.append(filtered_result)
                        else:
                            to_process_count += 1
                            flattened_results.append(item)

    total_filtered = no_doi_count + ignorable_doi_count + already_in_db_count
    print(
        f"Filtered {total_filtered} of {possible_count} author-articles: "
        f"{no_doi_count} no DOI, {ignorable_doi_count} ignorable DOI, "
        f"{already_in_db_count} already in DB. "
        f"{extended_in_db_count} extended (in DB with only poor links). "
        f"{to_process_count} to process."
    )

    return flattened_results


def _flatten_and_check_repositories_in_db(
    all_developer_repositories_and_errors: list[
        list[types.DeveloperRepositoryDetails | types.ErrorResult] | types.ErrorResult
    ],
    database_path: str,
    ignore_forks: bool,
    extended_processing: bool,
) -> list[types.DeveloperRepositoryDetails | types.FilteredResult | types.ErrorResult]:
    possible_count = 0
    to_process_count = 0
    extended_in_db_count = 0
    flattened_results: list[
        types.DeveloperRepositoryDetails | types.FilteredResult | types.ErrorResult
    ] = []

    # Check every repository against the database in one go
    unique_repositories = {
        (
            item.github_result_models.code_host_model.name,
            item.github_result_models.repository_model.owner,
            item.github_result_models.repository_model.name,
        )
        for developer_repositories_and_errors in all_developer_repositories_and_errors
        if not isinstance(developer_repositories_and_errors, types.ErrorResult)
        for item in developer_repositories_and_errors
        if isinstance(item, types.DeveloperRepositoryDetails)
    }
    link_qualities = dict(
        zip(
            unique_repositories,
            db_utils.check_repository_links_quality_in_db(
                repositories=list(unique_repositories), database_path=database_path
            ),
            strict=True,
        )
    )

    for developer_repositories_and_errors in all_developer_repositories_and_errors:
        if isinstance(developer_repositories_and_errors, types.ErrorResult):
            flattened_results.append(developer_repositories_and_errors)
        else:
            for item in developer_repositories_and_errors:
                if isinstance(item, types.ErrorResult):
                    flattened_results.append(item)
                else:
                    possible_count += 1
                    link_quality = link_qualities[
                        (
                            item.github_result_models.code_host_model.name,
                            item.github_result_models.repository_model.owner,
                            item.github_result_models.repository_model.name,
                        )
                    ]
                    if link_quality == "has_good_link":
                        filtered_result = types.FilteredResult(
                            source=item.developer_account_username,
                            identifier=(
                                f"{item.github_result_models.repository_model.owner}/"
                                f"{item.github_result_models.repository_model.name}"
                            ),
                            reason="Already in database",
                        )
                        flattened_results.append(filtered_result)

                    elif link_quality == "has_only_poor_links" and extended_processing:
                        extended_in_db_count += 1
                        to_process_count += 1
                        item.is_extended = True
                        flattened_results.append(item)

                    elif link_quality == "has_only_poor_links" and not extended_processing:
                        filtered_result = types.FilteredResult(
                            source=item.developer_account_username,
                            identifier=(
                                f"{item.github_result_models.repository_model.owner}/"
                                f"{item.github_result_models.repository_model.name}"
                            ),
                            reason="Already in database",
                        )
                        flattened_results.append(filtered_result)

                    elif ignore_forks and item.github_result_models.repository_model.is_fork:
                        filtered_result = types.FilteredResult(
                            source=item.developer_account_username,
                            identifier=(
                                f"{item.github_result_models.repository_model.owner}/"
                                f"{item.github_result_models.repository_model.name}"
                            ),
                            reason="Repository is a fork and forks are being ignored",
                        )
                        flattened_results.append(filtered_result)

                    else:
                        to_process_count += 1
                        flattened_results.append(item)

    already_in_db_count = possible_count - to_process_count - extended_in_db_count
    print(
        f"Filtered out {already_in_db_count} developer-repositories already in DB. "
        f"{extended_in_db_count} extended (in DB with only poor links). "
        f"{to_process_count} to process."
    )

    return flattened_results


def _combine_to_possible_pairs(  # noqa: C901
    author_articles: list[
        types.AuthorArticleDetails | types.FilteredResult | types.ErrorResult
    ],
    developer_repositories: list[
        types.DeveloperRepositoryDetails | types.FilteredResult | types.ErrorResult
    ],
    negative_td: timedelta,
    positive_td: timedelta,
) -> list[types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair]:
    # Create a lookup of author_developer_link_id to list of author_articles
    author_articles_lut: dict[int, list[types.AuthorArticleDetails]] = {}
    filtered_author_articles: list[types.FilteredResult] = []
    errored_author_articles: list[types.ErrorResult] = []
    for item in author_articles:
        if isinstance(item, types.AuthorArticleDetails):
            if item.author_developer_link_id not in author_articles_lut:
                author_articles_lut[item.author_developer_link_id] = []
            author_articles_lut[item.author_developer_link_id].append(item)
        elif isinstance(item, types.FilteredResult):
            filtered_author_articles.append(item)
        elif isinstance(item, types.ErrorResult):
            errored_author_articles.append(item)

    # Create a lookup of author_developer_link_id to list of developer_repositories
    developer_repositories_lut: dict[int, list[types.DeveloperRepositoryDetails]] = {}
    filtered_developer_repositories: list[types.FilteredResult] = []
    errored_developer_repositories: list[types.ErrorResult] = []
    for item in developer_repositories:
        if isinstance(item, types.DeveloperRepositoryDetails):
            if item.author_developer_link_id not in developer_repositories_lut:
                developer_repositories_lut[item.author_developer_link_id] = []
            developer_repositories_lut[item.author_developer_link_id].append(item)
        elif isinstance(item, types.FilteredResult):
            filtered_developer_repositories.append(item)
        elif isinstance(item, types.ErrorResult):
            errored_developer_repositories.append(item)

    # Log observability info
    print(f"Author-developer links with articles: {len(author_articles_lut)}")
    print(f"Author-developer links with repos: {len(developer_repositories_lut)}")
    if errored_author_articles:
        _summarize_errors(errored_author_articles, "author-article")
    if errored_developer_repositories:
        _summarize_errors(errored_developer_repositories, "developer-repo")

    # Find common author_developer_link_ids
    common_author_developer_link_ids = set(author_articles_lut.keys()).intersection(
        set(developer_repositories_lut.keys())
    )
    print(
        f"Author-developer links with both articles AND repos: "
        f"{len(common_author_developer_link_ids)}"
    )

    # Combine author articles and developer repositories for common author_developer_link_ids
    unchecked_possible_combinations: list[
        types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair
    ] = []
    for author_developer_link_id in common_author_developer_link_ids:
        for author_article in author_articles_lut[author_developer_link_id]:
            for developer_repository in developer_repositories_lut[author_developer_link_id]:
                # Convert to datetimes
                article_published_date = (
                    author_article.open_alex_results_models.document_model.publication_date
                )
                article_published_dt = datetime(
                    year=article_published_date.year,
                    month=article_published_date.month,
                    day=article_published_date.day,
                )
                repo_created_dt = (
                    developer_repository.github_result_models.repository_model.creation_datetime
                )
                if repo_created_dt is None:
                    continue

                # Remove timezone info for comparison
                if article_published_dt.tzinfo is not None:
                    article_published_dt = article_published_dt.replace(tzinfo=None)
                if repo_created_dt.tzinfo is not None:
                    repo_created_dt = repo_created_dt.replace(tzinfo=None)

                # Must be within the allowed datetime difference
                datetime_difference = article_published_dt - repo_created_dt
                if negative_td < datetime_difference < positive_td:
                    unchecked_possible_combinations.append(
                        types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair(
                            author_developer_link_id=author_developer_link_id,
                            article_doi=author_article.open_alex_results_models.document_model.doi,
                            repository_identifier=(
                                f"{developer_repository.github_result_models.repository_model.owner}/"
                                f"{developer_repository.github_result_models.repository_model.name}"
                            ),
                            author_article=author_article,
                            developer_repository=developer_repository,
                        )
                    )

    return unchecked_possible_combinations


def _get_unique_repositories(
    unchecked_possible_combinations: list[
        types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair
    ],
) -> list[types.DeveloperRepositoryDetails]:
    unique_repos_set = set()
    unique_developer_repositories: list[types.DeveloperRepositoryDetails] = []
    for item in unchecked_possible_combinations:
        repo_identifier = item.repository_identifier
        if repo_identifier not in unique_repos_set:
            unique_repos_set.add(repo_identifier)
            unique_developer_repositories.append(item.developer_repository)

    return unique_developer_repositories


def _enrich_repository_with_data_required_for_matching(
    developer_repository: types.DeveloperRepositoryDetails,
    github_api_key: str,
) -> types.DeveloperRepositoryDetails | types.ErrorResult:
    result = github.process_github_repo(
        source="snowball-sampling-discovery",
        repo_parts=types.RepoParts(
            host=developer_repository.github_result_models.code_host_model.name,
            owner=developer_repository.github_result_models.repository_model.owner,
            name=developer_repository.github_result_models.repository_model.name,
        ),
        github_api_key=github_api_key,
        fetch_repo_data=False,
        fetch_repo_languages=False,
        fetch_repo_readme=True,
        fetch_repo_contributors=False,
        fetch_repo_commits_count=True,
        fetch_repo_files=False,
        existing_github_results=developer_repository.github_result_models,
    )

    if isinstance(result, types.ErrorResult):
        return result

    # Enrich the repository
    return types.DeveloperRepositoryDetails(
        author_developer_link_id=developer_repository.author_developer_link_id,
        developer_account_username=developer_repository.developer_account_username,
        github_result_models=result,
    )


def _replace_enriched_repositories_in_possible_combinations(
    unchecked_possible_combinations: list[
        types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair
    ],
    enriched_repositories: list[types.DeveloperRepositoryDetails | types.ErrorResult],
) -> list[types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair]:
    # Create a lookup of repository_identifier to enriched repository
    enriched_repos_lut: dict[str, types.DeveloperRepositoryDetails] = {}
    enrichment_error_count = 0
    for item in enriched_repositories:
        if isinstance(item, types.DeveloperRepositoryDetails):
            repo_identifier = (
                f"{item.github_result_models.repository_model.owner}/"
                f"{item.github_result_models.repository_model.name}"
            )
            enriched_repos_lut[repo_identifier] = item
        elif isinstance(item, types.ErrorResult):
            enrichment_error_count += 1

    if enrichment_error_count > 0:
        print(f"WARNING: {enrichment_error_count} repository enrichments failed.")

    # Replace developer repositories in unchecked_possible_combinations with enriched ones
    updated_combinations: list[
        types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair
    ] = []
    for item in unchecked_possible_combinations:
        repo_identifier = item.repository_identifier
        if repo_identifier in enriched_repos_lut:
            enriched_repo = enriched_repos_lut[repo_identifier]
            updated_combinations.append(
                types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair(
                    author_developer_link_id=item.author_developer_link_id,
                    article_doi=item.article_doi,
                    repository_identifier=item.repository_identifier,
                    author_article=item.author_article,
                    developer_repository=enriched_repo,
                )
            )

    dropped_count = len(unchecked_possible_combinations) - len(updated_combinations)
    if dropped_count > 0:
        print(
            f"WARNING: {dropped_count} combinations dropped "
            f"due to failed repository enrichment."
        )

    print(f"{len(updated_combinations)} combinations to match.")

    return updated_combinations


def _score_candidates(
    candidates: list[types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair],
    predict_task: Any,
    gpu_workers: int,
) -> list[types.MatchedAuthorArticleAndDeveloperRepositoryPair]:
    """Score the candidates with the ARMM, one task per GPU worker, and keep the matches."""
    prepped: list[
        tuple[
            types.UncheckedPossibleAuthorArticleAndDeveloperRepositoryPair,
            binary_article_repo_em.InferenceReadyArticleRepositoryPair,
        ]
    ] = []
    prep_errors: list[types.ErrorResult] = []
    for candidate in candidates:
        try:
            prepped.append(
                (
                    candidate,
                    entity_matching.to_inference_ready_pair(
                        candidate.author_article.open_alex_results_models,
                        candidate.developer_repository.github_result_models,
                    ),
                )
            )
        except Exception as e:
            prep_errors.append(
                types.ErrorResult(
                    source="snowball-sampling-discovery",
                    step="prep-article-repo-matching",
                    identifier=(
                        f"{candidate.author_developer_link_id}-"
                        f"{candidate.article_doi}-{candidate.repository_identifier}"
                    ),
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
            )
    if prep_errors:
        _summarize_errors(prep_errors, "article-repository matching prep")

    # Only the model inputs go to the GPUs, split so that no worker idles in a last round
    batches = _balanced_lists(prepped, gpu_workers, weight=lambda _: 1)
    prediction_futures = predict_task.map(
        inference_ready_pairs=[[ready_pair for _, ready_pair in batch] for batch in batches],
    )

    matches: list[types.MatchedAuthorArticleAndDeveloperRepositoryPair] = []
    for batch, future in zip(batches, prediction_futures, strict=True):
        predictions = future.result()
        if isinstance(predictions, types.ErrorResult):
            print(f"WARNING: article-repository matching batch failed: {predictions.error}")
            continue
        for (candidate, ready_pair), prediction in zip(batch, predictions, strict=True):
            if prediction.label == "match":
                matches.append(
                    types.MatchedAuthorArticleAndDeveloperRepositoryPair(
                        author_developer_link_id=candidate.author_developer_link_id,
                        article_doi=candidate.article_doi,
                        repository_identifier=candidate.repository_identifier,
                        author_article=candidate.author_article,
                        developer_repository=candidate.developer_repository,
                        matched_details=binary_article_repo_em.MatchedArticleRepository(
                            article_details=ready_pair.article_details,
                            repository_details=ready_pair.repository_details,
                            model_name=prediction.model_name,
                            model_version=prediction.model_version,
                            confidence=prediction.confidence,
                        ),
                    )
                )

    return matches


def _get_unique_and_highest_confidence_prediction_results(
    prediction_results: list[types.MatchedAuthorArticleAndDeveloperRepositoryPair],
) -> list[types.MatchedAuthorArticleAndDeveloperRepositoryPair]:
    # Create LUT of unique key to prediction result, keeping highest confidence
    results_lut: dict[
        tuple[str, str], types.MatchedAuthorArticleAndDeveloperRepositoryPair
    ] = {}
    for result in prediction_results:
        key = (result.article_doi, result.repository_identifier)
        if (
            key not in results_lut
            or result.matched_details.confidence > results_lut[key].matched_details.confidence
        ):
            results_lut[key] = result

    # Convert all results to polars dataframe with
    # article_doi, repository_identifier, confidence
    results_df = pl.DataFrame(
        [
            {
                "article_doi": result.article_doi,
                "repository_identifier": result.repository_identifier,
                "confidence": result.matched_details.confidence,
            }
            for result in prediction_results
        ]
    )

    if len(results_df) == 0:
        return []

    # Sort and get unique
    results_df = (
        results_df.sort("confidence", descending=True)
        .unique(
            "article_doi",
            maintain_order=True,
        )
        .unique(
            "repository_identifier",
            maintain_order=True,
        )
    )

    # Get final unique results by looking up in LUT
    return [
        results_lut[(row["article_doi"], row["repository_identifier"])]
        for row in results_df.iter_rows(named=True)
    ]


def _store_prediction_results(
    prediction_results: list[types.MatchedAuthorArticleAndDeveloperRepositoryPair],
    iteration: int,
) -> None:
    storage_file = DATA_FILES_DIR / "snowball-sampling-discovery-predictions.parquet"

    # Check if exists
    existing_results_df: pl.DataFrame | None
    if storage_file.exists():
        existing_results_df = pl.read_parquet(storage_file)
    else:
        existing_results_df = None

    # Prepare new results for storage
    new_results = pl.DataFrame(
        [
            {
                "article_doi": result.article_doi,
                "repository_identifier": f"https://github.com/{result.repository_identifier}",
                "confidence": result.matched_details.confidence,
                "author_developer_link_id": result.author_developer_link_id,
                "iteration": iteration,
                "model_name": result.matched_details.model_name,
                "model_version": result.matched_details.model_version,
            }
            for result in prediction_results
        ]
    )

    # Combine existing and new results
    if existing_results_df is None:
        combined_results_df = new_results
    else:
        combined_results_df = pl.concat([existing_results_df, new_results])

    # Save to parquet
    combined_results_df.write_parquet(storage_file)


def _update_processed_links_cache(
    iteration: int,
    link_counts: dict[int, int],
) -> None:
    cache_file = (
        DATA_FILES_DIR / f"snowball-sampling-processed-links-iteration-{iteration}.parquet"
    )

    # Check if exists
    if cache_file.exists():
        existing_df = pl.read_parquet(cache_file)
        existing_rows = existing_df.to_dicts()
    else:
        existing_rows = []

    # Prepare new rows
    new_rows = [
        {
            "researcher_developer_account_link_id": link_id,
            "document_repository_links_created": count,
        }
        for link_id, count in link_counts.items()
    ]

    # Combine and save
    combined_rows = existing_rows + new_rows
    combined_df = pl.DataFrame(combined_rows)
    combined_df.write_parquet(cache_file)


def _prep_updated_article_repository_details_for_storage_type(
    matched_pair: types.MatchedAuthorArticleAndDeveloperRepositoryPair,
    iteration: int,
    extended_processing: bool,
) -> types.ExpandedRepositoryDocumentPair:
    is_extended = extended_processing and (
        matched_pair.author_article.is_extended or matched_pair.developer_repository.is_extended
    )
    source = (
        "snowball-sampling-discovery-extended"
        if is_extended
        else f"snowball-sampling-discovery-v{rs_graph_version}"
    )
    open_alex_results = matched_pair.author_article.open_alex_results_models
    if is_extended:
        open_alex_results.dataset_source_model = db_models.DatasetSource(
            name="snowball-sampling-discovery-extended"
        )
    return types.ExpandedRepositoryDocumentPair(
        source=source,
        paper_doi=matched_pair.article_doi,
        paper_extra_data={
            "model_name": matched_pair.matched_details.model_name,
            "model_version": matched_pair.matched_details.model_version,
            "confidence": matched_pair.matched_details.confidence,
        },
        repo_parts=types.RepoParts(
            host=matched_pair.developer_repository.github_result_models.code_host_model.name,
            owner=matched_pair.developer_repository.github_result_models.repository_model.owner,
            name=matched_pair.developer_repository.github_result_models.repository_model.name,
        ),
        open_alex_results=open_alex_results,
        github_results=matched_pair.developer_repository.github_result_models,
        snowball_sampling_discovery_source_author_developer_link_id=(
            matched_pair.author_developer_link_id
        ),
        document_repository_link_metadata=types.DocumentRepositoryLinkMetadata(
            model_name=matched_pair.matched_details.model_name,
            model_version=matched_pair.matched_details.model_version,
            model_confidence=matched_pair.matched_details.confidence,
        ),
        iteration=iteration,
    )


@flow(
    log_prints=True,
)
def _snowball_sampling_discovery_flow(  # noqa: C901
    author_developer_links: list[db_utils.HydratedAuthorDeveloperLink],
    iteration: int,
    article_respository_allowed_datetime_difference_negative_td: timedelta,
    article_respository_allowed_datetime_difference_positive_td: timedelta,
    gpu_workers: int,
    ignore_forks: bool,
    ignorable_doi_spans: list[str],
    database_path: str,
    use_coiled: bool,
    coiled_region: str,
    cycled_github_tokens: GitHubTokensCycler,
    open_alex_tokens: list[str],
    semantic_scholar_api_key: str | None,
    extended_processing: bool = False,
) -> dict[int, int] | None:
    # Workers is the number of github tokens
    n_github_tokens = len(cycled_github_tokens)

    # Get an infinite cycle of open alex tokens
    cycled_open_alex_tokens = itertools.cycle(open_alex_tokens)

    # Get the number of open alex tokens
    n_open_alex_tokens = len(open_alex_tokens)

    # Build each cluster's settings once, so every task on a cluster shares them
    open_alex_cluster_kwargs, github_cluster_kwargs, gpu_cluster_kwargs = _get_cluster_kwargs(
        n_github_tokens, n_open_alex_tokens, gpu_workers, use_coiled, coiled_region
    )

    # Preconstruct all wrapped tasks
    wrapped_get_articles_for_researcher = _wrap_func_with_coiled_prefect_task(
        _get_author_articles_for_researcher,
        coiled_func_name="open_alex_cluster",
        coiled_kwargs=open_alex_cluster_kwargs,
    )
    wrapped_get_repositories_for_developer = _wrap_func_with_coiled_prefect_task(
        _get_developer_repositories_for_developer,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    wrapped_enrich_repository = _wrap_func_with_coiled_prefect_task(
        _enrich_repository_with_data_required_for_matching,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    wrapped_predict_pairs = _wrap_func_with_coiled_prefect_task(
        entity_matching.predict_article_repository_pairs,
        coiled_func_name="gpu_cluster",
        coiled_kwargs=gpu_cluster_kwargs,
        environ=_get_gpu_environ(),
    )
    complete_paper_wrapped_task = _wrap_func_with_coiled_prefect_task(
        _complete_matched_paper,
        coiled_func_name="open_alex_cluster",
        coiled_kwargs=open_alex_cluster_kwargs,
    )
    complete_repository_wrapped_task = _wrap_func_with_coiled_prefect_task(
        _complete_matched_repository,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    look_up_profile_wrapped_task = _wrap_func_with_coiled_prefect_task(
        _look_up_contributor_profile,
        coiled_func_name="github_cluster",
        coiled_kwargs=github_cluster_kwargs,
    )
    match_devs_and_researchers_wrapped_task = _wrap_func_with_coiled_prefect_task(
        entity_matching.match_devs_and_researchers,
        coiled_func_name="gpu_cluster",
        coiled_kwargs=gpu_cluster_kwargs,
        environ=_get_gpu_environ(),
    )

    # Submit both article and repo fetches concurrently
    # (they use independent APIs and clusters)
    print("Getting each author's articles from Open Alex...")
    author_articles = wrapped_get_articles_for_researcher.map(
        author_developer_link_id=[
            link.author_developer_link_id for link in author_developer_links
        ],
        researcher_open_alex_id=[
            link.researcher_open_alex_id for link in author_developer_links
        ],
        open_alex_token=[
            next(cycled_open_alex_tokens) for _ in range(len(author_developer_links))
        ],
        semantic_scholar_api_key=unmapped(semantic_scholar_api_key),
    )

    print("Getting each developer's repositories from GitHub...")
    developer_repositories = wrapped_get_repositories_for_developer.map(
        author_developer_link_id=[
            link.author_developer_link_id for link in author_developer_links
        ],
        developer_account_username=[
            link.developer_account_username for link in author_developer_links
        ],
        github_api_key=[next(cycled_github_tokens) for _ in range(len(author_developer_links))],
    )

    # Now collect results from both (they've been running in parallel)
    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before filtering.")
        return None

    print("Filtering out articles already in the database...")
    flattened_author_articles = _flatten_and_check_articles_in_db(
        all_author_articles_and_errors=[aa.result() for aa in author_articles],
        database_path=database_path,
        ignorable_doi_spans=ignorable_doi_spans,
        extended_processing=extended_processing,
    )

    developer_repository_results = [dr.result() for dr in developer_repositories]
    github.raise_if_rate_limit_abort(developer_repository_results)

    print("Filtering out repositories already in the database...")
    flattened_developer_repositories = _flatten_and_check_repositories_in_db(
        all_developer_repositories_and_errors=developer_repository_results,
        database_path=database_path,
        ignore_forks=ignore_forks,
        extended_processing=extended_processing,
    )

    # Combine back together to possible article-repository pairs
    print("Combining to unchecked but possible article-repository pairs...")
    unchecked_possible_combinations = _combine_to_possible_pairs(
        author_articles=flattened_author_articles,
        developer_repositories=flattened_developer_repositories,
        negative_td=article_respository_allowed_datetime_difference_negative_td,
        positive_td=article_respository_allowed_datetime_difference_positive_td,
    )

    # Get the set of unique repositories for enrichment
    print("Getting unique repositories for enrichment...")
    unique_developer_repositories = _get_unique_repositories(
        unchecked_possible_combinations=unchecked_possible_combinations,
    )

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before enrichment.")
        return None

    # Enrich unique repositories
    print("Enriching unique repositories...")
    enriched_repositories = wrapped_enrich_repository.map(
        developer_repository=unique_developer_repositories,
        github_api_key=[
            next(cycled_github_tokens) for _ in range(len(unique_developer_repositories))
        ],
    )

    enriched_repository_results = [er.result() for er in enriched_repositories]
    github.raise_if_rate_limit_abort(enriched_repository_results)

    # Replace enriched repositories back into possible combinations
    print("Replacing enriched repositories back into possible combinations...")
    possible_combinations_with_enriched_repos = (
        _replace_enriched_repositories_in_possible_combinations(
            unchecked_possible_combinations=unchecked_possible_combinations,
            enriched_repositories=enriched_repository_results,
        )
    )

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before matching.")
        return None

    # Score the candidate pairs and keep the matches
    print("Matching article-repository pairs...")
    prediction_results = _score_candidates(
        candidates=possible_combinations_with_enriched_repos,
        predict_task=wrapped_predict_pairs,
        gpu_workers=gpu_workers,
    )

    # Get unique prediction results
    print("Getting unique and highest confidence prediction results...")
    prediction_results = _get_unique_and_highest_confidence_prediction_results(
        prediction_results=prediction_results,
    )

    if _shutdown_requested.is_set():
        print("Shutdown requested — exiting before extended processing.")
        return None

    # Stage two for matches only; both lookups run in parallel (independent APIs and clusters)
    # Each paper and repository is in at most one match, so their identifiers are unique keys
    source = f"snowball-sampling-discovery-v{rs_graph_version}"
    print("Getting extended article data for predicted pairs...")
    article_futures = complete_paper_wrapped_task.map(
        open_alex_results=[
            pair.author_article.open_alex_results_models for pair in prediction_results
        ],
        stage_two_work=[
            _stage_two_work(pair.author_article.pyalex_work) for pair in prediction_results
        ],
        source=unmapped(source),
        open_alex_token=[next(cycled_open_alex_tokens) for _ in prediction_results],
        semantic_scholar_api_key=unmapped(semantic_scholar_api_key),
    )

    print("Getting extended repository data for predicted pairs...")
    matched_repositories = {
        pair.repository_identifier: pair.developer_repository.github_result_models
        for pair in prediction_results
    }
    repository_futures = complete_repository_wrapped_task.map(
        # The README stays here; stage two does not read it
        github_results=[
            replace(results, repository_readme_model=None)
            for results in matched_repositories.values()
        ],
        source=unmapped(source),
        github_api_key=[next(cycled_github_tokens) for _ in matched_repositories],
    )

    print("Collecting and merging article + repository processing results...")
    completed_articles = _gather_results(
        [pair.repository_identifier for pair in prediction_results],
        article_futures,
        "matched paper lookup",
    )
    completed_repositories = {
        key: replace(
            results, repository_readme_model=matched_repositories[key].repository_readme_model
        )
        for key, results in _gather_results(
            list(matched_repositories), repository_futures, "matched repository lookup"
        ).items()
    }

    # Look up each unique contributor once for the whole batch and fill in their details
    _fill_contributor_profiles(
        completed_repositories,
        look_up_profile_task=look_up_profile_wrapped_task,
        cycled_github_tokens=cycled_github_tokens,
        source=source,
        database_path=database_path,
    )

    # A pair whose paper or repository lookup failed is dropped (the errors are summarized)
    ready_for_storage = []
    for pair in prediction_results:
        article_results = completed_articles.get(pair.repository_identifier)
        repository_results = completed_repositories.get(pair.repository_identifier)
        if article_results is None or repository_results is None:
            continue

        merged_pair = types.MatchedAuthorArticleAndDeveloperRepositoryPair(
            author_developer_link_id=pair.author_developer_link_id,
            article_doi=article_results.document_model.doi,
            repository_identifier=pair.repository_identifier,
            author_article=replace(
                pair.author_article, open_alex_results_models=article_results
            ),
            developer_repository=replace(
                pair.developer_repository, github_result_models=repository_results
            ),
            matched_details=pair.matched_details,
        )
        ready_for_storage.append(
            _prep_updated_article_repository_details_for_storage_type(
                matched_pair=merged_pair,
                iteration=iteration,
                extended_processing=extended_processing,
            )
        )

    # Check for graceful shutdown before entering the critical storage section
    if _shutdown_requested.is_set():
        print("Shutdown requested — skipping storage for this batch.")
        return None

    # Store / extend results
    print("Storing prediction results...")
    _store_prediction_results(
        prediction_results=prediction_results,
        iteration=iteration,
    )

    # Store everything
    print("Storing full details of article-repository pairs...")
    stored_pairs = []
    for rfs in ready_for_storage:
        if isinstance(rfs, types.ErrorResult):
            print(
                f"Error preparing article-repository pair for storage for "
                f"author-developer link ID "
                f"{rfs.source}: {rfs.error}"
            )

        else:
            stored_pair = db_utils.store_full_details(
                pair=rfs,
                database_path=database_path,
            )
            if isinstance(stored_pair, types.ErrorResult):
                print(
                    f"Error storing full details for "
                    f"author-developer link ID "
                    f"{stored_pair.source}: {stored_pair.error}"
                )
            else:
                stored_pairs.append(stored_pair)

    # Match devs and researchers
    print("Matching developers and researchers...")
    dev_researcher_futures = match_devs_and_researchers_wrapped_task.map(
        pairs=_balanced_lists(
            stored_pairs,
            gpu_workers,
            # Combinations scored per pair, which varies from a few to thousands
            weight=lambda pair: (
                len(pair.developer_account_models) * len(pair.researcher_models)
            ),
        ),
    )

    # Store the dev-researcher links
    print("Storing developer-researcher links...")
    gathered_dev_researcher_futures = [
        result for future in dev_researcher_futures for result in future.result()
    ]
    stored_dev_researchers = []
    for drf in gathered_dev_researcher_futures:
        if isinstance(drf, types.ErrorResult):
            print(
                f"Error matching dev-researcher link for author-developer link ID "
                f"{drf.source}: {drf.error}"
            )
        else:
            stored_dev_researcher = db_utils.store_dev_researcher_em_links(
                pair=drf,
                database_path=database_path,
            )
            stored_dev_researchers.append(stored_dev_researcher)

    # Note that we have now processed this author-developer link
    print("Marking snowball source author-developer links as processed...")
    db_utils.update_researcher_developer_account_links_with_new_process_dt(
        link_ids=[adl.author_developer_link_id for adl in author_developer_links],
        database_path=database_path,
    )

    # Count document-repository links created per source author-developer link
    doc_repo_link_counts: dict[int, int] = {
        adl.author_developer_link_id: 0 for adl in author_developer_links
    }
    for sp in stored_pairs:
        source_id = sp.snowball_sampling_discovery_source_author_developer_link_id
        if source_id is not None and source_id in doc_repo_link_counts:
            doc_repo_link_counts[source_id] += 1

    return doc_repo_link_counts


#######################################################################################

ignorable_doi_spans_default = typer.Option(
    default=["zenodo", "figshare"],
    help=(
        "List of DOI spans to ignore when checking if an article is already in the database."
    ),
)


@app.command()
def snowball_sampling_discovery(
    researcher_developer_account_links_parquet_file: str = typer.Argument(
        help=(
            "Path to a parquet file with a 'researcher_developer_account_link_id' "
            "column containing the IDs of ResearcherDeveloperAccountLink records "
            "to process."
        ),
    ),
    database_path: str = typer.Argument(
        help="Path to the SQLite database file to use.",
    ),
    article_repository_allowed_datetime_difference_positive: str = "556 days",
    article_repository_allowed_datetime_difference_negative: str = "73 days",
    author_developer_links_batch_size: int = 24,
    gpu_workers: int = 6,
    ignore_forks: bool = True,
    ignorable_doi_spans: list[str] = ignorable_doi_spans_default,
    use_coiled: bool = False,
    coiled_region: str = "us-west-2",
    github_tokens_file: str = DEFAULT_GITHUB_TOKENS_FILE,
    open_alex_tokens_file: str = DEFAULT_OPEN_ALEX_TOKENS_FILE,
    extended_processing: bool = False,
    shuffle_researcher_developer_links: bool = False,
) -> None:
    """
    Discover new article-repository pairs via snowball sampling.

    Reads a parquet file containing 'researcher_developer_account_link_id' values,
    hydrates them from the database, then looks up each author's articles
    and their repositories, uses our article-repository matching model
    to predict new pairs, and then conducts standard processing.
    """
    # Install graceful shutdown handler
    signal.signal(signal.SIGINT, _handle_sigint)

    # Load environment variables
    load_dotenv()

    # Get open alex tokens
    open_alex_tokens = _load_open_alex_tokens(open_alex_tokens_file)

    # Get semantic scholar API key
    try:
        semantic_scholar_api_key = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    except KeyError as e:
        raise KeyError("Please set the SEMANTIC_SCHOLAR_API_KEY environment variable.") from e

    # Ignore prefect task introspection warnings
    os.environ["PREFECT_TASK_INTROSPECTION_WARN_THRESHOLD"] = "0"

    # Get an infinite cycle of github tokens
    cycled_github_tokens = GitHubTokensCycler(gh_tokens_file=github_tokens_file)

    # Workers is the number of github tokens
    n_github_tokens = len(cycled_github_tokens)

    # Get the number of open alex tokens
    n_open_alex_tokens = len(open_alex_tokens)

    # Parse timedeltas
    article_respository_allowed_datetime_difference_negative_td = (
        parse_timedelta(article_repository_allowed_datetime_difference_negative) * -1
    )
    article_respository_allowed_datetime_difference_positive_td = parse_timedelta(
        article_repository_allowed_datetime_difference_positive
    )

    # Print dataset and coiled status
    print("-" * 80)
    print("Pipeline Options:")
    print(
        f"Researcher Developer Account Links Parquet File: "
        f"{researcher_developer_account_links_parquet_file}"
    )
    print(
        f"Article Repository Allowed Datetime Difference: "
        f"{article_respository_allowed_datetime_difference_negative_td.days} to "
        f"{article_respository_allowed_datetime_difference_positive_td.days}"
    )
    print(f"Database Path: {database_path}")
    print(f"Use Coiled: {use_coiled}")
    print(f"Coiled Region: {coiled_region}")
    print(f"GitHub Token Count: {n_github_tokens}")
    print(f"Open Alex Token Count: {n_open_alex_tokens}")
    print(f"GPU Workers: {gpu_workers}")
    print(f"Extended Processing: {extended_processing}")
    print("-" * 80)

    # Read the parquet file to get the link IDs
    print(
        f"Reading researcher-developer-account link IDs from: "
        f"{researcher_developer_account_links_parquet_file}"
    )
    link_ids_df = pl.read_parquet(researcher_developer_account_links_parquet_file)

    # Shuffle if desired
    if shuffle_researcher_developer_links:
        link_ids_df = link_ids_df.sample(fraction=1.0, shuffle=True)

    link_ids: list[int] = link_ids_df["researcher_developer_account_link_id"].to_list()
    iteration: int = link_ids_df["iteration"][0]
    print(f"Found {len(link_ids)} researcher-developer-account link IDs in parquet file.")
    print(f"Iteration: {iteration}")

    # Hydrate the links from the database
    print("Hydrating researcher-developer-account links from the database...")
    hydrated_author_developer_links = db_utils.get_hydrated_author_developer_links_by_ids(
        link_ids=link_ids,
        database_path=database_path,
    )

    # Check for already-processed links from a prior run of this iteration
    cache_file = (
        DATA_FILES_DIR / f"snowball-sampling-processed-links-iteration-{iteration}.parquet"
    )
    if cache_file.exists():
        already_processed_df = pl.read_parquet(cache_file)
        already_processed_ids: set[int] = set(
            already_processed_df["researcher_developer_account_link_id"].to_list()
        )
        original_count = len(hydrated_author_developer_links)
        hydrated_author_developer_links = [
            link
            for link in hydrated_author_developer_links
            if link.author_developer_link_id not in already_processed_ids
        ]
        skipped_count = original_count - len(hydrated_author_developer_links)
        print(f"Skipped {skipped_count} already-processed links (from cache: {cache_file}).")

    # Iter over author-developer links in batches
    print(f"Processing {len(hydrated_author_developer_links)} author-developer links...")
    add_remainder_batch = (
        1 if len(hydrated_author_developer_links) % author_developer_links_batch_size > 0 else 0
    )
    total_n_batches = (
        len(hydrated_author_developer_links) // author_developer_links_batch_size
        + add_remainder_batch
    )
    # Shut this run's Coiled clusters down however the loop ends
    try:
        # Start all three clusters before batch 0, one after another (coiled runs them in turn)
        if use_coiled and total_n_batches:
            _warm_up_clusters(
                n_github_tokens=n_github_tokens,
                n_open_alex_tokens=n_open_alex_tokens,
                gpu_workers=gpu_workers,
                coiled_region=coiled_region,
            )

        for author_developer_index in tqdm(
            range(
                0,
                len(hydrated_author_developer_links),
                author_developer_links_batch_size,
            ),
            desc="Author-Developer Link Batches",
            total=total_n_batches,
        ):
            author_developer_link_batch = hydrated_author_developer_links[
                author_developer_index : author_developer_index
                + author_developer_links_batch_size
            ]
            batch_link_counts: dict[int, int] | None = {
                link.author_developer_link_id: 0 for link in author_developer_link_batch
            }

            batch_index = author_developer_index // author_developer_links_batch_size

            try:
                # Start the flow, counting this batch's API calls from a clean slate
                api_stats.take()
                batch_link_counts = _snowball_sampling_discovery_flow(
                    author_developer_links=author_developer_link_batch,
                    iteration=iteration,
                    article_respository_allowed_datetime_difference_negative_td=(
                        article_respository_allowed_datetime_difference_negative_td
                    ),
                    article_respository_allowed_datetime_difference_positive_td=(
                        article_respository_allowed_datetime_difference_positive_td
                    ),
                    gpu_workers=gpu_workers,
                    ignore_forks=ignore_forks,
                    ignorable_doi_spans=ignorable_doi_spans,
                    database_path=database_path,
                    use_coiled=use_coiled,
                    coiled_region=coiled_region,
                    cycled_github_tokens=cycled_github_tokens,
                    open_alex_tokens=open_alex_tokens,
                    semantic_scholar_api_key=semantic_scholar_api_key,
                    extended_processing=extended_processing,
                )
                print(f"Batch {batch_index} api stats: {json.dumps(api_stats.take())}")

            except github.GitHubRateLimitAbortError as e:
                # Leave the batch unrecorded so a rerun redoes it, and stop the whole run
                batch_link_counts = None
                print(f"Stopping the run on batch {batch_index}: {e}")
                raise

            except Exception as e:
                print(
                    f"Something went wrong processing author-developer link batch "
                    f"starting at index {author_developer_index}."
                )
                print("Error:", str(e))
                print(traceback.format_exc())

            finally:
                if batch_link_counts is not None:
                    _update_processed_links_cache(
                        iteration=iteration,
                        link_counts=batch_link_counts,
                    )

            time.sleep(1)

            if _shutdown_requested.is_set():
                print("Shutdown requested — exiting after completing current batch.")
                break
    finally:
        _close_coiled_clusters()


###############################################################################


def main() -> None:
    app()


if __name__ == "__main__":
    app()
