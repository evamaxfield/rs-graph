#!/usr/bin/env python

import time
import traceback
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from prefect import task
from prefect.cache_policies import NO_CACHE
from sqlalchemy import event
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped
from sqlmodel import (
    Session,
    SQLModel,
    UniqueConstraint,
    col,
    create_engine,
    or_,
    select,
    update,
)
from tqdm import tqdm

from .. import types
from ..utils.dt_and_td import parse_timedelta
from ..utils.identifier_normalization import normalize_doi
from . import models as db_models

###############################################################################


def _apply_sqlite_pragmas(dbapi_connection: object, _connection_record: object) -> None:
    # Pragmas applied to every new SQLite connection. These benefit both reads and
    # writes: the DB is a very large (tens of GB) file, so we memory-map it and give
    # it a large page cache to keep repeated point lookups (and dirty write pages) in
    # memory rather than re-reading from disk. busy_timeout makes a blocked writer
    # wait rather than immediately erroring with "database is locked" now that one
    # shared, pooled engine interleaves checks (reads) and stores (writes).
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA mmap_size = 30000000000")  # 30 GB
    cursor.execute("PRAGMA cache_size = -1048576")  # ~1 GB page cache (negative = KiB)
    cursor.execute("PRAGMA temp_store = MEMORY")
    cursor.execute("PRAGMA busy_timeout = 30000")  # 30s
    cursor.close()


@lru_cache(maxsize=4)
def get_engine(database_path: str) -> Engine:
    # Resolve to an absolute path so cache keys are stable regardless of
    # whatever relative form a caller passes in.
    db_path = Path(database_path).resolve()

    # check_same_thread=False so the single cached engine's pooled connections
    # can be safely reused across Prefect worker threads (SQLAlchemy serializes
    # access via the connection pool).
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", _apply_sqlite_pragmas)
    return engine


def get_unique_first_model(model: SQLModel, session: Session) -> SQLModel | None:
    # Get model class
    model_cls = model.__class__

    # Get constrained fields
    all_table_contraints = model_cls.__table__.constraints  # type: ignore[attr-defined]
    unique_constraints = [
        constraint
        for constraint in all_table_contraints
        if isinstance(constraint, UniqueConstraint)
    ]

    # Unpack constraints to just a list (converted from set) of all of the field names
    # in each constraint
    required_fields = list(
        {field.name for constraint in unique_constraints for field in constraint.columns}
    )

    # Try and select a matching model
    query = select(model_cls)
    for field in required_fields:
        query = query.where(getattr(model_cls, field) == getattr(model, field))

    # Execute the query
    return session.exec(query).first()


def _get_or_add_and_flush[ModelT: SQLModel](
    model: ModelT,
    session: Session,
) -> ModelT:
    # Try getting matching model
    existing_model = get_unique_first_model(model=model, session=session)

    # If model exists, return it (cast to preserve type)
    if existing_model is not None:
        return existing_model  # type: ignore[return-value]

    # Otherwise, add and flush
    session.add(model)
    session.flush()

    return model


# Columns the database fills in itself, left out of bulk inserts
_DATABASE_FILLED_COLUMNS = {"id", "created_datetime", "updated_datetime"}


def _add_all[ModelT: SQLModel](models: list[ModelT], session: Session, bulk: bool) -> None:
    """Store the rows: one insert that skips existing rows if `bulk`, else a get-or-add each."""
    if not bulk:
        for model in models:
            _get_or_add_and_flush(model=model, session=session)
    elif models:
        session.exec(
            sqlite_insert(type(models[0])).on_conflict_do_nothing(),
            params=[model.model_dump(exclude=_DATABASE_FILLED_COLUMNS) for model in models],
        )


def store_full_details(  # noqa: C901
    pair: types.ExpandedRepositoryDocumentPair,
    database_path: str,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Create a session
    with Session(engine) as session:
        try:
            assert pair.open_alex_results is not None
            assert pair.github_results is not None
            assert pair.repo_parts is not None

            # Dataset source
            pair.open_alex_results.dataset_source_model = _get_or_add_and_flush(
                model=pair.open_alex_results.dataset_source_model, session=session
            )
            assert pair.open_alex_results.dataset_source_model.id is not None

            # Store the primary document source
            if pair.open_alex_results.primary_document_source_model is not None:
                pair.open_alex_results.primary_document_source_model = _get_or_add_and_flush(
                    model=pair.open_alex_results.primary_document_source_model,
                    session=session,
                )
                assert pair.open_alex_results.primary_document_source_model.id is not None

            # Store the primary location
            if pair.open_alex_results.primary_location_model is not None:
                # Update with the document source id
                if pair.open_alex_results.primary_document_source_model is not None:
                    pair.open_alex_results.primary_location_model.source_id = (
                        pair.open_alex_results.primary_document_source_model.id
                    )

                # Add and flush
                pair.open_alex_results.primary_location_model = _get_or_add_and_flush(
                    model=pair.open_alex_results.primary_location_model, session=session
                )
                assert pair.open_alex_results.primary_location_model.id is not None

                # Update the document model with the primary location id
                pair.open_alex_results.document_model.primary_location_id = (
                    pair.open_alex_results.primary_location_model.id
                )

            # Store the best oa source
            if pair.open_alex_results.best_oa_document_source_model is not None:
                pair.open_alex_results.best_oa_document_source_model = _get_or_add_and_flush(
                    model=pair.open_alex_results.best_oa_document_source_model,
                    session=session,
                )
                assert pair.open_alex_results.best_oa_document_source_model.id is not None

            # Store the best oa location
            if pair.open_alex_results.best_oa_location_model is not None:
                # Update with the document source id
                if pair.open_alex_results.best_oa_document_source_model is not None:
                    pair.open_alex_results.best_oa_location_model.source_id = (
                        pair.open_alex_results.best_oa_document_source_model.id
                    )

                # Add and flush
                pair.open_alex_results.best_oa_location_model = _get_or_add_and_flush(
                    model=pair.open_alex_results.best_oa_location_model, session=session
                )
                assert pair.open_alex_results.best_oa_location_model.id is not None

                # Update the document model with the best oa location id
                pair.open_alex_results.document_model.best_open_access_location_id = (
                    pair.open_alex_results.best_oa_location_model.id
                )

            # Document
            pair.open_alex_results.document_model = _get_or_add_and_flush(
                model=pair.open_alex_results.document_model, session=session
            )
            assert pair.open_alex_results.document_model.id is not None

            # Store the abstract
            pair.open_alex_results.document_abstract_model.document_id = (
                pair.open_alex_results.document_model.id
            )
            pair.open_alex_results.document_abstract_model = _get_or_add_and_flush(
                model=pair.open_alex_results.document_abstract_model,
                session=session,
            )

            # Store alternate DOIs
            for alternate_doi in pair.open_alex_results.document_alternate_dois:
                # Create new model
                alternate_doi_model = db_models.DocumentAlternateDOI(
                    document_id=pair.open_alex_results.document_model.id,
                    doi=alternate_doi,
                )

                # Persist
                alternate_doi_model = _get_or_add_and_flush(
                    model=alternate_doi_model,
                    session=session,
                )

            # Topic details
            for topic_detail in pair.open_alex_results.topic_details:
                # Topic model
                topic_detail.topic_model = _get_or_add_and_flush(
                    model=topic_detail.topic_model, session=session
                )
                assert topic_detail.topic_model.id is not None

                # Document topic model
                topic_detail.document_topic_model.document_id = (
                    pair.open_alex_results.document_model.id
                )
                topic_detail.document_topic_model.topic_id = topic_detail.topic_model.id
                topic_detail.document_topic_model = _get_or_add_and_flush(
                    model=topic_detail.document_topic_model, session=session
                )
                assert topic_detail.document_topic_model.id is not None

            # Researcher details
            if pair.open_alex_results.researcher_details is not None:
                for researcher_detail in pair.open_alex_results.researcher_details:
                    # Researcher model
                    researcher_detail.researcher_model = _get_or_add_and_flush(
                        model=researcher_detail.researcher_model, session=session
                    )
                    assert researcher_detail.researcher_model.id is not None

                    # Document contributor model
                    researcher_detail.document_contributor_model.document_id = (
                        pair.open_alex_results.document_model.id
                    )
                    researcher_detail.document_contributor_model.researcher_id = (
                        researcher_detail.researcher_model.id
                    )
                    researcher_detail.document_contributor_model = _get_or_add_and_flush(
                        model=researcher_detail.document_contributor_model, session=session
                    )
                    assert researcher_detail.document_contributor_model.id is not None

                    # Institution models
                    for institution_model in researcher_detail.institution_models:
                        institution_model = _get_or_add_and_flush(
                            model=institution_model, session=session
                        )
                        assert institution_model.id is not None

                        # Create all of the researcher document institution models
                        r_d_i = db_models.DocumentContributorInstitution(
                            document_contributor_id=researcher_detail.document_contributor_model.id,
                            institution_id=institution_model.id,
                        )
                        _get_or_add_and_flush(model=r_d_i, session=session)

            # Funding instance details
            if pair.open_alex_results.funding_instance_details is not None:
                for funding_instance_detail in pair.open_alex_results.funding_instance_details:
                    # Funder model
                    funding_instance_detail.funder_model = _get_or_add_and_flush(
                        model=funding_instance_detail.funder_model, session=session
                    )
                    assert funding_instance_detail.funder_model.id is not None

                    # Funding instance model
                    funding_instance_detail.funding_instance_model.funder_id = (
                        funding_instance_detail.funder_model.id
                    )
                    funding_instance_detail.funding_instance_model = _get_or_add_and_flush(
                        model=funding_instance_detail.funding_instance_model,
                        session=session,
                    )
                    assert funding_instance_detail.funding_instance_model.id is not None

                    # Create the document funding instance models
                    d_f_i = db_models.DocumentFundingInstance(
                        document_id=pair.open_alex_results.document_model.id,
                        funding_instance_id=funding_instance_detail.funding_instance_model.id,
                    )
                    _get_or_add_and_flush(model=d_f_i, session=session)

            # Code host
            pair.github_results.code_host_model = _get_or_add_and_flush(
                model=pair.github_results.code_host_model, session=session
            )
            assert pair.github_results.code_host_model.id is not None

            # Repository
            pair.github_results.repository_model.code_host_id = (
                pair.github_results.code_host_model.id
            )
            unsaved_repository = pair.github_results.repository_model
            pair.github_results.repository_model = _get_or_add_and_flush(
                model=pair.github_results.repository_model, session=session
            )
            assert pair.github_results.repository_model.id is not None

            # A repository made just now has no contributors yet, so they need no lookups
            is_new_repository = pair.github_results.repository_model is unsaved_repository

            # Store the README
            if pair.github_results.repository_readme_model is not None:
                pair.github_results.repository_readme_model.repository_id = (
                    pair.github_results.repository_model.id
                )
                pair.github_results.repository_readme_model = _get_or_add_and_flush(
                    model=pair.github_results.repository_readme_model, session=session
                )

            # Repository languages
            if pair.github_results.repository_language_models is not None:
                for repo_language in pair.github_results.repository_language_models:
                    repo_language.repository_id = pair.github_results.repository_model.id
                _add_all(
                    pair.github_results.repository_language_models,
                    session=session,
                    bulk=True,
                )

            # Store the repository file models
            if pair.github_results.repository_file_models is not None:
                for repo_file in pair.github_results.repository_file_models:
                    repo_file.repository_id = pair.github_results.repository_model.id
                _add_all(
                    pair.github_results.repository_file_models,
                    session=session,
                    bulk=True,
                )

            # Repository contributor details
            if pair.github_results.repository_contributor_details is not None:
                for (
                    repo_contributor_detail
                ) in pair.github_results.repository_contributor_details:
                    # Developer account
                    repo_contributor_detail.developer_account_model.code_host_id = (
                        pair.github_results.code_host_model.id
                    )
                    repo_contributor_detail.developer_account_model = _get_or_add_and_flush(
                        model=repo_contributor_detail.developer_account_model,
                        session=session,
                    )
                    assert repo_contributor_detail.developer_account_model.id is not None

                    # Repository contributor
                    repo_contributor_detail.repository_contributor_model.repository_id = (
                        pair.github_results.repository_model.id
                    )
                    repo_contributor_detail.repository_contributor_model.developer_account_id = repo_contributor_detail.developer_account_model.id  # noqa: E501
                _add_all(
                    [
                        detail.repository_contributor_model
                        for detail in pair.github_results.repository_contributor_details
                    ],
                    session=session,
                    bulk=is_new_repository,
                )

            # Create a connection between the document and the repository
            if pair.document_repository_link_metadata is None:
                d_r = db_models.DocumentRepositoryLink(
                    document_id=pair.open_alex_results.document_model.id,
                    repository_id=pair.github_results.repository_model.id,
                    dataset_source_id=pair.open_alex_results.dataset_source_model.id,
                    iteration=pair.iteration,
                )
                _get_or_add_and_flush(model=d_r, session=session)
            else:
                d_r = db_models.DocumentRepositoryLink(
                    document_id=pair.open_alex_results.document_model.id,
                    repository_id=pair.github_results.repository_model.id,
                    dataset_source_id=pair.open_alex_results.dataset_source_model.id,
                    predictive_model_name=pair.document_repository_link_metadata.model_name,
                    predictive_model_version=pair.document_repository_link_metadata.model_version,
                    predictive_model_confidence=pair.document_repository_link_metadata.model_confidence,
                    iteration=pair.iteration,
                )
                _get_or_add_and_flush(model=d_r, session=session)

            # Get all the info needed to refresh after commit
            dataset_source_id = pair.open_alex_results.dataset_source_model.id
            document_model_id = pair.open_alex_results.document_model.id
            repository_model_id = pair.github_results.repository_model.id
            if pair.github_results.repository_contributor_details is not None:
                developer_account_model_ids = [
                    repo_contributor_detail.developer_account_model.id
                    for repo_contributor_detail in (
                        pair.github_results.repository_contributor_details
                    )
                ]
            else:
                developer_account_model_ids = []
            if pair.open_alex_results.researcher_details is not None:
                researcher_model_ids = [
                    researcher_detail.researcher_model.id
                    for researcher_detail in pair.open_alex_results.researcher_details
                ]
            else:
                researcher_model_ids = []

            session.commit()

            # Get all the models after they have been added
            dataset_source_stmt = select(db_models.DatasetSource).where(
                db_models.DatasetSource.id == dataset_source_id
            )
            dataset_source_model = session.exec(dataset_source_stmt).first()
            assert dataset_source_model is not None
            document_stmt = select(db_models.Document).where(
                db_models.Document.id == document_model_id
            )
            document_model = session.exec(document_stmt).first()
            assert document_model is not None
            repository_stmt = select(db_models.Repository).where(
                db_models.Repository.id == repository_model_id
            )
            repository_model = session.exec(repository_stmt).first()
            assert repository_model is not None
            developer_account_stmt = select(db_models.DeveloperAccount).where(
                db_models.DeveloperAccount.id.in_(developer_account_model_ids)  # type: ignore
            )
            developer_account_models = list(session.exec(developer_account_stmt).all())
            researcher_stmt = select(db_models.Researcher).where(
                db_models.Researcher.id.in_(researcher_model_ids)  # type: ignore
            )
            researcher_models = list(session.exec(researcher_stmt).all())

            # Create the stored pair
            stored_pair = types.StoredRepositoryDocumentPair(
                dataset_source_model=dataset_source_model,
                document_model=document_model,
                repository_model=repository_model,
                developer_account_models=developer_account_models,
                researcher_models=researcher_models,
                snowball_sampling_discovery_source_author_developer_link_id=(
                    pair.snowball_sampling_discovery_source_author_developer_link_id
                ),
            )

            return stored_pair

        except Exception as e:
            session.rollback()
            return types.ErrorResult(
                source=pair.source,
                step="store-full-details",
                identifier=pair.paper_doi,
                error=str(e),
                traceback=traceback.format_exc(),
            )


@task(
    log_prints=True,
    retries=3,
    retry_delay_seconds=3,
    retry_jitter_factor=0.5,
    cache_policy=NO_CACHE,
)
def store_full_details_task(
    pair: types.ExpandedRepositoryDocumentPair | types.ErrorResult,
    database_path: str,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    if isinstance(pair, types.ErrorResult):
        return pair

    # Get start time
    start_time = time.time()

    # Store the full details
    result = store_full_details(pair=pair, database_path=database_path)

    # Get end time and calculate processing time
    end_time = time.time()

    # Add processing time to the pair
    if isinstance(result, types.StoredRepositoryDocumentPair):
        result.snowball_sampling_discovery_source_author_developer_link_id = (
            pair.snowball_sampling_discovery_source_author_developer_link_id
        )
        result.document_repository_link_metadata = pair.document_repository_link_metadata
        result.iteration = pair.iteration
        result.open_alex_processing_time_seconds = pair.open_alex_processing_time_seconds
        result.github_processing_time_seconds = pair.github_processing_time_seconds
        result.store_article_and_repository_time_seconds = end_time - start_time

    return result


def store_dev_researcher_em_links(
    pair: types.StoredRepositoryDocumentPair,
    database_path: str,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Create a session
    with Session(engine) as session:
        try:
            assert pair.researcher_developer_links is not None

            # Iter over each linked dev researcher link and add to the database
            link_ids: list[int] = []
            for linked_dev_researcher_pair in pair.researcher_developer_links:
                stored_link = _get_or_add_and_flush(
                    model=linked_dev_researcher_pair, session=session
                )
                assert stored_link.id is not None
                link_ids.append(stored_link.id)

            # Commit
            session.commit()

            # Get all the models after they have been added
            linked_dev_researcher_stmt = select(db_models.ResearcherDeveloperAccountLink).where(
                db_models.ResearcherDeveloperAccountLink.id.in_(link_ids)  # type: ignore
            )
            linked_dev_researcher_models = list(session.exec(linked_dev_researcher_stmt).all())

            # Attach to model
            pair.researcher_developer_links = linked_dev_researcher_models

            return pair

        except Exception as e:
            session.rollback()
            return types.ErrorResult(
                source=pair.dataset_source_model.name,
                step="store-dev-research-em-links",
                identifier=pair.document_model.doi,
                error=str(e),
                traceback=traceback.format_exc(),
            )


@task(
    log_prints=True,
    retries=3,
    retry_delay_seconds=3,
    retry_jitter_factor=0.5,
    cache_policy=NO_CACHE,
)
def store_dev_researcher_em_links_task(
    pair: types.StoredRepositoryDocumentPair | types.ErrorResult,
    database_path: str,
) -> types.StoredRepositoryDocumentPair | types.ErrorResult:
    if isinstance(pair, types.ErrorResult):
        return pair

    # Get start time
    start_time = time.perf_counter()

    # Store the developer-researcher links
    pair = store_dev_researcher_em_links(
        pair=pair,
        database_path=database_path,
    )

    # Get end time
    end_time = time.perf_counter()

    # Attach processing time
    if isinstance(pair, types.StoredRepositoryDocumentPair):
        pair.store_author_developer_links_time_seconds = end_time - start_time

    return pair


_EXTENDED_CONFIDENCE_THRESHOLD = 0.9994


LinkQuality = Literal["not_in_db", "has_good_link", "has_only_poor_links"]


def _link_qualities(
    session: Session,
    id_column: Mapped[int],
    ids: list[int],
) -> dict[int, LinkQuality]:
    """Rate each stored document or repository by its links; any good or unscored link wins."""
    qualities: dict[int, LinkQuality] = dict.fromkeys(ids, "has_only_poor_links")
    for chunk in _chunked(ids):
        links_stmt = select(
            id_column, db_models.DocumentRepositoryLink.predictive_model_confidence
        ).where(id_column.in_(chunk))
        for stored_id, confidence in session.exec(links_stmt):
            if confidence is None or confidence >= _EXTENDED_CONFIDENCE_THRESHOLD:
                qualities[stored_id] = "has_good_link"

    return qualities


def check_article_links_quality_in_db(
    articles: list[tuple[str, str]],
    database_path: str,
) -> list[LinkQuality]:
    """Rate many (DOI, title) articles at once: by DOI, then alternate DOI, then exact title."""
    engine = get_engine(database_path=database_path)
    with Session(engine) as session:
        documents = _find_stored_documents(
            session,
            {str(index): [normalize_doi(doi)] for index, (doi, _) in enumerate(articles)},
        )

        # Only an article with no DOI or alternate DOI match falls back to its exact title
        titles = sorted(
            {
                title.strip()
                for index, (_, title) in enumerate(articles)
                if str(index) not in documents and title is not None
            }
        )
        documents_by_title: dict[str, db_models.Document] = {}
        for chunk in _chunked(titles):
            title_stmt = select(db_models.Document).where(
                col(db_models.Document.title).in_(chunk)
            )
            for document in session.exec(title_stmt):
                documents_by_title.setdefault(document.title, document)

        document_ids: list[int | None] = []
        for index, (_, title) in enumerate(articles):
            document = documents.get(str(index))
            if document is None and title is not None:
                document = documents_by_title.get(title.strip())
            document_ids.append(document.id if document is not None else None)

        qualities = _link_qualities(
            session,
            col(db_models.DocumentRepositoryLink.document_id),
            sorted({document_id for document_id in document_ids if document_id is not None}),
        )

    return [
        "not_in_db" if document_id is None else qualities[document_id]
        for document_id in document_ids
    ]


def check_repository_links_quality_in_db(
    repositories: list[tuple[str, str, str]],
    database_path: str,
) -> list[LinkQuality]:
    """Rate many (code host, owner, name) repositories at once by their stored links."""
    engine = get_engine(database_path=database_path)
    keys = [
        (code_host.lower().strip(), owner.lower().strip(), name.lower().strip())
        for code_host, owner, name in repositories
    ]
    with Session(engine) as session:
        code_host_stmt = select(db_models.CodeHost).where(
            col(db_models.CodeHost.name).in_(sorted({key[0] for key in keys}))
        )
        code_host_ids = {host.name: host.id for host in session.exec(code_host_stmt)}

        # The owner query can return an owner's other repositories, so keep the wanted ones
        wanted = set(keys)
        repository_ids: dict[tuple[str, str, str], int] = {}
        for code_host, code_host_id in code_host_ids.items():
            owners = sorted({key[1] for key in keys if key[0] == code_host})
            for chunk in _chunked(owners):
                repository_stmt = select(db_models.Repository).where(
                    db_models.Repository.code_host_id == code_host_id,
                    col(db_models.Repository.owner).in_(chunk),
                )
                for repository in session.exec(repository_stmt):
                    key = (code_host, repository.owner, repository.name)
                    if key in wanted and repository.id is not None:
                        repository_ids[key] = repository.id

        qualities = _link_qualities(
            session,
            col(db_models.DocumentRepositoryLink.repository_id),
            sorted(set(repository_ids.values())),
        )

    return [
        qualities[repository_ids[key]] if key in repository_ids else "not_in_db" for key in keys
    ]


def _all_dois_of_pair(pair: types.ExpandedRepositoryDocumentPair) -> list[str]:
    """Return every normalized DOI the pair is known by: given, alternate and resolved ones."""
    dois = [pair.paper_doi, *(pair.paper_alternate_dois or [])]
    if pair.open_alex_results is not None:
        dois.append(pair.open_alex_results.document_model.doi)
        dois.extend(pair.open_alex_results.document_alternate_dois)

    # Deduplicate, keeping order
    return list(dict.fromkeys(normalize_doi(doi) for doi in dois))


def check_pair_exists(
    pair: types.ExpandedRepositoryDocumentPair,
    database_path: str,
) -> bool:
    """
    Check whether the database already links the pair's document and repository.

    The document may be stored under any of the pair's DOIs, as its primary or an alternate DOI.
    """
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Check we have already processed to repo parts
    assert pair.repo_parts is not None
    dois = _all_dois_of_pair(pair)

    # The Repository model lowercases owner and name on creation, so match that here
    repo_owner = pair.repo_parts.owner.lower()
    repo_name = pair.repo_parts.name.lower()

    # Create a session
    with Session(engine) as session:
        # Code Host
        code_host_stmt = select(db_models.CodeHost).where(
            db_models.CodeHost.name == pair.repo_parts.host
        )
        code_host_model = session.exec(code_host_stmt).first()

        # Fast fail
        if code_host_model is None:
            return False

        # Repository
        repository_stmt = select(db_models.Repository).where(
            db_models.Repository.code_host_id == code_host_model.id,
            db_models.Repository.owner == repo_owner,
            db_models.Repository.name == repo_name,
        )
        repository_model = session.exec(repository_stmt).first()

        # Fast fail
        if repository_model is None:
            return False

        # Link to a document known under any of the DOIs (primary or alternate)
        document_ids_by_primary_doi = select(db_models.Document.id).where(
            col(db_models.Document.doi).in_(dois)
        )
        document_ids_by_alternate_doi = select(
            db_models.DocumentAlternateDOI.document_id
        ).where(col(db_models.DocumentAlternateDOI.doi).in_(dois))
        link_stmt = select(db_models.DocumentRepositoryLink).where(
            db_models.DocumentRepositoryLink.repository_id == repository_model.id,
            or_(
                col(db_models.DocumentRepositoryLink.document_id).in_(
                    document_ids_by_primary_doi
                ),
                col(db_models.DocumentRepositoryLink.document_id).in_(
                    document_ids_by_alternate_doi
                ),
            ),
        )
        link_model = session.exec(link_stmt).first()

        # Final check
        return link_model is not None


def filter_stored_pairs(
    pairs: list[types.ExpandedRepositoryDocumentPair],
    database_path: str,
) -> list[types.ExpandedRepositoryDocumentPair]:
    # For each pair, check if it exists in the database
    unprocessed_pairs = [
        pair
        for pair in tqdm(
            pairs,
            desc="Filtering already stored pairs",
        )
        if not check_pair_exists(pair=pair, database_path=database_path)
    ]

    # Log remaining pairs and filtered out pairs
    print(f"Filtered out pairs: {len(pairs) - len(unprocessed_pairs)}")
    print(f"Remaining pairs: {len(unprocessed_pairs)}")

    return unprocessed_pairs


@dataclass
class HydratedAuthorDeveloperLink:
    author_developer_link_id: int
    researcher_open_alex_id: str
    developer_account_username: str
    last_snowball_processed_datetime: datetime | None


def get_hydrated_author_developer_links(
    database_path: str,
    filter_datetime_difference: str | None = None,
    filter_confidence_threshold: float = 0.97,
    n: int | None = None,
) -> list[HydratedAuthorDeveloperLink]:
    """
    Get all researcher-developer account links with full model details.

    Parameters
    ----------
    database_path: str
        Path to the SQLite database file to use.
    filter_datetime_difference: str | None
        Optional time string (e.g. "365 days") to filter
        links that haven't been processed in this timeframe
    filter_confidence_threshold: float
        Confidence threshold to filter links (default 0.97)
    n: int | None
        Optional limit on the number of links to return
    """
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Create a session
    with Session(engine) as session:
        # Get all the researcher-developer account links with joins
        stmt = (
            select(
                db_models.ResearcherDeveloperAccountLink,
                db_models.Researcher,
                db_models.DeveloperAccount,
            )
            .join(db_models.Researcher)
            .join(db_models.DeveloperAccount)
        )

        # Apply datetime filtering if specified
        if filter_datetime_difference is not None:
            cutoff_datetime = datetime.now() - parse_timedelta(filter_datetime_difference)
            stmt = stmt.where(
                or_(
                    col(
                        db_models.ResearcherDeveloperAccountLink.last_snowball_processed_datetime
                    ).is_(None),
                    (
                        col(
                            db_models.ResearcherDeveloperAccountLink.last_snowball_processed_datetime
                        )
                        < cutoff_datetime
                    ),
                ),
                (
                    col(db_models.ResearcherDeveloperAccountLink.predictive_model_confidence)
                    >= filter_confidence_threshold
                ),
            )

        # Limit results if specified
        if n is not None:
            stmt = stmt.limit(n)

        # Execute the query
        results = session.exec(stmt).all()

        # Convert to hydrated objects
        hydrated_links = []
        for link, researcher, developer_account in results:
            assert link.id is not None
            hydrated_links.append(
                HydratedAuthorDeveloperLink(
                    author_developer_link_id=link.id,
                    researcher_open_alex_id=researcher.open_alex_id,
                    developer_account_username=developer_account.username,
                    last_snowball_processed_datetime=link.last_snowball_processed_datetime,
                )
            )

        return hydrated_links


def get_hydrated_author_developer_links_by_ids(
    link_ids: list[int],
    database_path: str,
) -> list[HydratedAuthorDeveloperLink]:
    """
    Get researcher-developer account links for specific link IDs.

    Parameters
    ----------
    link_ids: list[int]
        The IDs of ResearcherDeveloperAccountLink records to look up.
    database_path: str
        Path to the SQLite database file to use.

    Returns
    -------
    list[HydratedAuthorDeveloperLink]
        The hydrated links for the given IDs.

    Raises
    ------
    ValueError
        If any of the requested link IDs are not found in the database.
    """
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Create a session
    with Session(engine) as session:
        # Query for the specific link IDs with joins
        stmt = (
            select(
                db_models.ResearcherDeveloperAccountLink,
                db_models.Researcher,
                db_models.DeveloperAccount,
            )
            .join(db_models.Researcher)
            .join(db_models.DeveloperAccount)
            .where(col(db_models.ResearcherDeveloperAccountLink.id).in_(link_ids))
        )

        # Execute the query
        results = session.exec(stmt).all()

        # Convert to hydrated objects
        hydrated_links = []
        for link, researcher, developer_account in results:
            assert link.id is not None
            hydrated_links.append(
                HydratedAuthorDeveloperLink(
                    author_developer_link_id=link.id,
                    researcher_open_alex_id=researcher.open_alex_id,
                    developer_account_username=developer_account.username,
                    last_snowball_processed_datetime=link.last_snowball_processed_datetime,
                )
            )

        # Validate that all requested IDs were found
        found_ids = {link.author_developer_link_id for link in hydrated_links}
        missing_ids = set(link_ids) - found_ids
        if missing_ids:
            raise ValueError(
                f"The following link IDs were not found in the database: {missing_ids}"
            )

        return hydrated_links


def check_article_in_db(
    article_doi: str,
    article_title: str,
    database_path: str,
) -> bool:
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Normalize DOI variants (e.g., https://doi.org/...) and lowercase
    article_doi = normalize_doi(article_doi)

    # Create a session
    document_found = False
    with Session(engine) as session:
        # Document
        document_stmt = select(db_models.Document).where(db_models.Document.doi == article_doi)
        document_model = session.exec(document_stmt).first()

        # Check for document alternate doi
        if document_model is None:
            document_stmt = select(db_models.DocumentAlternateDOI).where(
                db_models.DocumentAlternateDOI.doi == article_doi
            )
            document_alternate_doi_model = session.exec(document_stmt).first()

            # True if we found a match via alternate doi
            # False if we didn't
            document_found = document_alternate_doi_model is not None

        # Now try and match on title if we still don't have a document model
        if not document_found and article_title is not None:
            document_stmt = select(db_models.Document).where(
                db_models.Document.title == article_title.strip()
            )
            document_model = session.exec(document_stmt).first()

            # True if we found a match via title
            # False if we didn't
            document_found = document_model is not None

    return document_found


def check_repository_in_db(
    code_host: str,
    repo_owner: str,
    repo_name: str,
    database_path: str,
) -> bool:
    # Get the engine
    engine = get_engine(database_path=database_path)

    # Lowercase and strip all inputs
    code_host = code_host.lower().strip()
    repo_owner = repo_owner.lower().strip()
    repo_name = repo_name.lower().strip()

    # Create a session
    repository_found = False
    with Session(engine) as session:
        # Code Host (assume GitHub for now)
        code_host_stmt = select(db_models.CodeHost).where(db_models.CodeHost.name == code_host)
        code_host_model = session.exec(code_host_stmt).first()

        if code_host_model is not None:
            # Repository
            repository_stmt = select(db_models.Repository).where(
                db_models.Repository.code_host_id == code_host_model.id,
                db_models.Repository.owner == repo_owner,
                db_models.Repository.name == repo_name,
            )
            repository_model = session.exec(repository_stmt).first()

            # True if we found a match
            # False if we didn't
            repository_found = repository_model is not None

    return repository_found


def get_stored_developer_profiles(
    code_host: str,
    usernames: list[str],
    database_path: str,
) -> dict[str, tuple[str | None, str | None]]:
    """Return (name, email) by lowercased username for the developer accounts already stored."""
    engine = get_engine(database_path=database_path)
    profiles: dict[str, tuple[str | None, str | None]] = {}
    with Session(engine) as session:
        code_host_stmt = select(db_models.CodeHost).where(
            db_models.CodeHost.name == code_host.lower().strip()
        )
        code_host_model = session.exec(code_host_stmt).first()
        if code_host_model is None:
            return profiles

        # Query in chunks to stay under SQLite's limit on query variables
        lowered = [username.lower().strip() for username in usernames]
        for start in range(0, len(lowered), 500):
            account_stmt = select(db_models.DeveloperAccount).where(
                db_models.DeveloperAccount.code_host_id == code_host_model.id,
                col(db_models.DeveloperAccount.username).in_(lowered[start : start + 500]),
            )
            for account in session.exec(account_stmt):
                profiles[account.username] = (account.name, account.email)

    return profiles


def _unsaved_copy[ModelT: SQLModel](model: ModelT) -> ModelT:
    """Return a new model with the same values but no id, timestamps or foreign keys.

    `store_full_details` fills in the foreign keys and then finds the stored row by its unique
    columns, so the copy is only used if the row is somehow missing.
    """
    data = model.model_dump(exclude={"id", "created_datetime", "updated_datetime"})
    for foreign_key in (
        "code_host_id",
        "repository_id",
        "developer_account_id",
        "source_id",
        "primary_location_id",
        "best_open_access_location_id",
        "document_id",
        "researcher_id",
        "topic_id",
        "funder_id",
        "document_contributor_id",
        "institution_id",
    ):
        if foreign_key in data:
            data[foreign_key] = None

    return type(model)(**data)


def get_stored_repositories(
    code_host: str,
    repositories: list[types.RepoParts],
    database_path: str,
) -> dict[str, types.GitHubResultModels]:
    """
    Rebuild the GitHub results of the repositories already stored, by lowercased `owner/name`.

    The models are new and unsaved, so `store_full_details` finds the stored rows as it does
    for fresh API results. A part the database lacks (no README, languages or contributors) is
    None, the same as when the API call for it was never made. The files are left out: they are
    already stored and nothing reads them before storage.
    """
    engine = get_engine(database_path=database_path)
    results: dict[str, types.GitHubResultModels] = {}
    wanted = {f"{repo.owner}/{repo.name}".lower() for repo in repositories}
    owners = sorted({repo.owner.lower() for repo in repositories})
    with Session(engine) as session:
        code_host_stmt = select(db_models.CodeHost).where(
            db_models.CodeHost.name == code_host.lower().strip()
        )
        code_host_model = session.exec(code_host_stmt).first()
        if code_host_model is None:
            return results

        # Query in chunks to stay under SQLite's limit on query variables
        stored: list[db_models.Repository] = []
        for start in range(0, len(owners), 500):
            repository_stmt = select(db_models.Repository).where(
                db_models.Repository.code_host_id == code_host_model.id,
                col(db_models.Repository.owner).in_(owners[start : start + 500]),
            )
            # The owner query can return an owner's other repositories, so keep the wanted ones
            stored.extend(
                repository
                for repository in session.exec(repository_stmt)
                if f"{repository.owner}/{repository.name}" in wanted
            )

        stored_by_id = {repository.id: repository for repository in stored}
        readmes: dict[int, db_models.RepositoryReadme] = {}
        languages: dict[int, list[db_models.RepositoryLanguage]] = {}
        contributors: dict[int, list[types.RepositoryContributorDetails]] = {}
        repository_ids = [repository_id for repository_id in stored_by_id if repository_id]
        for start in range(0, len(repository_ids), 500):
            ids = repository_ids[start : start + 500]
            for readme in session.exec(
                select(db_models.RepositoryReadme).where(
                    col(db_models.RepositoryReadme.repository_id).in_(ids)
                )
            ):
                assert readme.repository_id is not None
                readmes[readme.repository_id] = readme
            for language in session.exec(
                select(db_models.RepositoryLanguage).where(
                    col(db_models.RepositoryLanguage.repository_id).in_(ids)
                )
            ):
                assert language.repository_id is not None
                languages.setdefault(language.repository_id, []).append(language)
            contributor_stmt = select(
                db_models.RepositoryContributor, db_models.DeveloperAccount
            ).where(
                col(db_models.RepositoryContributor.repository_id).in_(ids),
                db_models.DeveloperAccount.id
                == db_models.RepositoryContributor.developer_account_id,
            )
            for contributor, account in session.exec(contributor_stmt):
                assert contributor.repository_id is not None
                contributors.setdefault(contributor.repository_id, []).append(
                    types.RepositoryContributorDetails(
                        developer_account_model=_unsaved_copy(account),
                        repository_contributor_model=_unsaved_copy(contributor),
                    )
                )

        for repository_id, repository in stored_by_id.items():
            assert repository_id is not None
            readme = readmes.get(repository_id)
            results[f"{repository.owner}/{repository.name}"] = types.GitHubResultModels(
                code_host_model=db_models.CodeHost(name=code_host_model.name),
                repository_model=_unsaved_copy(repository),
                repository_readme_model=_unsaved_copy(readme) if readme else None,
                repository_language_models=[
                    _unsaved_copy(language) for language in languages.get(repository_id, [])
                ]
                or None,
                repository_contributor_details=contributors.get(repository_id) or None,
                repository_file_models=None,
            )

    return results


_STORED_ID_CHUNK_SIZE = 500


def _chunked[T](values: list[T], size: int = _STORED_ID_CHUNK_SIZE) -> Iterator[list[T]]:
    """Yield the values in chunks, to stay under SQLite's limit on query parameters."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _find_stored_documents(
    session: Session,
    normalized: dict[str, list[str]],
) -> dict[str, db_models.Document]:
    """Find the stored document of each paper key, by primary or alternate DOI."""
    all_dois = sorted({doi for dois in normalized.values() for doi in dois})
    documents_by_doi: dict[str, db_models.Document] = {}
    for chunk in _chunked(all_dois):
        for document in session.exec(
            select(db_models.Document).where(col(db_models.Document.doi).in_(chunk))
        ):
            documents_by_doi[document.doi] = document
        alternate_stmt = select(db_models.DocumentAlternateDOI, db_models.Document).where(
            col(db_models.DocumentAlternateDOI.doi).in_(chunk),
            db_models.Document.id == db_models.DocumentAlternateDOI.document_id,
        )
        for alternate, document in session.exec(alternate_stmt):
            documents_by_doi.setdefault(alternate.doi, document)

    # Resolved DOI first, so a paper maps to the document of its published version
    found: dict[str, db_models.Document] = {}
    for key, dois in normalized.items():
        for doi in dois:
            if doi in documents_by_doi:
                found[key] = documents_by_doi[doi]
                break
    return found


def _read_stored_abstracts(
    session: Session,
    document_ids: list[int],
) -> dict[int, db_models.DocumentAbstract]:
    """Read the stored abstract of each document."""
    abstracts: dict[int, db_models.DocumentAbstract] = {}
    for ids in _chunked(document_ids):
        for abstract in session.exec(
            select(db_models.DocumentAbstract).where(
                col(db_models.DocumentAbstract.document_id).in_(ids)
            )
        ):
            assert abstract.document_id is not None
            abstracts[abstract.document_id] = abstract
    return abstracts


def _read_stored_alternate_dois(
    session: Session,
    document_ids: list[int],
) -> dict[int, list[str]]:
    """Read the stored alternate DOIs of each document."""
    alternate_dois: dict[int, list[str]] = {}
    for ids in _chunked(document_ids):
        for alternate in session.exec(
            select(db_models.DocumentAlternateDOI).where(
                col(db_models.DocumentAlternateDOI.document_id).in_(ids)
            )
        ):
            alternate_dois.setdefault(alternate.document_id, []).append(alternate.doi)
    return alternate_dois


def _read_stored_topics(
    session: Session,
    document_ids: list[int],
) -> dict[int, list[types.TopicDetails]]:
    """Read the stored topics of each document."""
    topics: dict[int, list[types.TopicDetails]] = {}
    for ids in _chunked(document_ids):
        topic_stmt = select(db_models.DocumentTopic, db_models.Topic).where(
            col(db_models.DocumentTopic.document_id).in_(ids),
            db_models.Topic.id == db_models.DocumentTopic.topic_id,
        )
        for document_topic, topic in session.exec(topic_stmt):
            assert document_topic.document_id is not None
            topics.setdefault(document_topic.document_id, []).append(
                types.TopicDetails(
                    topic_model=_unsaved_copy(topic),
                    document_topic_model=_unsaved_copy(document_topic),
                )
            )
    return topics


def _read_stored_researchers(
    session: Session,
    document_ids: list[int],
) -> dict[int, list[types.ResearcherDetails]]:
    """Read the stored authors of each document, with their institutions."""
    researchers: dict[int, list[types.ResearcherDetails]] = {}
    for ids in _chunked(document_ids):
        contributor_stmt = select(db_models.DocumentContributor, db_models.Researcher).where(
            col(db_models.DocumentContributor.document_id).in_(ids),
            db_models.Researcher.id == db_models.DocumentContributor.researcher_id,
        )
        for contributor, researcher in session.exec(contributor_stmt):
            assert contributor.document_id is not None and contributor.id is not None
            institution_stmt = select(db_models.Institution).where(
                db_models.Institution.id
                == db_models.DocumentContributorInstitution.institution_id,
                db_models.DocumentContributorInstitution.document_contributor_id
                == contributor.id,
            )
            researchers.setdefault(contributor.document_id, []).append(
                types.ResearcherDetails(
                    researcher_model=_unsaved_copy(researcher),
                    document_contributor_model=_unsaved_copy(contributor),
                    institution_models=[
                        _unsaved_copy(institution)
                        for institution in session.exec(institution_stmt)
                    ],
                )
            )
    return researchers


def _read_stored_funding(
    session: Session,
    document_ids: list[int],
) -> dict[int, list[types.FundingInstanceDetails]]:
    """Read the stored funding of each document, with the funders."""
    funding: dict[int, list[types.FundingInstanceDetails]] = {}
    for ids in _chunked(document_ids):
        funding_stmt = select(
            db_models.DocumentFundingInstance,
            db_models.FundingInstance,
            db_models.Funder,
        ).where(
            col(db_models.DocumentFundingInstance.document_id).in_(ids),
            db_models.FundingInstance.id
            == db_models.DocumentFundingInstance.funding_instance_id,
            db_models.Funder.id == db_models.FundingInstance.funder_id,
        )
        for document_funding, funding_instance, funder in session.exec(funding_stmt):
            funding.setdefault(document_funding.document_id, []).append(
                types.FundingInstanceDetails(
                    funder_model=_unsaved_copy(funder),
                    funding_instance_model=_unsaved_copy(funding_instance),
                )
            )
    return funding


def _read_stored_locations(
    session: Session,
    documents: Iterable[db_models.Document],
) -> dict[int, tuple[db_models.Location, db_models.Source | None]]:
    """Read the primary and best open access locations of the documents, with their sources."""
    location_ids = {
        location_id
        for document in documents
        for location_id in (
            document.primary_location_id,
            document.best_open_access_location_id,
        )
        if location_id is not None
    }
    locations: dict[int, tuple[db_models.Location, db_models.Source | None]] = {}
    for location_id in location_ids:
        location = session.get(db_models.Location, location_id)
        if location is not None:
            source_model = (
                session.get(db_models.Source, location.source_id)
                if location.source_id is not None
                else None
            )
            locations[location_id] = (location, source_model)
    return locations


def get_stored_papers(
    dois_by_paper: dict[str, list[str]],
    source: str,
    database_path: str,
) -> dict[str, types.OpenAlexResultModels]:
    """
    Rebuild the OpenAlex results of the papers already stored, by the key given in the input.

    Each paper is given with every DOI it is known by, resolved DOI first; the stored document
    is the first one found under any of them, as its primary or an alternate DOI. The models are
    new and unsaved, so `store_full_details` finds the stored rows as it does for fresh API
    results. A part the database lacks is empty, the same as when the API call was never made.
    The dataset source is the one given, not the one the document was first stored under.
    """
    engine = get_engine(database_path=database_path)
    results: dict[str, types.OpenAlexResultModels] = {}
    normalized = {
        key: list(dict.fromkeys(normalize_doi(doi) for doi in dois))
        for key, dois in dois_by_paper.items()
    }
    with Session(engine) as session:
        found = _find_stored_documents(session, normalized)
        document_ids = sorted({document.id for document in found.values() if document.id})

        # Everything hanging off the documents, one reader per table
        abstracts = _read_stored_abstracts(session, document_ids)
        alternate_dois = _read_stored_alternate_dois(session, document_ids)
        topics = _read_stored_topics(session, document_ids)
        researchers = _read_stored_researchers(session, document_ids)
        funding = _read_stored_funding(session, document_ids)
        locations = _read_stored_locations(session, found.values())

        for key, document in found.items():
            assert document.id is not None
            primary = locations.get(document.primary_location_id or -1)
            best_oa = locations.get(document.best_open_access_location_id or -1)
            abstract = abstracts.get(document.id)
            results[key] = types.OpenAlexResultModels(
                dataset_source_model=db_models.DatasetSource(name=source),
                primary_document_source_model=(
                    _unsaved_copy(primary[1]) if primary and primary[1] else None
                ),
                primary_location_model=_unsaved_copy(primary[0]) if primary else None,
                best_oa_document_source_model=(
                    _unsaved_copy(best_oa[1]) if best_oa and best_oa[1] else None
                ),
                best_oa_location_model=_unsaved_copy(best_oa[0]) if best_oa else None,
                document_model=_unsaved_copy(document),
                document_abstract_model=(
                    _unsaved_copy(abstract)
                    if abstract
                    else db_models.DocumentAbstract(document_id=None, content=None)
                ),
                # The other DOIs this paper is known by are added, so later runs find it by them
                document_alternate_dois=[
                    doi
                    for doi in dict.fromkeys(
                        [*alternate_dois.get(document.id, []), *normalized[key]]
                    )
                    if doi != document.doi
                ],
                topic_details=topics.get(document.id, []),
                researcher_details=researchers.get(document.id, []),
                funding_instance_details=funding.get(document.id, []),
            )

    return results


def update_researcher_developer_account_links_with_new_process_dt(
    link_ids: list[int],
    database_path: str,
) -> types.ErrorResult | None:
    """Mark many researcher-developer account links as snowball processed in one go."""
    engine = get_engine(database_path=database_path)
    with Session(engine) as session:
        try:
            for chunk in _chunked(link_ids):
                session.exec(
                    update(db_models.ResearcherDeveloperAccountLink)
                    .where(col(db_models.ResearcherDeveloperAccountLink.id).in_(chunk))
                    .values(last_snowball_processed_datetime=datetime.now())
                )
            session.commit()
            return None

        except Exception as e:
            session.rollback()
            return types.ErrorResult(
                source="snowball-sampling-discovery",
                step="update-researcher-dev-account-link-process-dt",
                identifier=f"researcher-dev-account-link-ids-{link_ids}",
                error=str(e),
                traceback=traceback.format_exc(),
            )
