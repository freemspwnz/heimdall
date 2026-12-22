from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from heimdall.application.exceptions import KnowledgeUnavailable
from heimdall.infrastructure.celery.tasks import ingest_knowledge
from tests.support import RecordingLogger


@asynccontextmanager
async def _fake_store(*_args: object, **_kwargs: object) -> AsyncIterator[MagicMock]:
    yield MagicMock()


@asynccontextmanager
async def _fake_session(*_args: object, **_kwargs: object) -> AsyncIterator[MagicMock]:
    yield MagicMock()


@pytest.mark.asyncio
async def test_ingest_task_logs_start_and_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = RecordingLogger()
    ingest_knowledge._logger = logger
    ingest_knowledge._settings = MagicMock(
        knowledge_dir="/tmp/knowledge",
        postgres_dsn="postgresql://x",
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.build_tcp_session",
        _fake_session,
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.AiohttpClient",
        lambda *_args, **_kwargs: MagicMock(),
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.build_embeddings",
        lambda *_args, **_kwargs: MagicMock(),
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.open_pgvectorstore",
        _fake_store,
    )

    class _Ingest:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def __call__(self) -> int:
            return 12

    monkeypatch.setattr("heimdall.infrastructure.celery.tasks.Ingest", _Ingest)
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.MarkdownSplitter",
        MagicMock,
    )

    count = await ingest_knowledge._run()
    assert count == 12
    assert any("ingest task start" in line for line in logger.lines)
    assert any(
        "ingest task done" in line and "count=12" in line for line in logger.lines
    )


@pytest.mark.asyncio
async def test_ingest_task_logs_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = RecordingLogger()
    ingest_knowledge._logger = logger
    ingest_knowledge._settings = MagicMock(
        knowledge_dir="/tmp/knowledge",
        postgres_dsn="postgresql://x",
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.build_tcp_session",
        _fake_session,
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.AiohttpClient",
        lambda *_args, **_kwargs: MagicMock(),
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.build_embeddings",
        lambda *_args, **_kwargs: MagicMock(),
    )
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.open_pgvectorstore",
        _fake_store,
    )

    class _Boom:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def __call__(self) -> int:
            raise KnowledgeUnavailable("empty")

    monkeypatch.setattr("heimdall.infrastructure.celery.tasks.Ingest", _Boom)
    monkeypatch.setattr(
        "heimdall.infrastructure.celery.tasks.MarkdownSplitter",
        MagicMock,
    )

    with pytest.raises(KnowledgeUnavailable):
        await ingest_knowledge._run()
    assert any("ingest task failed" in line for line in logger.lines)
