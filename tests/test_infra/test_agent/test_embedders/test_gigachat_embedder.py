import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.infrastructure.agent.embedders import GigaChatEmbedder
from heimdall.infrastructure.agent.embedders.gigachat import build_giga_embedder
from heimdall.infrastructure.settings import WorkerSettings
from langchain_gigachat import GigaChatEmbeddings
from tests.support import SilentLogger


def _settings(**overrides: object) -> WorkerSettings:
    values: dict[str, object] = {
        "gigachat_credentials": "dGVzdA==",
        "postgres_dsn": "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall",
        "_env_file": None,
    }
    values.update(overrides)
    return WorkerSettings(**values)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_gigachat_embedder_documents_and_query() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
    embeddings.aembed_query = AsyncMock(return_value=[0.5, 0.6])
    embedder = GigaChatEmbedder(embeddings, asyncio.Semaphore(1), SilentLogger())

    assert await embedder.aembed_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    embeddings.aembed_documents.assert_awaited_once_with(["a", "b"])

    assert await embedder.aembed_query("q") == [0.5, 0.6]
    embeddings.aembed_query.assert_awaited_once_with("q")


@pytest.mark.asyncio
async def test_gigachat_embedder_empty_short_circuits() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock()
    embedder = GigaChatEmbedder(embeddings, asyncio.Semaphore(1), SilentLogger())
    assert await embedder.aembed_documents([]) == []
    embeddings.aembed_documents.assert_not_called()


@pytest.mark.asyncio
async def test_gigachat_embedder_wraps_errors() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock(side_effect=RuntimeError("boom"))
    embedder = GigaChatEmbedder(embeddings, asyncio.Semaphore(1), SilentLogger())
    with pytest.raises(EmbeddingsUnavailable, match="boom"):
        await embedder.aembed_documents(["x"])


def test_build_giga_embedder_wires_settings() -> None:
    settings = _settings(
        gigachat_verify_ssl=False,
        embedder_type="gigachat",
        embedder_model="Embeddings-2",
    )
    embedder = build_giga_embedder(settings, asyncio.Semaphore(1), SilentLogger())
    assert isinstance(embedder, GigaChatEmbedder)
    assert isinstance(embedder._embeddings, GigaChatEmbeddings)
    assert embedder._embeddings.credentials == settings.gigachat_credentials
    assert embedder._embeddings.base_url == settings.gigachat_base_url
    assert embedder._embeddings.model == settings.embedder_model
    assert embedder._embeddings.verify_ssl_certs is False
