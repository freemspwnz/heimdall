import asyncio
from unittest.mock import MagicMock, patch

import pytest
from heimdall.infrastructure.agent.embedders.builder import build_embeddings
from heimdall.infrastructure.agent.embedders.gigachat import GigaChatEmbedder
from heimdall.infrastructure.agent.embedders.llamacpp import LlamaCppEmbeddings
from heimdall.infrastructure.agent.embedders.local import LocalEmbedder
from heimdall.infrastructure.settings import WorkerSettings
from tests.support import SilentLogger


def _settings(**overrides: object) -> WorkerSettings:
    values: dict[str, object] = {
        "gigachat_credentials": "dGVzdA==",
        "postgres_dsn": "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall",
        "_env_file": None,
    }
    values.update(overrides)
    return WorkerSettings(**values)  # type: ignore[arg-type]


def test_build_embeddings_local_gets_e5_prefixes() -> None:
    settings = _settings(embedder_type="local", embedder_prefixes="e5")
    fake_model = MagicMock()
    with patch(
        "heimdall.infrastructure.agent.embedders.builder.load_sentence_transformer",
        return_value=fake_model,
    ):
        embeddings = build_embeddings(
            settings, asyncio.Semaphore(1), MagicMock(), SilentLogger()
        )
    assert isinstance(embeddings, LocalEmbedder)
    assert embeddings._query_prefix == "query: "
    assert embeddings._passage_prefix == "passage: "
    assert embeddings._model is fake_model


@pytest.mark.asyncio
async def test_build_embeddings_llamacpp_gets_url_model_prefixes_and_http() -> None:
    settings = _settings(
        embedder_type="llamacpp",
        embedder_model="multilingual-e5-base",
        embedder_prefixes="none",
        embedder_url="http://127.0.0.1:9931",
    )
    http = MagicMock()
    embeddings = build_embeddings(settings, asyncio.Semaphore(1), http, SilentLogger())
    assert isinstance(embeddings, LlamaCppEmbeddings)
    assert embeddings._base_url == "http://127.0.0.1:9931"
    assert embeddings._model == "multilingual-e5-base"
    assert embeddings._query_prefix == ""
    assert embeddings._passage_prefix == ""
    assert embeddings._http is http


def test_build_embeddings_gigachat_ignores_http_and_prefixes() -> None:
    settings = _settings(
        embedder_type="gigachat",
        embedder_model="Embeddings",
        embedder_prefixes="none",
    )
    embeddings = build_embeddings(
        settings, asyncio.Semaphore(1), MagicMock(), SilentLogger()
    )
    assert isinstance(embeddings, GigaChatEmbedder)
