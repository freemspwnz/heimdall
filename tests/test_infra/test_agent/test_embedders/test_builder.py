import asyncio
from unittest.mock import MagicMock, patch

import pytest
from heimdall.infrastructure.agent.embedders.builder import build_embedder
from heimdall.infrastructure.agent.embedders.gigachat import GigaChatEmbedder
from heimdall.infrastructure.agent.embedders.llamacpp import LlamaCppEmbeddings
from heimdall.infrastructure.agent.embedders.local import LocalEmbedder
from heimdall.infrastructure.settings import Settings
from tests.support import SilentLogger


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "gigachat_credentials": "dGVzdA==",
        "postgres_dsn": "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall",
        "_env_file": None,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_build_embedder_local_gets_e5_prefixes() -> None:
    settings = _settings(embedder_type="local", embedder_prefixes="e5")
    fake_model = MagicMock()
    with patch(
        "heimdall.infrastructure.agent.embedders.builder.load_sentence_transformer",
        return_value=fake_model,
    ):
        embedder = build_embedder(
            settings, asyncio.Semaphore(1), SilentLogger(), MagicMock()
        )
    assert isinstance(embedder, LocalEmbedder)
    assert embedder._query_prefix == "query: "
    assert embedder._passage_prefix == "passage: "
    assert embedder._model is fake_model


@pytest.mark.asyncio
async def test_build_embedder_llamacpp_gets_url_model_prefixes_and_http() -> None:
    settings = _settings(
        embedder_type="llamacpp",
        embedder_model="multilingual-e5-base",
        embedder_prefixes="none",
        embedder_url="http://127.0.0.1:9931",
    )
    http = MagicMock()
    embedder = build_embedder(
        settings, asyncio.Semaphore(1), SilentLogger(), http
    )
    assert isinstance(embedder, LlamaCppEmbeddings)
    assert embedder._base_url == "http://127.0.0.1:9931"
    assert embedder._model == "multilingual-e5-base"
    assert embedder._query_prefix == ""
    assert embedder._passage_prefix == ""
    assert embedder._http is http


def test_build_embedder_gigachat_ignores_http_and_prefixes() -> None:
    settings = _settings(
        embedder_type="gigachat",
        embedder_model="Embeddings",
        embedder_prefixes="none",
    )
    embedder = build_embedder(
        settings, asyncio.Semaphore(1), SilentLogger(), MagicMock()
    )
    assert isinstance(embedder, GigaChatEmbedder)