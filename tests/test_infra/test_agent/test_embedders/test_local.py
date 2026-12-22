from typing import Any

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.infrastructure.agent.embedders import (
    LocalEmbedder,
    load_sentence_transformer,
)
from tests.support import SilentLogger


class _FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool = False,
    ) -> list[list[float]]:
        self.calls.append(
            {"texts": list(texts), "normalize_embeddings": normalize_embeddings}
        )
        return [[float(len(text)), 0.5] for text in texts]


def _embedder(
    model: _FakeModel,
    *,
    query_prefix: str = "query: ",
    passage_prefix: str = "passage: ",
) -> LocalEmbedder:
    return LocalEmbedder(
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        model=model,
        logger=SilentLogger(),
    )


@pytest.mark.asyncio
async def test_local_embedder_prefixes_passages_by_default() -> None:
    model = _FakeModel()
    embedder = _embedder(model)
    vectors = await embedder.aembed_documents(["postgres down", "traefik 502"])
    assert vectors == [
        [float(len("passage: postgres down")), 0.5],
        [float(len("passage: traefik 502")), 0.5],
    ]
    assert model.calls[0]["texts"] == [
        "passage: postgres down",
        "passage: traefik 502",
    ]
    assert model.calls[0]["normalize_embeddings"] is True


@pytest.mark.asyncio
async def test_local_embedder_prefixes_queries() -> None:
    model = _FakeModel()
    embedder = _embedder(model)
    question = "Chto s postgres?"
    vectors = await embedder.aembed_query(question)
    assert model.calls[0]["texts"] == [f"query: {question}"]
    assert vectors == [float(len(f"query: {question}")), 0.5]


@pytest.mark.asyncio
async def test_local_embedder_none_prefixes_keep_raw_text() -> None:
    model = _FakeModel()
    embedder = _embedder(model, query_prefix="", passage_prefix="")
    await embedder.aembed_documents(["postgres down"])
    await embedder.aembed_query("Chto s postgres?")
    assert model.calls[0]["texts"] == ["postgres down"]
    assert model.calls[1]["texts"] == ["Chto s postgres?"]


@pytest.mark.asyncio
async def test_local_embedder_empty_input_returns_empty() -> None:
    model = _FakeModel()
    embedder = _embedder(model)
    assert await embedder.aembed_documents([]) == []
    assert model.calls == []


def test_load_sentence_transformer_missing_package_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "sentence_transformers":
            raise ImportError("missing")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(EmbeddingsUnavailable, match="sentence-transformers"):
        load_sentence_transformer("intfloat/multilingual-e5-base")
