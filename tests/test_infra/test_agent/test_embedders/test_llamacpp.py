import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.infrastructure.agent.embedders import LlamaCppEmbeddings
from tests.support import SilentLogger


def _response(status: int, body: dict[str, object] | str) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    payload = body if isinstance(body, str) else json.dumps(body)
    resp.text = AsyncMock(return_value=payload)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _embed_body(*rows: tuple[int, list[float]]) -> dict[str, object]:
    return {
        "data": [{"index": index, "embedding": embedding} for index, embedding in rows]
    }


def _http(response: MagicMock) -> MagicMock:
    http = MagicMock()
    http.post = MagicMock(return_value=response)
    return http


def _embedder(
    http: MagicMock,
    *,
    base_url: str = "http://llama:8080",
    query_prefix: str = "query: ",
    passage_prefix: str = "passage: ",
) -> LlamaCppEmbeddings:
    return LlamaCppEmbeddings(
        base_url,
        "multilingual-e5-base",
        query_prefix,
        passage_prefix,
        http,
        SilentLogger(),
    )


async def _embed_documents(
    embedder: LlamaCppEmbeddings, texts: list[str]
) -> list[list[float]]:
    return await asyncio.to_thread(embedder.embed_documents, texts)


async def _embed_query(embedder: LlamaCppEmbeddings, text: str) -> list[float]:
    return await asyncio.to_thread(embedder.embed_query, text)


def test_llamacpp_embeddings_requires_running_loop() -> None:
    with pytest.raises(RuntimeError, match="no running event loop"):
        _embedder(_http(_response(200, _embed_body())))


@pytest.mark.asyncio
async def test_llamacpp_embeddings_empty_input_returns_empty() -> None:
    http = _http(_response(200, _embed_body()))
    embedder = _embedder(http)
    assert embedder.embed_documents([]) == []
    assert await embedder.aembed_documents([]) == []
    http.post.assert_not_called()


@pytest.mark.asyncio
async def test_llamacpp_embeddings_documents_and_query_use_prefixes() -> None:
    http = MagicMock()

    def post(
        url: str,
        *,
        json: dict[str, object] | None = None,
        timeout: object | None = None,
    ) -> MagicMock:
        assert url == "http://llama:8080/v1/embeddings"
        assert timeout is not None
        assert json is not None
        payload = json["input"]
        assert isinstance(payload, list)
        if payload == ["passage: doc a", "passage: doc b"]:
            return _response(200, _embed_body((1, [0.3, 0.4]), (0, [0.1, 0.2])))
        return _response(200, _embed_body((0, [0.5, 0.6])))

    http.post = MagicMock(side_effect=post)
    embedder = _embedder(http, base_url="http://llama:8080/")
    assert await _embed_documents(embedder, ["doc a", "doc b"]) == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]
    assert await _embed_query(embedder, "q") == [0.5, 0.6]
    first = http.post.call_args_list[0]
    assert first.kwargs["json"] == {
        "model": "multilingual-e5-base",
        "input": ["passage: doc a", "passage: doc b"],
    }
    timeout = first.kwargs["timeout"]
    assert timeout.total == 30.0
    assert http.post.call_args_list[1].kwargs["json"]["input"] == ["query: q"]


@pytest.mark.asyncio
async def test_llamacpp_embeddings_none_prefixes_send_raw_text() -> None:
    http = _http(_response(200, _embed_body((0, [0.1, 0.2]))))
    embedder = _embedder(http, query_prefix="", passage_prefix="")
    assert await embedder.aembed_documents(["doc a"]) == [[0.1, 0.2]]
    assert http.post.call_args.kwargs["json"]["input"] == ["doc a"]
    http.post.return_value = _response(200, _embed_body((0, [0.3, 0.4])))
    assert await embedder.aembed_query("q") == [0.3, 0.4]
    assert http.post.call_args.kwargs["json"]["input"] == ["q"]


@pytest.mark.asyncio
async def test_llamacpp_embeddings_http_error_status_raises() -> None:
    http = _http(_response(503, "unavailable"))
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match="503"):
        await _embed_documents(embedder, ["doc"])


@pytest.mark.asyncio
async def test_llamacpp_embeddings_invalid_json_raises() -> None:
    http = _http(_response(200, "not-json"))
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match="invalid json"):
        await _embed_documents(embedder, ["doc"])


@pytest.mark.asyncio
async def test_llamacpp_embeddings_rejects_bool_index() -> None:
    body: dict[str, Any] = {
        "data": [
            {"index": 0, "embedding": [0.1, 0.2]},
            {"index": True, "embedding": [0.3, 0.4]},
        ]
    }
    http = _http(_response(200, body))
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match="invalid index"):
        await _embed_documents(embedder, ["doc a", "doc b"])


@pytest.mark.asyncio
async def test_llamacpp_embeddings_rejects_bool_embedding_value() -> None:
    body: dict[str, Any] = {"data": [{"index": 0, "embedding": [True, 0.2]}]}
    http = _http(_response(200, body))
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match="invalid embedding"):
        await _embed_documents(embedder, ["doc"])


@pytest.mark.asyncio
async def test_llamacpp_embeddings_timeout_on_aembed_query_raises() -> None:
    resp = _response(200, _embed_body((0, [0.1, 0.2])))
    resp.text = AsyncMock(side_effect=TimeoutError())
    http = _http(resp)
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match=r"timed out after 30s"):
        await embedder.aembed_query("q")


@pytest.mark.asyncio
async def test_llamacpp_embeddings_timeout_on_embed_documents_raises() -> None:
    resp = _response(200, _embed_body((0, [0.1, 0.2])))
    resp.text = AsyncMock(side_effect=TimeoutError())
    http = _http(resp)
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match=r"timed out after 30s"):
        await _embed_documents(embedder, ["doc"])


@pytest.mark.asyncio
async def test_llamacpp_embeddings_http_error_status_on_aembed_query_raises() -> None:
    http = _http(_response(503, "unavailable"))
    embedder = _embedder(http)
    with pytest.raises(EmbeddingsUnavailable, match="503"):
        await embedder.aembed_query("q")
