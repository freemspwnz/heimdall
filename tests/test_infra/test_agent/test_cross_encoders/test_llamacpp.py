import asyncio
import json
from collections.abc import Mapping
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import CrossEncoderUnavailable
from heimdall.infrastructure.agent.cross_encoders import LlamaCppCrossEncoder
from tests.support import SilentLogger


def _response(status: int, body: dict[str, object] | str) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    payload = body if isinstance(body, str) else json.dumps(body)
    resp.text = AsyncMock(return_value=payload)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _rerank_body(*scores: tuple[int, float]) -> dict[str, object]:
    return {
        "results": [
            {"index": index, "relevance_score": score} for index, score in scores
        ]
    }


def _http(response: MagicMock) -> MagicMock:
    http = MagicMock()
    http.post = MagicMock(return_value=response)
    return http


def _encoder(
    http: MagicMock, base_url: str = "http://llama:8080"
) -> LlamaCppCrossEncoder:
    return LlamaCppCrossEncoder(
        base_url,
        "bge-reranker-v2-m3",
        http,
        SilentLogger(),
    )


async def _score(
    encoder: LlamaCppCrossEncoder,
    pairs: list[tuple[str, str]],
) -> list[float]:
    return await asyncio.to_thread(encoder.score, pairs)


def test_llamacpp_cross_encoder_requires_running_loop() -> None:
    with pytest.raises(RuntimeError, match="no running event loop"):
        _encoder(_http(_response(200, _rerank_body())))


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_empty_input_returns_empty() -> None:
    http = _http(_response(200, _rerank_body()))
    encoder = _encoder(http)
    assert encoder.score([]) == []
    http.post.assert_not_called()


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_scores_pairs_in_input_order() -> None:
    http = _http(_response(200, _rerank_body((1, 0.9), (0, 0.2))))
    encoder = _encoder(http, base_url="http://llama:8080/")
    pairs = [("query", "doc a"), ("query", "doc b")]
    assert await _score(encoder, pairs) == [0.2, 0.9]
    http.post.assert_called_once()
    assert http.post.call_args.args[0] == "http://llama:8080/v1/rerank"
    payload = http.post.call_args.kwargs["json"]
    assert payload == {
        "model": "bge-reranker-v2-m3",
        "query": "query",
        "documents": ["doc a", "doc b"],
    }
    timeout = http.post.call_args.kwargs["timeout"]
    assert timeout.total == 30.0


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_groups_pairs_by_query() -> None:
    http = MagicMock()

    def post(
        url: str,
        *,
        json: Mapping[str, object] | None = None,
        timeout: object | None = None,
    ) -> MagicMock:
        assert url == "http://llama:8080/v1/rerank"
        assert timeout is not None
        assert json is not None
        query = json["query"]
        if query == "q1":
            return _response(200, _rerank_body((1, 0.8), (0, 0.1)))
        return _response(200, _rerank_body((0, 0.4)))

    http.post = MagicMock(side_effect=post)
    encoder = _encoder(http)
    pairs = [("q1", "a"), ("q2", "b"), ("q1", "c")]
    assert await _score(encoder, pairs) == [0.1, 0.4, 0.8]
    queries = [call.kwargs["json"]["query"] for call in http.post.call_args_list]
    documents = [call.kwargs["json"]["documents"] for call in http.post.call_args_list]
    assert queries == ["q1", "q2"]
    assert documents == [["a", "c"], ["b"]]


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_http_error_status_raises() -> None:
    http = _http(_response(503, "unavailable"))
    encoder = _encoder(http)
    with pytest.raises(CrossEncoderUnavailable, match="503"):
        await _score(encoder, [("query", "doc")])


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_invalid_json_raises() -> None:
    http = _http(_response(200, "not-json"))
    encoder = _encoder(http)
    with pytest.raises(CrossEncoderUnavailable, match="invalid json"):
        await _score(encoder, [("query", "doc")])


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_rejects_bool_index() -> None:
    body: dict[str, Any] = {
        "results": [
            {"index": 0, "relevance_score": 0.1},
            {"index": True, "relevance_score": 0.5},
        ]
    }
    http = _http(_response(200, body))
    encoder = _encoder(http)
    with pytest.raises(CrossEncoderUnavailable, match="invalid index"):
        await _score(encoder, [("query", "doc a"), ("query", "doc b")])


@pytest.mark.asyncio
async def test_llamacpp_cross_encoder_rejects_bool_score() -> None:
    body: dict[str, Any] = {"results": [{"index": 0, "relevance_score": True}]}
    http = _http(_response(200, body))
    encoder = _encoder(http)
    with pytest.raises(CrossEncoderUnavailable, match="invalid score"):
        await _score(encoder, [("query", "doc")])
