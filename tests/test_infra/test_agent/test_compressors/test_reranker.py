import pytest
from heimdall.infrastructure.agent.compressors import CrossEncoderReranker
from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document
from pydantic import ValidationError
from tests.support import SilentLogger


class _FakeEncoder(BaseCrossEncoder):
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(list(text_pairs))
        return [self._scores[document] for _, document in text_pairs]


def _docs(*texts: str) -> list[Document]:
    return [Document(page_content=text) for text in texts]


def test_reranker_orders_documents_by_score() -> None:
    encoder = _FakeEncoder({"low": 0.1, "high": 0.9, "mid": 0.5})
    reranker = CrossEncoderReranker(encoder=encoder, logger=SilentLogger(), top_n=3)
    ranked = reranker.compress_documents(_docs("low", "high", "mid"), "query")
    assert [doc.page_content for doc in ranked] == ["high", "mid", "low"]
    assert encoder.calls == [[("query", "low"), ("query", "high"), ("query", "mid")]]


def test_reranker_keeps_top_n() -> None:
    encoder = _FakeEncoder({"low": 0.1, "high": 0.9, "mid": 0.5})
    reranker = CrossEncoderReranker(encoder=encoder, logger=SilentLogger(), top_n=2)
    ranked = reranker.compress_documents(_docs("low", "high", "mid"), "query")
    assert [doc.page_content for doc in ranked] == ["high", "mid"]


def test_reranker_empty_documents_returns_empty() -> None:
    encoder = _FakeEncoder({})
    reranker = CrossEncoderReranker(encoder=encoder, logger=SilentLogger())
    assert reranker.compress_documents([], "query") == []
    assert encoder.calls == []


def test_reranker_default_top_n_is_five() -> None:
    texts = [f"doc-{index}" for index in range(7)]
    encoder = _FakeEncoder({text: float(index) for index, text in enumerate(texts)})
    reranker = CrossEncoderReranker(encoder=encoder, logger=SilentLogger())
    ranked = reranker.compress_documents(_docs(*texts), "query")
    assert [doc.page_content for doc in ranked] == [
        "doc-6",
        "doc-5",
        "doc-4",
        "doc-3",
        "doc-2",
    ]


@pytest.mark.asyncio
async def test_reranker_acompress_documents_orders_by_score() -> None:
    encoder = _FakeEncoder({"low": 0.1, "high": 0.9})
    reranker = CrossEncoderReranker(encoder=encoder, logger=SilentLogger(), top_n=2)
    ranked = await reranker.acompress_documents(_docs("low", "high"), "query")
    assert [doc.page_content for doc in ranked] == ["high", "low"]


def test_reranker_rejects_non_positive_top_n() -> None:
    encoder = _FakeEncoder({})
    with pytest.raises(ValidationError):
        CrossEncoderReranker(encoder=encoder, logger=SilentLogger(), top_n=0)
