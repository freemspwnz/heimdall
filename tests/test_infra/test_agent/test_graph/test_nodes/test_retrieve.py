import asyncio
from pathlib import Path
from typing import cast

import pytest
from heimdall.application.exceptions import (
    CrossEncoderUnavailable,
    EmbeddingsUnavailable,
)
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph.nodes.retrieve import retrieve
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.stores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tests.support import RecordingLogger, SilentLogger

QUESTION = "что с alpha?"


class RecordingStore(InMemoryVectorStore):
    def __init__(self, embedder: Embeddings | None = None) -> None:
        super().__init__(embedder or FakeEmbedder(), SilentLogger())
        self.searches = 0

    async def asimilarity_search(  # type: ignore[override]
        self, query: str, k: int = 5, **kwargs: object
    ) -> list[Document]:
        self.searches += 1
        return await super().asimilarity_search(query, k=k, **kwargs)


class DownEmbedder(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise EmbeddingsUnavailable("down")

    def embed_query(self, text: str) -> list[float]:
        del text
        raise EmbeddingsUnavailable("down")


class BoomEmbedder(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise RuntimeError("boom")

    def embed_query(self, text: str) -> list[float]:
        del text
        raise RuntimeError("boom")


class DownCrossEncoderRetriever:
    async def ainvoke(self, query: str, config: object | None = None) -> list[Document]:
        del query, config
        raise CrossEncoderUnavailable("down")


class CancelSearch(InMemoryVectorStore):
    def __init__(self) -> None:
        super().__init__(FakeEmbedder(), SilentLogger())

    async def asimilarity_search(  # type: ignore[override]
        self, query: str, k: int = 5, **kwargs: object
    ) -> list[Document]:
        del query, k, kwargs
        raise asyncio.CancelledError()


def _patch(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(
        "heimdall.infrastructure.agent.paths.RUNBOOKS_DIR",
        root,
    )


def _state(runbooks: object | None = None, *, omit: bool = False) -> GraphState:
    state: dict[str, object] = {"question": QUESTION}
    if not omit:
        state["runbooks"] = [] if runbooks is None else runbooks
    return cast(GraphState, state)


async def _stored() -> RecordingStore:
    store = RecordingStore()
    await store.areplace_all(
        [Document(page_content="from store", metadata={"source": "runbooks/store.md"})]
    )
    return store


def _doc_views(docs: object) -> list[tuple[str, dict[str, object]]]:
    assert isinstance(docs, list)
    return [(doc.page_content, dict(doc.metadata)) for doc in docs]


@pytest.mark.asyncio
async def test_reads_files_in_order_without_search(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    (tmp_path / "delta.md").write_text("delta body", encoding="utf-8")
    (tmp_path / "alpha.md").write_text("alpha body", encoding="utf-8")
    store = await _stored()
    update = await retrieve(store.as_retriever(), SilentLogger())(
        _state(["delta.md", "alpha.md"])
    )
    assert store.searches == 0
    assert update["documents"] == [
        Document(
            page_content="delta body",
            metadata={"source": "runbooks/delta.md", "from_disk": True},
        ),
        Document(
            page_content="alpha body",
            metadata={"source": "runbooks/alpha.md", "from_disk": True},
        ),
    ]


@pytest.mark.asyncio
async def test_bad_name_and_missing_file_keep_the_rest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    (tmp_path / "alpha.md").write_text("alpha body", encoding="utf-8")
    store = await _stored()
    update = await retrieve(store.as_retriever(), SilentLogger())(
        _state(
            [
                "../inventory.md",
                "alpha.md",
                "missing.md",
                "alpha.md",
                1,
                "runbooks/alpha.md",
            ]
        )
    )
    assert store.searches == 0
    assert update["documents"] == [
        Document(
            page_content="alpha body",
            metadata={"source": "runbooks/alpha.md", "from_disk": True},
        ),
    ]


@pytest.mark.asyncio
async def test_empty_file_counts_as_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    store = await _stored()
    update = await retrieve(store.as_retriever(), SilentLogger())(_state(["empty.md"]))
    assert store.searches == 0
    assert update["documents"] == [
        Document(
            page_content="",
            metadata={"source": "runbooks/empty.md", "from_disk": True},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("runbooks", [[], ["missing.md"]])
async def test_no_loaded_file_searches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    runbooks: list[str],
) -> None:
    _patch(monkeypatch, tmp_path)
    store = await _stored()
    update = await retrieve(store.as_retriever(), SilentLogger())(_state(runbooks))
    assert store.searches == 1
    assert _doc_views(update["documents"]) == [
        ("from store", {"source": "runbooks/store.md"}),
    ]
    docs = update["documents"]
    assert isinstance(docs, list) and docs and docs[0].id is not None


@pytest.mark.asyncio
async def test_missing_key_searches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    store = await _stored()
    update = await retrieve(store.as_retriever(), SilentLogger())(_state(omit=True))
    assert store.searches == 1
    assert _doc_views(update["documents"]) == [
        ("from store", {"source": "runbooks/store.md"}),
    ]
    docs = update["documents"]
    assert isinstance(docs, list) and docs and docs[0].id is not None


@pytest.mark.asyncio
async def test_embeddings_down_on_search_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    store = RecordingStore(DownEmbedder())
    update = await retrieve(store.as_retriever(), SilentLogger())(_state([]))
    assert update["documents"] == []


@pytest.mark.asyncio
async def test_cross_encoder_down_on_search_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    update = await retrieve(DownCrossEncoderRetriever(), SilentLogger())(_state([]))
    assert update["documents"] == []


@pytest.mark.asyncio
async def test_loaded_file_does_not_need_embeddings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    (tmp_path / "alpha.md").write_text("alpha body", encoding="utf-8")
    store = RecordingStore()
    update = await retrieve(store.as_retriever(), SilentLogger())(_state(["alpha.md"]))
    assert store.searches == 0
    assert update["documents"] == [
        Document(
            page_content="alpha body",
            metadata={"source": "runbooks/alpha.md", "from_disk": True},
        ),
    ]


@pytest.mark.asyncio
async def test_search_runtime_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    store = RecordingStore(BoomEmbedder())
    with pytest.raises(RuntimeError, match="boom"):
        await retrieve(store.as_retriever(), SilentLogger())(_state([]))


@pytest.mark.asyncio
async def test_cancelled_search_propagates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await retrieve(CancelSearch().as_retriever(), SilentLogger())(_state([]))


@pytest.mark.asyncio
async def test_retrieve_logs_question_and_source_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch(monkeypatch, tmp_path)
    (tmp_path / "alpha.md").write_text("alpha body", encoding="utf-8")
    recorded = RecordingLogger()
    await retrieve(RecordingStore().as_retriever(), recorded)(_state(["alpha.md"]))
    assert recorded.debug_lines == ["question что с alpha?"]
    assert recorded.lines == ["sources=runbooks/alpha.md"]
