import asyncio
from collections.abc import Mapping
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
        self.lookups: list[dict[str, list[str]]] = []

    async def aget_by_meta(self, filters: Mapping[str, list[str]]) -> list[Document]:
        self.lookups.append(dict(filters))
        return await super().aget_by_meta(filters)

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


def _state(runbooks: object | None = None, *, omit: bool = False) -> GraphState:
    state: dict[str, object] = {"question": QUESTION}
    if not omit:
        state["runbooks"] = [] if runbooks is None else runbooks
    return cast(GraphState, state)


def _doc(text: str, source: str, **metadata: str) -> Document:
    return Document(page_content=text, metadata={"source": source, **metadata})


async def _stored() -> RecordingStore:
    store = RecordingStore()
    await store.areplace_all(
        [
            _doc("alpha when", "runbooks/alpha.md", h2="Когда"),
            _doc("alpha checks", "runbooks/alpha.md", h2="Checks"),
            _doc("delta body", "runbooks/delta.md"),
            _doc("hosts", "inventory.md"),
        ]
    )
    return store


def _node(store: InMemoryVectorStore, logger: SilentLogger | None = None) -> retrieve:
    return retrieve(store.as_retriever(), store, logger or SilentLogger())


def _texts(docs: object) -> set[str]:
    assert isinstance(docs, list)
    return {doc.page_content for doc in docs}


@pytest.mark.asyncio
async def test_loads_every_chunk_of_selected_runbooks_without_search() -> None:
    store = await _stored()
    update = await _node(store)(_state(["delta.md", "alpha.md"]))
    assert store.searches == 0
    assert store.lookups == [{"source": ["runbooks/delta.md", "runbooks/alpha.md"]}]
    assert _texts(update["documents"]) == {"alpha when", "alpha checks", "delta body"}


@pytest.mark.asyncio
async def test_loaded_chunks_keep_metadata_without_from_disk() -> None:
    update = await _node(await _stored())(_state(["alpha.md"]))
    docs = update["documents"]
    assert isinstance(docs, list)
    assert [doc.metadata for doc in docs] == [
        {"source": "runbooks/alpha.md", "h2": "Когда"},
        {"source": "runbooks/alpha.md", "h2": "Checks"},
    ]


@pytest.mark.asyncio
async def test_bad_and_missing_names_keep_the_rest() -> None:
    store = await _stored()
    update = await _node(store)(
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
    assert store.lookups == [{"source": ["runbooks/alpha.md", "runbooks/missing.md"]}]
    assert _texts(update["documents"]) == {"alpha when", "alpha checks"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [_state([]), _state(["../inventory.md", 1]), _state("alpha.md"), _state(omit=True)],
)
async def test_no_valid_names_searches_without_lookup(state: GraphState) -> None:
    store = await _stored()
    update = await _node(store)(state)
    assert store.lookups == []
    assert store.searches == 1
    assert update["documents"]


@pytest.mark.asyncio
async def test_unknown_name_falls_back_to_search() -> None:
    store = await _stored()
    update = await _node(store)(_state(["missing.md"]))
    assert store.lookups == [{"source": ["runbooks/missing.md"]}]
    assert store.searches == 1
    assert update["documents"]


@pytest.mark.asyncio
async def test_embeddings_down_on_search_returns_empty() -> None:
    update = await _node(RecordingStore(DownEmbedder()))(_state([]))
    assert update["documents"] == []


@pytest.mark.asyncio
async def test_cross_encoder_down_on_search_returns_empty() -> None:
    node = retrieve(
        DownCrossEncoderRetriever(),  # type: ignore[arg-type]
        RecordingStore(),
        SilentLogger(),
    )
    update = await node(_state([]))
    assert update["documents"] == []


@pytest.mark.asyncio
async def test_search_runtime_error_propagates() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        await _node(RecordingStore(BoomEmbedder()))(_state([]))


@pytest.mark.asyncio
async def test_cancelled_search_propagates() -> None:
    with pytest.raises(asyncio.CancelledError):
        await _node(CancelSearch())(_state([]))


@pytest.mark.asyncio
async def test_retrieve_logs_question_and_source_names() -> None:
    recorded = RecordingLogger()
    await _node(await _stored(), recorded)(_state(["alpha.md"]))
    assert recorded.debug_lines == ["question что с alpha?"]
    assert recorded.lines == ["sources=runbooks/alpha.md"]
