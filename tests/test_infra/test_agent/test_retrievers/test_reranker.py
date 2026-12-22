from collections.abc import Sequence

import pytest
from heimdall.infrastructure.agent.retrievers import RerankRetriever
from heimdall.infrastructure.constants import RETRIEVE_FETCH_K, RETRIEVE_TOP_K
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict, Field
from tests.support import SilentLogger


class RecordingStore(VectorStore):
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.sync_ks: list[int] = []
        self.async_ks: list[int] = []

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, object]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: object,
    ) -> "RecordingStore":
        del texts, embedding, metadatas, ids, kwargs
        raise NotImplementedError

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: object
    ) -> list[Document]:
        del query, kwargs
        self.sync_ks.append(k)
        return list(self.docs[:k])

    async def asimilarity_search(
        self, query: str, k: int = 4, **kwargs: object
    ) -> list[Document]:
        del query, kwargs
        self.async_ks.append(k)
        return list(self.docs[:k])


class RecordingCompressor(BaseDocumentCompressor):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    queries: list[str] = Field(default_factory=list)
    seen: list[list[str]] = Field(default_factory=list)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: object | None = None,
    ) -> list[Document]:
        del callbacks
        docs = list(documents)
        self.queries.append(query)
        self.seen.append([doc.page_content for doc in docs])
        return list(reversed(docs))

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: object | None = None,
    ) -> list[Document]:
        return self.compress_documents(documents, query, callbacks)


def _docs() -> list[Document]:
    return [
        Document(id="a", page_content="alpha", metadata={"source": "a.md"}),
        Document(id="b", page_content="beta", metadata={"source": "b.md"}),
        Document(id="c", page_content="gamma", metadata={"source": "c.md"}),
    ]


def _retriever(
    store: RecordingStore,
    compressor: RecordingCompressor,
    *,
    fetch_k: int = 3,
    top_k: int = 2,
) -> RerankRetriever:
    return RerankRetriever(
        store=store,
        compressor=compressor,
        logger=SilentLogger(),
        fetch_k=fetch_k,
        top_k=top_k,
    )


@pytest.mark.asyncio
async def test_ainvoke_fetches_with_fetch_k_and_keeps_top_k() -> None:
    store = RecordingStore(_docs())
    compressor = RecordingCompressor()
    ranked = await _retriever(store, compressor).ainvoke("postgres")
    assert store.async_ks == [3]
    assert compressor.queries == ["postgres"]
    assert compressor.seen == [["alpha", "beta", "gamma"]]
    assert [doc.id for doc in ranked] == ["c", "b"]
    assert [doc.page_content for doc in ranked] == ["gamma", "beta"]


@pytest.mark.asyncio
async def test_ainvoke_defaults_are_fetch_k_and_top_k() -> None:
    docs = [
        Document(id=f"d{index}", page_content=f"doc-{index}")
        for index in range(RETRIEVE_TOP_K + 2)
    ]
    store = RecordingStore(docs)
    compressor = RecordingCompressor()
    retriever = RerankRetriever(
        store=store,
        compressor=compressor,
        logger=SilentLogger(),
    )
    ranked = await retriever.ainvoke("postgres")
    assert store.async_ks == [RETRIEVE_FETCH_K]
    assert retriever.fetch_k == RETRIEVE_FETCH_K
    assert retriever.top_k == RETRIEVE_TOP_K
    assert [doc.page_content for doc in ranked] == [
        f"doc-{index}" for index in range(RETRIEVE_TOP_K + 1, RETRIEVE_TOP_K - 4, -1)
    ]
    assert len(ranked) == RETRIEVE_TOP_K


@pytest.mark.asyncio
async def test_ainvoke_empty_store_returns_empty() -> None:
    store = RecordingStore([])
    compressor = RecordingCompressor()
    ranked = await _retriever(store, compressor).ainvoke("postgres")
    assert ranked == []
    assert compressor.seen == [[]]


def test_invoke_fetches_with_fetch_k_and_keeps_top_k() -> None:
    store = RecordingStore(_docs())
    compressor = RecordingCompressor()
    ranked = _retriever(store, compressor).invoke("postgres")
    assert store.sync_ks == [3]
    assert [doc.id for doc in ranked] == ["c", "b"]
