from pathlib import Path

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable, KnowledgeUnavailable
from heimdall.application.use_cases import Ingest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tests.support import memory_store

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "docs" / "knowledge"
TUNNEL_QUERY = "Почему отвалился tunnel 3x-ui"


class _UnavailableEmbedder(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise EmbeddingsUnavailable("embeddings down")

    def embed_query(self, text: str) -> list[float]:
        del text
        raise EmbeddingsUnavailable("embeddings down")


@pytest.mark.asyncio
async def test_ingest_knowledge_retrieves_tunnel_runbook() -> None:
    store = memory_store()
    count = await Ingest(KNOWLEDGE_DIR, store)()
    assert count > 0
    hits = await store.asimilarity_search(TUNNEL_QUERY)
    blob = " ".join(hit.page_content for hit in hits)
    assert "3x-ui" in blob


@pytest.mark.asyncio
async def test_ingest_missing_directory_keeps_existing_chunks(tmp_path: Path) -> None:
    store = memory_store()
    await store.areplace_all(
        [Document(page_content="postgres restart", metadata={"source": "inventory.md"})]
    )
    with pytest.raises(KnowledgeUnavailable, match="not found"):
        await Ingest(tmp_path / "missing", store)()
    assert await store.asimilarity_search("postgres")


@pytest.mark.asyncio
async def test_ingest_empty_directory_keeps_existing_chunks(tmp_path: Path) -> None:
    store = memory_store()
    await store.areplace_all(
        [Document(page_content="postgres restart", metadata={"source": "inventory.md"})]
    )
    empty = tmp_path / "knowledge"
    empty.mkdir()
    with pytest.raises(KnowledgeUnavailable, match="empty"):
        await Ingest(empty, store)()
    assert await store.asimilarity_search("postgres")


@pytest.mark.asyncio
async def test_ingest_knowledge_propagates_embeddings_unavailable() -> None:
    store = memory_store(_UnavailableEmbedder())
    with pytest.raises(EmbeddingsUnavailable):
        await Ingest(KNOWLEDGE_DIR, store)()
