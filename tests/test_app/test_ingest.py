from pathlib import Path

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable, KnowledgeUnavailable
from heimdall.application.use_cases import Ingest
from heimdall.infrastructure.agent.embedders import RAGFakeEmbedder
from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tests.support import PROJECT_ROOT, SilentLogger, memory_store

KNOWLEDGE_DIR = PROJECT_ROOT / "docs" / "knowledge"
TUNNEL_QUERY = "Почему отвалился tunnel 3x-ui"


def _ingest(knowledge_dir: Path, store) -> Ingest:
    logger = SilentLogger()
    return Ingest(knowledge_dir, store, MarkdownSplitter(logger), logger)


class _UnavailableEmbedder(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise EmbeddingsUnavailable("embeddings down")

    def embed_query(self, text: str) -> list[float]:
        del text
        raise EmbeddingsUnavailable("embeddings down")


@pytest.mark.asyncio
async def test_ingest_knowledge_retrieves_tunnel_runbook() -> None:
    store = memory_store(RAGFakeEmbedder())
    count = await _ingest(KNOWLEDGE_DIR, store)()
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
        await _ingest(tmp_path / "missing", store)()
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
        await _ingest(empty, store)()
    assert await store.asimilarity_search("postgres")


@pytest.mark.asyncio
async def test_ingest_knowledge_propagates_embeddings_unavailable() -> None:
    store = memory_store(_UnavailableEmbedder())
    with pytest.raises(EmbeddingsUnavailable):
        await _ingest(KNOWLEDGE_DIR, store)()


@pytest.mark.asyncio
async def test_ingest_sets_source_and_id(tmp_path: Path) -> None:
    knowledge = tmp_path / "knowledge"
    (knowledge / "runbooks").mkdir(parents=True)
    (knowledge / "runbooks" / "tunnel.md").write_text(
        "# Tunnel\n\n## When\n\n3x-ui down\n", encoding="utf-8"
    )
    store = memory_store()
    count = await _ingest(knowledge, store)()
    assert count >= 1
    hits = await store.asimilarity_search("3x-ui", k=10)
    assert hits
    assert all(h.metadata.get("source") == "runbooks/tunnel.md" for h in hits)
    assert all(h.id for h in hits)
