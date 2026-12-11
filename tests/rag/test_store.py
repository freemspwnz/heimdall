import pytest
from heimdall.domain.chunker import chunk_markdown
from heimdall.domain.models import Chunk
from heimdall.infrastructure.agent.embedders import FakeEmbedder, RAGFakeEmbedder
from langchain_core.documents import Document
from tests.support import memory_store

POSTGRES_QUERY = "Что с postgres?"

inventory = """# Inventory

## Postgres

Postgres runs on the homelab host with exporter metrics.

## Traefik

Traefik reverse proxy.
"""

pg_runbook = """# Postgres

## Symptoms

Postgres connections fail and the exporter is down.

## Restart

Restart postgres after checking logs.
"""

jelly = """# Jellyfin

## Media

Jellyfin streams movies. Do not mention databases here.
"""


def _docs(chunks: list[Chunk]) -> list[Document]:
    return [
        Document(page_content=chunk.text, metadata={"source": chunk.source})
        for chunk in chunks
    ]


@pytest.mark.asyncio
async def test_empty_store_search_returns_empty_list() -> None:
    store = memory_store()
    hits = await store.asimilarity_search(POSTGRES_QUERY)
    assert hits == []


@pytest.mark.asyncio
async def test_inmemory_areplace_all_replaces_previous_chunks() -> None:
    store = memory_store()
    first = chunk_markdown(inventory, "inventory.md")
    second = chunk_markdown(pg_runbook, "postgres.md")
    await store.areplace_all(_docs(first))
    await store.areplace_all(_docs(second))
    hits = await store.asimilarity_search(POSTGRES_QUERY, k=10)
    assert hits
    assert all(h.metadata.get("source") == "postgres.md" for h in hits)


@pytest.mark.asyncio
async def test_inmemory_empty_areplace_all_clears_store() -> None:
    store = memory_store()
    await store.areplace_all(_docs(chunk_markdown(inventory, "inventory.md")))
    await store.areplace_all([])
    assert await store.asimilarity_search(POSTGRES_QUERY) == []


@pytest.mark.asyncio
async def test_postgres_question_retrieves_postgres_not_jellyfin() -> None:
    store = memory_store(RAGFakeEmbedder())
    await store.areplace_all(
        _docs(
            chunk_markdown(inventory, "inventory.md")
            + chunk_markdown(pg_runbook, "postgres.md")
            + chunk_markdown(jelly, "jellyfin.md")
        )
    )
    hits = await store.asimilarity_search(POSTGRES_QUERY, k=5)
    blob = " ".join(
        h.page_content.lower() + str(h.metadata.get("source", "")) for h in hits
    )
    assert "postgres" in blob
    first_source = hits[0].metadata.get("source")
    assert "jellyfin" not in blob.split("postgres")[0] or first_source != "jellyfin.md"
    assert any(
        "postgres" in str(h.metadata.get("source", ""))
        or "postgres" in h.page_content.lower()
        for h in hits
    )
    assert first_source in {"postgres.md", "inventory.md"}
    assert first_source != "jellyfin.md"


@pytest.mark.asyncio
async def test_inmemory_areplace_all_preserves_document_order() -> None:
    store = memory_store(FakeEmbedder())
    docs = [
        Document(page_content="one", metadata={"source": "runbooks/a.md"}),
        Document(page_content="two", metadata={"source": "runbooks/b.md"}),
    ]
    ids = await store.areplace_all(docs)
    got = store.get_by_ids(ids)
    assert [d.page_content for d in got] == ["one", "two"]
    assert [d.metadata.get("source") for d in got] == [
        "runbooks/a.md",
        "runbooks/b.md",
    ]


@pytest.mark.asyncio
async def test_inmemory_areplace_all_empty_after_seed_leaves_store_empty() -> None:
    store = memory_store()
    await store.areplace_all(
        [Document(page_content="one", metadata={"source": "runbooks/a.md"})]
    )
    assert await store.areplace_all([]) == []
    assert store.store == {}
