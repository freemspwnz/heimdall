import pytest
from heimdall.domain.chunker import chunk_markdown
from heimdall.domain.models import Chunk
from heimdall.infrastructure.embedders import FakeEmbedder, RAGFakeEmbedder
from heimdall.infrastructure.store import InMemoryVectorStore

POSTGRES_QUERY = "Что с postgres?"  # noqa: RUF001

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


@pytest.mark.asyncio
async def test_empty_store_search_returns_empty_list() -> None:
    store = InMemoryVectorStore()
    hits = await store.search(POSTGRES_QUERY, FakeEmbedder())
    assert hits == []


@pytest.mark.asyncio
async def test_inmemory_upsert_replaces_previous_chunks() -> None:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    first = chunk_markdown(inventory, "inventory.md")
    second = chunk_markdown(pg_runbook, "postgres.md")
    await store.upsert(first, embedder)
    await store.upsert(second, embedder)
    hits = await store.search(POSTGRES_QUERY, embedder, k=10)
    assert hits
    assert all(h.source == "postgres.md" for h in hits)


@pytest.mark.asyncio
async def test_inmemory_empty_upsert_clears_store() -> None:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    await store.upsert(chunk_markdown(inventory, "inventory.md"), embedder)
    await store.upsert([], embedder)
    assert await store.search(POSTGRES_QUERY, embedder) == []


@pytest.mark.asyncio
async def test_postgres_question_retrieves_postgres_not_jellyfin() -> None:
    store = InMemoryVectorStore()
    embedder = RAGFakeEmbedder()
    await store.upsert(
        chunk_markdown(inventory, "inventory.md")
        + chunk_markdown(pg_runbook, "postgres.md")
        + chunk_markdown(jelly, "jellyfin.md"),
        embedder,
    )
    hits = await store.search(POSTGRES_QUERY, embedder, k=5)
    blob = " ".join(h.text.lower() + h.source for h in hits)
    assert "postgres" in blob
    first_source = hits[0].source
    assert "jellyfin" not in blob.split("postgres")[0] or first_source != "jellyfin.md"
    assert any("postgres" in h.source or "postgres" in h.text.lower() for h in hits)
    assert hits[0].source in {"postgres.md", "inventory.md"}
    assert hits[0].source != "jellyfin.md"


@pytest.mark.asyncio
async def test_inmemory_list_chunks_preserves_upsert_order() -> None:
    store = InMemoryVectorStore()
    chunks = [
        Chunk(text="one", source="runbooks/a.md"),
        Chunk(text="two", source="runbooks/b.md"),
    ]
    await store.upsert(chunks, FakeEmbedder())
    assert await store.list_chunks() == chunks


@pytest.mark.asyncio
async def test_inmemory_list_chunks_empty_store_returns_empty_list() -> None:
    store = InMemoryVectorStore()
    assert await store.list_chunks() == []


@pytest.mark.asyncio
async def test_inmemory_list_chunks_clears_with_empty_upsert() -> None:
    store = InMemoryVectorStore()
    await store.upsert(
        [Chunk(text="one", source="runbooks/a.md")],
        FakeEmbedder(),
    )
    await store.upsert([], FakeEmbedder())
    assert await store.list_chunks() == []
