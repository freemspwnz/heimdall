import pytest
from heimdall.application.protocols import VectorStore
from heimdall.infrastructure.agent.embedders import FakeEmbedder, RAGFakeEmbedder
from langchain_core.documents import Document
from tests.support import memory_store

POSTGRES_QUERY = "Что с postgres?"


def _docs(*pairs: tuple[str, str]) -> list[Document]:
    """pairs: (page_content, source)"""
    return [
        Document(page_content=text, metadata={"source": source})
        for text, source in pairs
    ]


@pytest.mark.asyncio
async def test_empty_store_search_returns_empty_list() -> None:
    store = memory_store()
    hits = await store.asimilarity_search(POSTGRES_QUERY)
    assert hits == []


@pytest.mark.asyncio
async def test_inmemory_areplace_all_replaces_previous_chunks() -> None:
    store = memory_store()
    await store.areplace_all(
        _docs(
            (
                "Postgres runs on the homelab host with exporter metrics.",
                "inventory.md",
            ),
        )
    )
    await store.areplace_all(
        _docs(
            ("Postgres connections fail and the exporter is down.", "postgres.md"),
            ("Restart postgres after checking logs.", "postgres.md"),
        )
    )
    hits = await store.asimilarity_search(POSTGRES_QUERY, k=10)
    assert hits
    assert all(h.metadata.get("source") == "postgres.md" for h in hits)


@pytest.mark.asyncio
async def test_inmemory_empty_areplace_all_clears_store() -> None:
    store = memory_store()
    await store.areplace_all(
        _docs(
            (
                "Postgres runs on the homelab host with exporter metrics.",
                "inventory.md",
            ),
        )
    )
    await store.areplace_all([])
    assert await store.asimilarity_search(POSTGRES_QUERY) == []


@pytest.mark.asyncio
async def test_postgres_question_retrieves_postgres_not_jellyfin() -> None:
    store = memory_store(RAGFakeEmbedder())
    await store.areplace_all(
        _docs(
            (
                "Postgres runs on the homelab host with exporter metrics.",
                "inventory.md",
            ),
            ("Traefik reverse proxy.", "inventory.md"),
            ("Postgres connections fail and the exporter is down.", "postgres.md"),
            ("Restart postgres after checking logs.", "postgres.md"),
            ("Jellyfin streams movies. Do not mention databases here.", "jellyfin.md"),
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


async def _knowledge_store():
    store = memory_store()
    await store.areplace_all(
        [
            Document(
                page_content="when",
                metadata={"source": "runbooks/a.md", "h2": "Когда"},
            ),
            Document(
                page_content="checks",
                metadata={"source": "runbooks/a.md", "h2": "Checks"},
            ),
            Document(
                page_content="other checks",
                metadata={"source": "runbooks/b.md", "h2": "Checks"},
            ),
            Document(page_content="hosts", metadata={"source": "inventory.md"}),
        ]
    )
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, {"when", "checks", "other checks", "hosts"}),
        ({"source": ["runbooks/a.md"]}, {"when", "checks"}),
        (
            {"source": ["runbooks/a.md", "runbooks/b.md"]},
            {"when", "checks", "other checks"},
        ),
        ({"source": ["runbooks/a.md"], "h2": ["Checks"]}, {"checks"}),
        ({"source": []}, set()),
        ({"source": ["runbooks/a.md"], "h2": []}, set()),
        ({"source": ["runbooks/missing.md"]}, set()),
        ({"unknown": ["x"]}, set()),
    ],
)
async def test_inmemory_aget_by_meta_filters(
    filters: dict[str, list[str]], expected: set[str]
) -> None:
    store = await _knowledge_store()
    docs = await store.aget_by_meta(filters)
    assert {doc.page_content for doc in docs} == expected
    assert all(doc.id for doc in docs)


@pytest.mark.asyncio
async def test_inmemory_aget_by_meta_returns_copies_of_metadata() -> None:
    store = await _knowledge_store()
    first = await store.aget_by_meta({"h2": ["Когда"]})
    first[0].metadata["h2"] = "changed"
    again = await store.aget_by_meta({"h2": ["Когда"]})
    assert [doc.page_content for doc in again] == ["when"]


def test_inmemory_store_implements_application_protocol() -> None:
    assert isinstance(memory_store(), VectorStore)
