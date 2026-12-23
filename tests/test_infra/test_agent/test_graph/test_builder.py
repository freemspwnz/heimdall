import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph import build_graph
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.agent.stores import PGVectorStore
from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore as LCInMemoryVectorStore
from langchain_core.vectorstores import VectorStore as LCVectorStore
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from tests.graph_factory import build_test_graph
from tests.support import (
    FakeDocker,
    FakeLoki,
    FakeVictoriaMetrics,
    SilentLogger,
    memory_store,
)

BUILDER = "heimdall.infrastructure.agent.graph.builder"


class _Encoder(BaseCrossEncoder):
    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        return [0.0 for _ in text_pairs]


class _NoLookupStore(LCInMemoryVectorStore):
    async def areplace_all(self, documents: list[Document]) -> list[str]:
        return await self.aadd_documents(documents)


async def _build(monkeypatch: pytest.MonkeyPatch, store: LCVectorStore) -> None:
    monkeypatch.setattr(f"{BUILDER}.build_gigachat", lambda *_: FakeChatModel([]))
    monkeypatch.setattr(f"{BUILDER}.build_cross_encoder", lambda *_: _Encoder())
    settings: Any = SimpleNamespace(
        checkpoint_path=":memory:",
        docker_host="unix:///var/run/docker.sock",
        loki_url="http://loki",
        victoriametrics_url="http://vm",
    )
    async with build_graph(
        settings,
        store,
        FakeEmbedder(),
        asyncio.Semaphore(1),
        MagicMock(),
        MagicMock(),
        SilentLogger(),
    ):
        pass


@pytest.mark.asyncio
async def test_build_graph_rejects_store_without_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError, match="_NoLookupStore"):
        await _build(monkeypatch, _NoLookupStore(FakeEmbedder()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "store",
    [
        memory_store(),
        PGVectorStore(MagicMock(), HybridSearchConfig(), SilentLogger()),
    ],
    ids=["memory", "pgvector"],
)
async def test_build_graph_accepts_project_stores(
    monkeypatch: pytest.MonkeyPatch, store: LCVectorStore
) -> None:
    await _build(monkeypatch, store)


@pytest.mark.asyncio
async def test_test_graph_factory_rejects_store_without_lookup() -> None:
    with pytest.raises(TypeError, match="_NoLookupStore"):
        await build_test_graph(
            store=_NoLookupStore(FakeEmbedder()),
            embedder=FakeEmbedder(),
            chat=FakeChatModel([]),
            docker=FakeDocker(),
            loki=FakeLoki(),
            vm=FakeVictoriaMetrics(),
            logger=SilentLogger(),
        )
