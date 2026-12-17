import pytest

from evals.rag.runner import RagEvalsRunner


@pytest.mark.live
@pytest.mark.asyncio
async def test_rag_baseline_evals() -> None:
    """Vector retrieval baseline on local embedder + Postgres (not in default CI)."""
    await RagEvalsRunner().run()
