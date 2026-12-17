import pytest

from evals.model.runner import EvalsRunner


@pytest.mark.asyncio
async def test_offline_evals() -> None:
    await EvalsRunner("offline").run()


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_evals() -> None:
    await EvalsRunner("live").run()
