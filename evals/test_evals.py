import pytest
from evals.runner import EvalsRunner


@pytest.mark.asyncio
async def test_offline_evals() -> None:
    await EvalsRunner().run()
