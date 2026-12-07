from collections.abc import AsyncIterator

from ..models import RunEvent
from ..protocols import Graph


class Investigate:
    def __init__(self, graph: Graph) -> None:
        self._graph = graph

    async def __call__(self, question: str) -> AsyncIterator[RunEvent]:
        async for event in self._graph.start(question):
            yield event
