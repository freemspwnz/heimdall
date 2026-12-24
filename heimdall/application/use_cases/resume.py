from collections.abc import AsyncIterator

from ..models import RunEvent
from ..protocols import Graph


class Resume:
    def __init__(self, graph: Graph) -> None:
        self._graph = graph

    def __call__(self, run_id: str, accepted: bool) -> AsyncIterator[RunEvent]:
        return self._graph.resume(run_id, accepted)
