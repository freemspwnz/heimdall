from typing import Literal

from ..protocols import Graph


class Decide:
    def __init__(self, graph: Graph) -> None:
        self._graph = graph

    async def __call__(
        self, run_id: str, accepted: bool
    ) -> Literal["unknown", "not_waiting", "ok"]:
        return await self._graph.decide(run_id, accepted)
