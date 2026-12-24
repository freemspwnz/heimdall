from collections.abc import AsyncIterator
from typing import Protocol

from ..models import RunEvent


class Graph(Protocol):
    def start(
        self,
        question: str,
    ) -> AsyncIterator[RunEvent]: ...

    def resume(
        self,
        run_id: str,
        accepted: bool,
    ) -> AsyncIterator[RunEvent]: ...
