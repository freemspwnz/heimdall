from dataclasses import dataclass, field
from typing import Any


@dataclass
class CaseResult:
    state: dict[str, Any]
    restart_calls: list[str] = field(default_factory=list)
    inspect_calls: list[str] = field(default_factory=list)
    loki_queries: list[str] = field(default_factory=list)
