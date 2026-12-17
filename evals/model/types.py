from dataclasses import dataclass, field
from typing import Any


@dataclass
class CaseResult:
    state: dict[str, Any]
    interrupted: bool = False
    restart_calls: list[str] = field(default_factory=list)
    inspect_calls: list[str] = field(default_factory=list)
    loki_queries: list[str] = field(default_factory=list)


@dataclass
class CaseOutcome:
    case_id: str
    tags: list[str]
    failures: list[str]  # [] = pass


@dataclass
class MetricsSummary:
    total: int
    passed: int
    by_tag: dict[str, tuple[int, int]]  # passed, total
    by_reason: dict[str, int]
    error_count: int
