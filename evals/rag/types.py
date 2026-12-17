from dataclasses import dataclass, field


@dataclass
class RagCaseDetail:
    case_id: str
    tags: list[str]
    failures: list[str]
    question: str
    sources: list[str] = field(default_factory=list)
    first_hit: int | None = None
    latency_ms: float | None = None
