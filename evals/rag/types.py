from dataclasses import dataclass, field


@dataclass
class RetrievalCaseResult:
    sources: list[str] = field(default_factory=list)
    first_hit: int | None = None
