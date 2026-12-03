from dataclasses import dataclass
from typing import Literal

from heimdall.domain.models import Action


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, object]


RunEventType = Literal["status", "busy", "hitl", "report", "error"]


@dataclass(frozen=True)
class RunEvent:
    type: RunEventType
    text: str = ""
    run_id: str | None = None
    action: Action | None = None
