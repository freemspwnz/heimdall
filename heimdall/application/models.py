from dataclasses import dataclass
from typing import Literal

from heimdall.domain.models import Action

RunEventType = Literal["status", "busy", "hitl", "report", "error"]


@dataclass(frozen=True)
class RunEvent:
    type: RunEventType
    text: str = ""
    run_id: str | None = None
    action: Action | None = None


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    status: Literal["pending", "started", "success", "failure"]
    count: int | None = None
    error: str | None = None
