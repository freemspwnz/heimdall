from typing import Literal

from pydantic import BaseModel

from heimdall.domain.models import Action


class RunEvent(BaseModel):
    type: Literal["status", "hitl", "report", "error"]
    text: str = ""
    run_id: str | None = None
    action: Action | None = None


class TaskResult(BaseModel):
    task_id: str
    status: Literal["pending", "started", "success", "failure"]
    count: int | None = None
    error: str | None = None
    reason: Literal["unknown_run", "not_waiting", "other"] | None = None
