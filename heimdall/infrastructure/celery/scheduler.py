from celery.result import AsyncResult

from heimdall.application.models import TaskResult

from .app import app
from .tasks import ingest_knowledge


class CeleryScheduler:
    def enqueue_ingest(self) -> str:
        return ingest_knowledge.delay().id

    def get_ingest_status(self, task_id: str) -> TaskResult:
        result: AsyncResult[int] = AsyncResult(task_id, app=app)
        state = result.state
        if state == "SUCCESS":
            count = result.result  # int из task
            if isinstance(count, int):
                return TaskResult(task_id, "success", count=count)
            return TaskResult(task_id, "failure", error=f"unexpected result: {count!r}")
        if state == "FAILURE":
            return TaskResult(task_id, "failure", error=str(result.result))
        if state == "STARTED":
            return TaskResult(task_id, "started")
        return TaskResult(task_id, "pending")
