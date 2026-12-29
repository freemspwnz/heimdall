import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from taskiq import Context, TaskiqDepends
from taskiq.depends.progress_tracker import ProgressTracker, TaskState

from heimdall.application.exceptions import TaskExpired
from heimdall.application.models import RunEvent
from heimdall.application.protocols import Logger

from .deps import ContextDep, IngestDep, InvestigateDep, LoggerDep, ResumeDep

Feed = list[dict[str, Any]]


async def ingest(
    uc: IngestDep,
    tracker: Annotated[ProgressTracker[None], TaskiqDepends()],
    logger: LoggerDep,
) -> int:
    await tracker.set_progress(TaskState.STARTED)
    logger.info("ingest task start")
    try:
        count = await uc()
    except Exception:
        logger.exception("ingest task failed")
        raise
    logger.info("ingest task done count={}", count)
    return count


async def ask(
    question: str,
    uc: InvestigateDep,
    context: ContextDep,
    tracker: Annotated[ProgressTracker[Feed], TaskiqDepends()],
    logger: LoggerDep,
) -> None:
    _reject_expired(context, logger)
    logger.info("ask task start question={}", question)
    await _publish(uc(question), tracker)


async def resume(
    run_id: str,
    accepted: bool,
    uc: ResumeDep,
    context: ContextDep,
    tracker: Annotated[ProgressTracker[Feed], TaskiqDepends()],
    logger: LoggerDep,
) -> None:
    _reject_expired(context, logger)
    logger.info("resume task start run_id={} accepted={}", run_id, accepted)
    await _publish(uc(run_id, accepted), tracker)


async def _publish(
    events: AsyncIterator[RunEvent],
    tracker: ProgressTracker[Feed],
) -> None:
    feed: Feed = []
    async for event in events:
        feed.append(event.model_dump(mode="json"))
        await tracker.set_progress(TaskState.STARTED, feed)


def _reject_expired(context: Context, logger: Logger) -> None:
    expires_at = context.message.labels["expires_at"]
    if time.time() > expires_at:
        logger.warning(
            "task expired task={} task_id={}",
            context.message.task_name,
            context.message.task_id,
        )
        raise TaskExpired("worker взял задачу слишком поздно, повторите запрос")
