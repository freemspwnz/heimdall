import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse

from heimdall.application.exceptions import (
    QueueManagerUnavailable,
    RunNotWaiting,
    UnknownRun,
)
from heimdall.application.models import RunEvent, TaskResult

from .deps import LoggerDep, QueueManagerDep
from .models import AskBody, ResumeBody
from .relay import RelayError, relay_run

router = APIRouter()


def _sse(event: RunEvent) -> bytes:
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n".encode()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/v1/ingest", status_code=202)
async def ingest_knowledge(
    queue_manager: QueueManagerDep,
    logger: LoggerDep,
    bg_tasks: BackgroundTasks,
) -> dict[str, str]:
    task_id = await queue_manager.enqueue_ingest()
    bg_tasks.add_task(logger.info, "ingest queued task_id={}", task_id)
    return {"task_id": task_id}


@router.get("/v1/ingest/{task_id}")
async def ingest_status(
    task_id: str,
    queue_manager: QueueManagerDep,
    logger: LoggerDep,
) -> TaskResult:
    status = await queue_manager.get_status(task_id)
    if status.status == "failure":
        logger.warning(
            "ingest status task_id={} status=failure error={}",
            task_id,
            status.error,
        )
    elif status.status == "success":
        logger.debug(
            "ingest status task_id={} status=success count={}",
            task_id,
            status.count,
        )
    elif status.status == "started":
        logger.debug("ingest status task_id={} status=started", task_id)
    else:
        logger.debug("ingest status task_id={} status=pending", task_id)
    return status


@router.post("/v1/ask")
async def ask(
    body: AskBody,
    queue_manager: QueueManagerDep,
    logger: LoggerDep,
) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[bytes]:
        run_id: str | None = None
        try:
            task_id = await queue_manager.enqueue_ask(body.question)
            logger.info("ask queued task_id={}", task_id)
            async for event in relay_run(queue_manager, task_id):
                if event.run_id is not None:
                    run_id = event.run_id
                yield _sse(event)
        except (RelayError, QueueManagerUnavailable) as exc:
            logger.warning("ask relay failed run_id={} error={}", run_id, exc)
            yield _sse(RunEvent(type="error", text=str(exc), run_id=run_id))
        except asyncio.CancelledError:
            logger.warning(
                "ask cancelled by client question={!r} run_id={}",
                body.question,
                run_id,
            )
            raise

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/v1/resume/{run_id}")
async def resume(
    run_id: str,
    body: ResumeBody,
    queue_manager: QueueManagerDep,
    logger: LoggerDep,
) -> StreamingResponse:
    task_id = await queue_manager.enqueue_resume(run_id, body.decision)
    logger.info("resume queued task_id={} run_id={}", task_id, run_id)
    events = relay_run(queue_manager, task_id)
    try:
        first = await anext(events)
    except UnknownRun as exc:
        logger.warning("resume unknown run_id={}", run_id)
        raise HTTPException(status_code=404, detail="unknown run") from exc
    except RunNotWaiting as exc:
        logger.warning("resume not_waiting run_id={}", run_id)
        raise HTTPException(status_code=409, detail="not waiting") from exc
    except (RelayError, QueueManagerUnavailable) as exc:
        logger.warning("resume relay failed run_id={} error={}", run_id, exc)
        raise HTTPException(status_code=503, detail="worker unavailable") from exc

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            yield _sse(first)
            async for event in events:
                yield _sse(event)
        except (RelayError, QueueManagerUnavailable) as exc:
            logger.warning("resume relay failed run_id={} error={}", run_id, exc)
            yield _sse(RunEvent(type="error", text=str(exc), run_id=run_id))
        except asyncio.CancelledError:
            logger.warning("resume cancelled by client run_id={}", run_id)
            raise

    return StreamingResponse(event_stream(), media_type="text/event-stream")
