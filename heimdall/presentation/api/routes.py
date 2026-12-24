import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, BackgroundTasks, HTTPException, Response
from fastapi.responses import StreamingResponse

from heimdall.application.exceptions import RunNotWaiting, UnknownRun
from heimdall.application.models import RunEvent, TaskResult

from .deps import DecideDep, InvestigateDep, LoggerDep, ResumeDep, SchedulerDep
from .models import AskBody, ResumeBody

router = APIRouter()


def _sse(event: RunEvent) -> bytes:
    payload: dict[str, object] = {"text": event.text}
    if event.run_id is not None:
        payload["run_id"] = event.run_id
    if event.action is not None:
        payload["action"] = {
            "tool": event.action.tool,
            "target": event.action.target,
            "reason": event.action.reason,
            "risk": event.action.risk,
        }
    return (
        f"event: {event.type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    ).encode()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/v1/ingest", status_code=202)
async def ingest_knowledge(
    scheduler: SchedulerDep,
    logger: LoggerDep,
    bg_tasks: BackgroundTasks,
) -> dict[str, str]:
    task_id = scheduler.enqueue_ingest()
    bg_tasks.add_task(logger.info, "ingest queued task_id={}", task_id)
    return {"task_id": task_id}


@router.get("/v1/ingest/{task_id}")
async def ingest_status(
    task_id: str,
    scheduler: SchedulerDep,
    logger: LoggerDep,
) -> TaskResult:
    status = scheduler.get_ingest_status(task_id)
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
    investigate: InvestigateDep,
    decide: DecideDep,
    logger: LoggerDep,
) -> StreamingResponse:

    async def event_stream() -> AsyncIterator[bytes]:
        run_id: str | None = None
        try:
            async for event in investigate(body.question):
                if event.run_id is not None:
                    run_id = event.run_id
                yield _sse(event)
        except asyncio.CancelledError:
            logger.warning(
                "ask cancelled by client question={!r} run_id={}",
                body.question,
                run_id,
            )
            if run_id is not None:
                await decide(run_id, False)
            raise

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/v1/resume/{run_id}")
async def resume(
    run_id: str,
    body: ResumeBody,
    resume_run: ResumeDep,
    logger: LoggerDep,
) -> StreamingResponse:
    events = resume_run(run_id, body.decision)
    try:
        # The status code is fixed once the stream opens, so take one event first.
        first = await anext(events)
    except UnknownRun as exc:
        logger.warning("resume unknown run_id={}", run_id)
        raise HTTPException(status_code=404, detail="unknown run") from exc
    except RunNotWaiting as exc:
        logger.warning("resume not_waiting run_id={}", run_id)
        raise HTTPException(status_code=409, detail="not waiting") from exc

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            yield _sse(first)
            async for event in events:
                yield _sse(event)
        except asyncio.CancelledError:
            logger.warning("resume cancelled by client run_id={}", run_id)
            raise

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/v1/runs/{run_id}/resume", status_code=204)
async def resume_run(
    run_id: str,
    body: ResumeBody,
    decide: DecideDep,
    logger: LoggerDep,
) -> Response:
    result = await decide(run_id, body.decision)
    if result == "unknown":
        logger.warning("resume unknown run_id={}", run_id)
        raise HTTPException(status_code=404, detail="unknown run")
    if result == "not_waiting":
        logger.warning("resume not_waiting run_id={}", run_id)
        raise HTTPException(status_code=409, detail="not waiting")
    logger.debug("resume ok run_id={} decision={}", run_id, body.decision)
    return Response(status_code=204)
