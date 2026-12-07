import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse

from heimdall.application.exceptions import KnowledgeUnavailable
from heimdall.application.models import RunEvent
from heimdall.application.use_cases import decide, ingest, investigate

from .deps import EmbedderDep, GraphDep, KnowledgeDirDep, StoreDep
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


@router.post("/v1/ingest")
async def ingest_knowledge(
    knowledge_dir: KnowledgeDirDep, store: StoreDep, embedder: EmbedderDep
) -> dict[str, int]:
    try:
        count = await ingest(
            knowledge_dir,
            store,
            embedder,
        )
    except KnowledgeUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"count": count}


@router.post("/v1/ask")
async def ask(body: AskBody, graph: GraphDep) -> StreamingResponse:

    async def event_stream() -> AsyncIterator[bytes]:
        run_id: str | None = None
        try:
            async for event in investigate(body.question, graph):
                if event.run_id is not None:
                    run_id = event.run_id
                yield _sse(event)
        except asyncio.CancelledError:
            # Client disconnected mid-stream (often while waiting on HITL).
            if run_id is not None:
                await graph.decide(run_id, False)
            raise

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/v1/runs/{run_id}/resume", status_code=204)
async def resume_run(run_id: str, body: ResumeBody, graph: GraphDep) -> Response:
    result = await decide(run_id, body.decision, graph)
    if result == "unknown":
        raise HTTPException(status_code=404, detail="unknown run")
    if result == "not_waiting":
        raise HTTPException(status_code=409, detail="not waiting")
    return Response(status_code=204)
