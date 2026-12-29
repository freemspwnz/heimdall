import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from urllib.parse import urljoin

from heimdall.application.exceptions import IngestError
from heimdall.application.models import RunEvent
from heimdall.application.protocols import HttpClient, HttpResponse
from heimdall.infrastructure.aiohttp import build_timeout

# SSE ask and resume can run for minutes (GigaChat + tools)
_SSE_TIMEOUT = build_timeout(total=None, sock_connect=10)
_PROBE_TIMEOUT = build_timeout(total=5, sock_connect=5)
_INGEST_TIMEOUT = build_timeout(total=None, sock_connect=10)
_INGEST_STATUS_TIMEOUT = build_timeout(total=30, sock_connect=10)
_INGEST_POLL_INTERVAL = 2.0
_INGEST_POLL_TIMEOUT = 300.0


class AgentClient:
    def __init__(
        self,
        base_url: str,
        http: HttpClient,
    ) -> None:
        self._base_url = base_url.rstrip("/") + "/"
        self._http = http

    async def probe(self) -> None:
        url = urljoin(self._base_url, "health")
        async with self._http.get(url, timeout=_PROBE_TIMEOUT) as resp:
            resp.raise_for_status()

    async def ask(self, question: str) -> AsyncIterator[RunEvent]:
        url = urljoin(self._base_url, "v1/ask")
        async with self._http.post(
            url,
            json={"question": question},
            timeout=_SSE_TIMEOUT,
            headers={"Connection": "close"},
        ) as resp:
            resp.raise_for_status()
            async for event in self._iter_sse(resp):
                yield event

    async def resume(self, run_id: str, decision: bool) -> AsyncIterator[RunEvent]:
        url = urljoin(self._base_url, f"v1/resume/{run_id}")
        async with self._http.post(
            url,
            json={"decision": decision},
            timeout=_SSE_TIMEOUT,
            headers={"Connection": "close"},
        ) as resp:
            resp.raise_for_status()
            async for event in self._iter_sse(resp):
                yield event

    async def ingest(self, *, on_queued: Callable[[str], None] | None = None) -> int:
        task_id = await self._enqueue_ingest()
        if on_queued is not None:
            on_queued(task_id)
        return await self._wait_ingest(task_id)

    async def _enqueue_ingest(self) -> str:
        url = urljoin(self._base_url, "v1/ingest")
        async with self._http.post(
            url,
            timeout=_INGEST_TIMEOUT,
            headers={"Connection": "close"},
        ) as resp:
            if resp.status >= 400:
                raise IngestError(await self._response_detail(resp))
            payload = await resp.json()
            if not isinstance(payload, dict):
                raise IngestError("invalid ingest response payload")
            task_id = payload.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise IngestError("ingest response missing task_id")
            return task_id

    async def _wait_ingest(self, task_id: str) -> int:
        deadline = time.monotonic() + _INGEST_POLL_TIMEOUT
        while time.monotonic() < deadline:
            job = await self._get_ingest_status(task_id)
            if job["status"] == "success":
                count = job.get("count")
                if not isinstance(count, int):
                    raise IngestError("ingest success without count")
                return count
            if job["status"] == "failure":
                error = job.get("error")
                raise IngestError(
                    error if isinstance(error, str) and error else "ingest failed"
                )
            await asyncio.sleep(_INGEST_POLL_INTERVAL)
        raise IngestError(f"ingest timed out after {_INGEST_POLL_TIMEOUT:.0f}s")

    async def _get_ingest_status(self, task_id: str) -> dict[str, object]:
        url = urljoin(self._base_url, f"v1/ingest/{task_id}")
        async with self._http.get(
            url,
            timeout=_INGEST_STATUS_TIMEOUT,
            headers={"Connection": "close"},
        ) as resp:
            if resp.status >= 400:
                raise IngestError(await self._response_detail(resp))
            payload = await resp.json()
            if not isinstance(payload, dict):
                raise IngestError("invalid ingest status payload")
            return payload

    async def _iter_sse(self, resp: HttpResponse) -> AsyncIterator[RunEvent]:
        buffer = ""
        async for raw in resp.aiter_bytes():
            buffer += raw.decode("utf-8", errors="replace")
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                event = self._parse_sse_block(block)
                if event is not None:
                    yield event

    @staticmethod
    def _parse_sse_block(block: str) -> RunEvent | None:
        for line in block.splitlines():
            if line.startswith("data:"):
                return RunEvent.model_validate_json(line[len("data:") :].strip())
        return None

    @staticmethod
    async def _response_detail(resp: HttpResponse) -> str:
        try:
            payload = await resp.json(content_type=None)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            detail = payload.get("detail")
            if isinstance(detail, str) and detail:
                return detail
        reason = resp.reason or ""
        return reason or str(resp.status)
