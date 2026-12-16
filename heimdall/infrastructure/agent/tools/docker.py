import json
from urllib.parse import quote

from heimdall.application.protocols import HttpClient, Logger

from ...constants import NEVER_RESTART
from .results import (
    ContainerInfo,
    DockerInspectResult,
    DockerLogsResult,
    DockerPsResult,
    DockerRestartResult,
)
from .utils import guard, http_fail, log_tool, timeout, truncate_payload


class Docker:
    _ENGINE_BASE = "http://localhost"

    def __init__(self, docker_host: str, http: HttpClient, logger: Logger) -> None:
        self._docker_host = docker_host
        self._http = http
        self._logger = logger.bind(module=self.__class__.__name__)

    async def ps(self) -> DockerPsResult:
        async def _run() -> DockerPsResult:
            url = self._engine_url("/containers/json")
            async with self._http.get(
                url, params={"all": "1"}, timeout=timeout()
            ) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return http_fail(DockerPsResult, resp.status, text)
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError as exc:
                    return DockerPsResult(ok=False, error=str(exc))
                if not isinstance(parsed, list):
                    return DockerPsResult(
                        ok=False, error="unexpected docker ps payload"
                    )

                containers = [
                    info
                    for item in parsed
                    if (info := self._parse_ps_item(item)) is not None
                ]
                unhealthy = sum(1 for c in containers if c.health == "unhealthy")
                summary = f"{len(containers)} containers"
                if unhealthy:
                    summary += f", {unhealthy} unhealthy"
                return DockerPsResult(ok=True, summary=summary, containers=containers)

        result = await guard(DockerPsResult, _run)
        log_tool(self._logger, "docker_ps", result)
        return result

    async def inspect(self, container: str) -> DockerInspectResult:
        async def _run() -> DockerInspectResult:
            url = self._engine_url(
                f"/containers/{self._container_segment(container)}/json"
            )
            async with self._http.get(url, timeout=timeout()) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return http_fail(
                        DockerInspectResult,
                        resp.status,
                        text,
                        container=container,
                    )
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError as exc:
                    return DockerInspectResult(
                        ok=False,
                        container=container,
                        error=str(exc),
                    )
                if not isinstance(parsed, dict):
                    return DockerInspectResult(
                        ok=False,
                        container=container,
                        error="unexpected docker inspect payload",
                    )
                return self._parse_inspect(container, parsed)

        result = await guard(DockerInspectResult, _run)
        log_tool(self._logger, "docker_inspect", result, container=container)
        return result

    @staticmethod
    def _parse_inspect(
        container: str, parsed: dict[str, object]
    ) -> DockerInspectResult:
        state = parsed.get("State")
        state_d = state if isinstance(state, dict) else {}

        status = state_d.get("Status")
        status_s = status if isinstance(status, str) else ""

        health = None
        health_block = state_d.get("Health")
        if isinstance(health_block, dict):
            hs = health_block.get("Status")
            if isinstance(hs, str):
                health = hs

        exit_code = state_d.get("ExitCode")
        exit_i = (
            exit_code
            if isinstance(exit_code, int) and not isinstance(exit_code, bool)
            else 0
        )

        oom = state_d.get("OOMKilled")
        oom_b = oom if isinstance(oom, bool) else False

        restart = parsed.get("RestartCount")
        restart_i = (
            restart if isinstance(restart, int) and not isinstance(restart, bool) else 0
        )

        started = state_d.get("StartedAt")
        started_s = started if isinstance(started, str) else ""

        finished = state_d.get("FinishedAt")
        finished_s = finished if isinstance(finished, str) else ""

        err = state_d.get("Error")
        error_message = err if isinstance(err, str) and err else None

        raw_name = parsed.get("Name")
        if isinstance(raw_name, str) and raw_name:
            container = raw_name.lstrip("/")

        parts = [container, status_s or "?"]
        if health:
            parts.append(f"health={health}")
        parts.append(f"restarts={restart_i}")
        if oom_b:
            parts.append("oom")
        if error_message:
            parts.append(f"error={error_message}")

        return DockerInspectResult(
            ok=True,
            container=container,
            summary=", ".join(parts),
            status=status_s,
            health=health,
            exit_code=exit_i,
            oom_killed=oom_b,
            restart_count=restart_i,
            started_at=started_s,
            finished_at=finished_s,
            error_message=error_message,
        )

    async def logs(self, container: str, tail: int = 100) -> DockerLogsResult:
        async def _run() -> DockerLogsResult:
            url = self._engine_url(
                f"/containers/{self._container_segment(container)}/logs"
            )
            params = {"stdout": "1", "stderr": "1", "tail": str(tail)}
            async with self._http.get(url, params=params, timeout=timeout()) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    return http_fail(
                        DockerLogsResult,
                        resp.status,
                        text,
                        container=container,
                        tail=tail,
                    )
                raw = await resp.read()
                lines = truncate_payload(self._logs_text(raw))
                summary = f"{container}: last {tail} lines"
                if not lines.strip():
                    summary += ", empty"
                return DockerLogsResult(
                    ok=True,
                    container=container,
                    tail=tail,
                    summary=summary,
                    lines=lines,
                )

        result = await guard(DockerLogsResult, _run)
        log_tool(self._logger, "docker_logs", result, container=container, tail=tail)
        return result

    async def restart(self, container: str) -> DockerRestartResult:
        if not container or container in NEVER_RESTART:
            result = DockerRestartResult(
                ok=False,
                container=container or "",
                error=f"{container} restart is forbidden",
            )
            log_tool(self._logger, "docker_restart", result, container=container or "")
            return result

        async def _run() -> DockerRestartResult:
            url = self._engine_url(
                f"/containers/{self._container_segment(container)}/restart"
            )
            async with self._http.post(url, timeout=timeout()) as resp:
                text = await resp.text()
                if resp.status not in (200, 204):
                    return http_fail(
                        DockerRestartResult,
                        resp.status,
                        text,
                        container=container,
                    )
                return DockerRestartResult(
                    ok=True,
                    container=container,
                    summary=f"{container}: restart requested",
                )

        result = await guard(DockerRestartResult, _run)
        log_tool(self._logger, "docker_restart", result, container=container)
        return result

    @staticmethod
    def _parse_ps_item(item: object) -> ContainerInfo | None:
        if not isinstance(item, dict):
            return None
        names = item.get("Names")
        container = ""
        if isinstance(names, list) and names and isinstance(names[0], str):
            container = names[0].lstrip("/")
        if not container:
            return None

        state = item.get("State")
        status = state if isinstance(state, str) else ""
        # Status в list API — человекочитаемый "Up 6 days (healthy)"
        detail = item.get("Status")
        health = Docker._health_from_status(detail if isinstance(detail, str) else "")

        image = item.get("Image")
        return ContainerInfo(
            container=container,
            status=status or (detail if isinstance(detail, str) else "") or "unknown",
            health=health,
            image=image if isinstance(image, str) else None,
        )

    @staticmethod
    def _health_from_status(status: str) -> str | None:
        lower = status.lower()
        if "(healthy)" in lower:
            return "healthy"
        if "(unhealthy)" in lower:
            return "unhealthy"
        if "(health: starting)" in lower:
            return "starting"
        return None

    def _logs_text(self, raw: bytes) -> str:
        if self._looks_multiplexed(raw):
            return self._demux_logs(raw)
        return raw.decode("utf-8", errors="replace")

    def _engine_url(self, path: str) -> str:
        return f"{self._ENGINE_BASE}{path}"

    @staticmethod
    def _looks_multiplexed(raw: bytes) -> bool:
        if len(raw) < 8:
            return False
        if raw[0] not in (1, 2):
            return False
        if raw[1:4] != b"\x00\x00\x00":
            return False
        size = int.from_bytes(raw[4:8], "big")
        return 8 + size <= len(raw)

    @staticmethod
    def _demux_logs(raw: bytes) -> str:
        chunks: list[bytes] = []
        offset = 0
        while offset + 8 <= len(raw):
            size = int.from_bytes(raw[offset + 4 : offset + 8], "big")
            start = offset + 8
            end = start + size
            if end > len(raw):
                break
            chunks.append(raw[start:end])
            offset = end
        if not chunks:
            return raw.decode("utf-8", errors="replace")
        return b"".join(chunks).decode("utf-8", errors="replace")

    @staticmethod
    def _container_segment(container: str) -> str:
        return quote(container, safe="")
