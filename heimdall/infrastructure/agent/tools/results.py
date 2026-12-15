from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Общий artifact любого read/execute tool."""

    ok: bool
    summary: str = ""
    error: str | None = None

    def for_model(self) -> str:
        """Текст в ToolMessage.content для LLM."""
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        return self.summary or "ok"


class ContainerInfo(BaseModel):
    container: str
    status: str
    health: str | None = None
    image: str | None = None


class DockerPsResult(ToolResult):
    containers: list[ContainerInfo] = Field(default_factory=list)

    def for_model(self) -> str:
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        if not self.containers:
            return self.summary or "нет контейнеров"
        lines = [
            f"{c.container}: {c.status}"
            + (f", health={c.health}" if c.health else "")
            + (f", image={c.image}" if c.image else "")
            for c in self.containers
        ]
        body = "\n".join(lines)
        if self.summary:
            return f"{self.summary}\n{body}"
        return body


class DockerInspectResult(ToolResult):
    container: str = ""
    status: str = ""
    health: str | None = None
    exit_code: int = 0
    oom_killed: bool = False
    restart_count: int = 0
    started_at: str = ""
    finished_at: str = ""
    error_message: str | None = None

    def for_model(self) -> str:
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        if self.summary:
            return self.summary
        parts = [self.container or "?", self.status or "?"]
        if self.health:
            parts.append(f"health={self.health}")
        if self.restart_count:
            parts.append(f"restarts={self.restart_count}")
        return ", ".join(parts)


class DockerLogsResult(ToolResult):
    container: str = ""
    tail: int = 100
    lines: str = ""

    def for_model(self) -> str:
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        head = self.summary or f"{self.container}: last {self.tail} lines"
        if self.lines:
            return f"{head}\n{self.lines}"
        return head


class DockerRestartResult(ToolResult):
    container: str = ""


class LokiQueryResult(ToolResult):
    container: str = ""
    filter: str = ""
    since: str = "15m"
    query: str = ""  # итоговый LogQL
    lines: str = ""
    stream_count: int | None = None

    def for_model(self) -> str:
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        head = self.summary or f"loki {self.container} since={self.since}"
        if self.lines:
            return f"{head}\n{self.lines}"
        return head


class MetricsQueryResult(ToolResult):
    query: str = ""  # итоговый MetricsQL
    job: str = ""
    series: str = ""

    def for_model(self) -> str:
        if not self.ok:
            return f"ошибка: {self.error or 'unknown'}"
        head = self.summary or f"metrics {self.query}"
        if self.series:
            return f"{head}\n{self.series}"
        return head
