from langchain_core.tools import BaseTool, BaseToolkit, tool

from .docker import Docker
from .loki import Loki
from .results import (
    DockerInspectResult,
    DockerLogsResult,
    DockerPsResult,
    LokiQueryResult,
    MetricsQueryResult,
)
from .victoriametrics import VictoriaMetrics

LOKI_QUERY = "loki_query"
VM_QUERY = "vm_query"
DOCKER_PS = "docker_ps"
DOCKER_INSPECT = "docker_inspect"
DOCKER_LOGS = "docker_logs"


class ReadToolkit(BaseToolkit):
    def __init__(self, docker: Docker, loki: Loki, vm: VictoriaMetrics) -> None:
        self._tools: list[BaseTool] = self._build_tools(docker, loki, vm)

    def get_tools(self) -> list[BaseTool]:
        return self._tools

    @staticmethod
    def _build_tools(docker: Docker, loki: Loki, vm: VictoriaMetrics) -> list[BaseTool]:
        @tool(response_format="content_and_artifact")
        async def loki_query(
            container: str,
            filter: str = "",
            since: str = "15m",
        ) -> tuple[str, LokiQueryResult]:
            """
            Логи контейнера из Loki. filter — опциональный LogQL после селектора,
            напр. |= \"FATAL\".
            """
            res = await loki.query(container, filter=filter, since=since)
            return res.for_model(), res

        @tool(response_format="content_and_artifact")
        async def vm_query(
            query: str = "",
            job: str = "",
        ) -> tuple[str, MetricsQueryResult]:
            """
            Метрики из VictoriaMetrics. query — метрика/MetricsQL;
            job — лейбл scrape job (напр. traefik). Нужен хотя бы один.
            """
            res = await vm.query(query=query, job=job)
            return res.for_model(), res

        @tool(response_format="content_and_artifact")
        async def docker_ps() -> tuple[str, DockerPsResult]:
            """Список контейнеров и их состояние."""
            res = await docker.ps()
            return res.for_model(), res

        @tool(response_format="content_and_artifact")
        async def docker_inspect(container: str) -> tuple[str, DockerInspectResult]:
            """Подробное состояние одного контейнера."""
            res = await docker.inspect(container)
            return res.for_model(), res

        @tool(response_format="content_and_artifact")
        async def docker_logs(
            container: str, tail: int = 100
        ) -> tuple[str, DockerLogsResult]:
            """Хвост логов одного контейнера."""
            res = await docker.logs(container, tail=tail)
            return res.for_model(), res

        return [loki_query, vm_query, docker_ps, docker_inspect, docker_logs]
