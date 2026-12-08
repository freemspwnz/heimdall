from langchain_core.tools import BaseTool, tool

from heimdall.domain.models import Observation

from .docker import Docker
from .loki import Loki
from .victoriametrics import VictoriaMetrics

LOKI_QUERY = "loki_query"
VM_QUERY = "vm_query"
DOCKER_PS = "docker_ps"
DOCKER_INSPECT = "docker_inspect"
DOCKER_LOGS = "docker_logs"


def build_read_tools(docker: Docker, loki: Loki, vm: VictoriaMetrics) -> list[BaseTool]:
    @tool
    async def loki_query(query: str, since: str = "15m") -> Observation:
        """Прочитать логи из Loki по запросу LogQL."""
        return await loki.query(query, since=since)

    @tool
    async def vm_query(query: str) -> Observation:
        """Прочитать метрики из VictoriaMetrics по запросу MetricsQL."""
        return await vm.query(query)

    @tool
    async def docker_ps() -> Observation:
        """Список контейнеров и их состояние."""
        return await docker.ps()

    @tool
    async def docker_inspect(name: str) -> Observation:
        """Подробное состояние одного контейнера."""
        return await docker.inspect(name)

    @tool
    async def docker_logs(name: str, tail: int = 100) -> Observation:
        """Хвост логов одного контейнера."""
        return await docker.logs(name, tail=tail)

    return [loki_query, vm_query, docker_ps, docker_inspect, docker_logs]
