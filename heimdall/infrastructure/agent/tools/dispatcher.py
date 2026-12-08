from dataclasses import replace

from langchain_core.messages import ToolCall
from langchain_core.tools import BaseTool
from langsmith import traceable

from heimdall.application.protocols import Logger
from heimdall.domain.models import Observation

from ...constants import LOG_LOOKBACK
from .docker import Docker
from .loki import Loki
from .registry import LOKI_QUERY, build_read_tools
from .victoriametrics import VictoriaMetrics


class Tools:
    def __init__(
        self,
        docker: Docker,
        loki: Loki,
        vm: VictoriaMetrics,
        logger: Logger,
    ) -> None:
        tools = build_read_tools(docker, loki, vm)
        self._by_name = {tool.name: tool for tool in tools}
        self._logger = logger

    @traceable(name="heimdall.tool", run_type="tool")
    async def __call__(self, call: ToolCall) -> Observation:
        name = call["name"]
        args = call["args"]
        tool = self._by_name.get(name)
        if tool is None:
            observation = Observation(
                source=name,
                ok=False,
                payload="",
                error=f"unknown tool: {name}",
            )
        else:
            raw = await tool.ainvoke(args)
            observation = self._stamp(
                raw,
                tool=name,
                target=self._to_str(args.get("name")),
                query=self._to_str(args.get("query")),
                since=(
                    self._to_str(args.get("since"))
                    or (LOG_LOOKBACK if name == LOKI_QUERY else "")
                ),
            )
        self._logger.info(self._observe_line(observation))
        self._logger.debug("observe body {}", self._observe_body(observation))
        return observation

    def as_list(self) -> list[BaseTool]:
        return list(self._by_name.values())

    @staticmethod
    def _to_str(value: object) -> str:
        return value if isinstance(value, str) else ""

    @staticmethod
    def _stamp(
        observation: Observation,
        *,
        tool: str,
        target: str = "",
        query: str = "",
        since: str = "",
    ) -> Observation:
        return replace(
            observation,
            tool=tool,
            target=target,
            query=query,
            since=since,
        )

    @staticmethod
    def _observe_line(observation: Observation) -> str:
        tool = observation.tool or observation.source or "?"
        parts = [f"observe {tool}"]
        for label, value in (
            ("name", observation.target),
            ("since", observation.since),
            ("query", observation.query),
        ):
            if value:
                parts.append(f"{label}={value}")
        flag = "ok" if observation.ok else "err"
        detail = observation.payload if observation.ok else (observation.error or "")
        head = detail.replace("\n", " ")[:160]
        return f"{' '.join(parts)} {flag} {head}".rstrip()

    @staticmethod
    def _observe_body(observation: Observation) -> str:
        if observation.ok:
            text = observation.payload
        else:
            text = f"ошибка: {observation.error}"
        return text.replace("\n", " ")
