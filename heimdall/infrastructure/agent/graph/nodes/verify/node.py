from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from heimdall.application.protocols import Logger

from ....tools import Docker
from ....tools.results import DockerInspectResult, DockerLogsResult, ToolResult
from ...context import verify_context
from ...state import GraphState, StateUpdate
from ...utils import _final_report, _text
from .prompts import VERIFY_SYSTEM


class verify:
    def __init__(self, chat: BaseChatModel, docker: Docker, logger: Logger) -> None:
        self._chat = chat
        self._docker = docker
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        action = state.get("proposed_action") or {}
        target = _text(action.get("target"))
        self._logger.info("verify target={}", target or "-")

        user = verify_context(state)
        post: list[ToolResult] = []
        if target:
            insp = await self._docker.inspect(target)
            logs = await self._docker.logs(target)
            post = [insp, logs]
            user = f"{user}\n\nПроверка после действия:\n{self._post_block(insp, logs)}"

        response = await self._chat.ainvoke(
            [
                SystemMessage(content=VERIFY_SYSTEM),
                HumanMessage(content=user),
            ],
            config={"tags": ["verify"], "metadata": {"node": "verify"}},
        )
        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content or "")
        )
        report = _text(content) or _text(state.get("report"))
        return {"report": _final_report(state, report, post=post)}

    def _post_block(self, insp: DockerInspectResult, logs: DockerLogsResult) -> str:
        return "\n\n".join(
            [
                self._format_result("docker_inspect", insp),
                self._format_result("docker_logs", logs),
            ]
        )

    @staticmethod
    def _format_result(tool: str, result: ToolResult) -> str:
        status = "ок" if result.ok else f"ошибка: {result.error or 'unknown'}"
        return f"[{tool}] {status}\n{result.for_model()}"
