from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from heimdall.application.protocols import Docker

from ..prompts import VERIFY_SYSTEM
from ..state import GraphState, StateUpdate
from .utils import (
    _context,
    _facts_block,
    _final_report,
    _observation_dict,
    _text,
)


class verify:
    def __init__(self, chat: BaseChatModel, docker: Docker) -> None:
        self._chat = chat
        self._docker = docker

    async def __call__(self, state: GraphState) -> StateUpdate:
        action = state.get("proposed_action") or {}
        target = _text(action.get("target"))
        observations = list(state.get("observations") or [])
        if target:
            observations.append(_observation_dict(await self._docker.inspect(target)))
            observations.append(_observation_dict(await self._docker.logs(target)))
        response = await self._chat.ainvoke(
            [
                SystemMessage(content=VERIFY_SYSTEM),
                HumanMessage(content=self._verify_context(state, observations)),
            ],
            config={"tags": ["verify"], "metadata": {"node": "verify"}},
        )
        content = response.content if isinstance(response.content, str) else str(response.content or "")
        report = _text(content) or _text(state.get("report"))
        return {
            "observations": observations,
            "report": _final_report(state, report, observations),
        }

    @staticmethod
    def _verify_context(
        state: GraphState,
        observations: list[dict[str, object]],
    ) -> str:
        context = _context(state, observations)
        execution = state.get("execution_result")
        if execution is None:
            return context
        result = _facts_block([execution])
        return f"{context}\n\nРезультат команды:\n{result}"  # noqa: RUF001
