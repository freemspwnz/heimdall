from dataclasses import asdict

from langchain_core.messages import HumanMessage, SystemMessage

from heimdall.application.protocols import ChatModel, Docker

from ..prompts import VERIFY_SYSTEM
from ..state import GraphState, StateUpdate
from .utils import _context, _final_report, _text


class verify:
    def __init__(self, chat: ChatModel, docker: Docker) -> None:
        self._chat = chat
        self._docker = docker

    async def __call__(self, state: GraphState) -> StateUpdate:
        action = state.get("proposed_action") or {}
        target = _text(action.get("target"))
        observations = list(state.get("observations") or [])
        if target:
            observations.append(asdict(await self._docker.inspect(target)))
            observations.append(asdict(await self._docker.logs(target)))
        response = await self._chat.ainvoke(
            [
                SystemMessage(content=VERIFY_SYSTEM),
                HumanMessage(content=_context(state, "verify", observations)),
            ],
            config={"tags": ["verify"], "metadata": {"node": "verify"}},
        )
        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content or "")
        )
        report = _text(content) or _text(state.get("report"))
        return {
            "observations": observations,
            "report": _final_report(state, report, observations),
        }
