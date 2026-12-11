from dataclasses import asdict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ....tools import DOCKER_INSPECT, Docker
from ...state import GraphState, StateUpdate
from ...utils import _final_report, _text
from ..context import context
from .prompts import VERIFY_SYSTEM


class verify:
    def __init__(self, chat: BaseChatModel, docker: Docker) -> None:
        self._chat = chat
        self._docker = docker

    async def __call__(self, state: GraphState) -> StateUpdate:
        action = state.get("proposed_action") or {}
        target = _text(action.get("target"))
        history = list(state.get("observations") or [])

        post: list[dict[str, object]] = []
        if target:
            post.append(asdict(await self._docker.inspect(target)))
            post.append(asdict(await self._docker.logs(target)))

        before = self._last_inspect(history, target) if target else None
        prompt_obs = ([before] if before else []) + post

        response = await self._chat.ainvoke(
            [
                SystemMessage(content=VERIFY_SYSTEM),
                HumanMessage(content=context(state, "verify", prompt_obs)),
            ],
            config={"tags": ["verify"], "metadata": {"node": "verify"}},
        )
        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content or "")
        )
        report = _text(content) or _text(state.get("report"))
        merged = history + post
        return {
            "observations": merged,
            "report": _final_report(state, report, merged),
        }

    @staticmethod
    def _last_inspect(
        observations: list[dict[str, object]], target: str
    ) -> dict[str, object] | None:
        found: dict[str, object] | None = None
        for item in observations:
            if item.get("tool") == DOCKER_INSPECT and item.get("target") == target:
                if item.get("ok") is True:
                    found = item
        return found
