from collections.abc import Sequence
from dataclasses import asdict
from typing import Self, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate

from heimdall.application.protocols import Logger
from heimdall.domain.models import Action

from .....constants import NEVER_RESTART
from ....tools import DOCKER_INSPECT
from ....tools.results import DockerInspectResult
from ...context import propose_context
from ...state import GraphState, StateUpdate
from ...utils import _final_report
from .prompts import build_propose_prompt
from .result import ProposeResult


class propose:
    _DOWN_STATUSES = frozenset({"exited", "dead", "restarting"})

    def __init__(
        self, chat: BaseChatModel, prompt: ChatPromptTemplate, logger: Logger
    ) -> None:
        self._chat = chat
        self._prompt = prompt
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        user = propose_context(state)
        prompt = await self._prompt.ainvoke({"input": state["question"]})
        messages = prompt.to_messages()
        messages[-1] = HumanMessage(content=user)
        response = cast(
            ProposeResult,
            await self._chat.with_structured_output(
                ProposeResult, method="json_schema"
            ).ainvoke(
                messages,
                config={"tags": ["propose"], "metadata": {"node": "propose"}},
            ),
        )

        report = response.report
        out = response.action
        messages_state = list(state.get("messages") or [])

        if out is None or not out.target:
            self._logger.info("propose skip reason=none")
            return {"proposed_action": None, "report": _final_report(state, report)}
        if out.target in NEVER_RESTART:
            self._logger.info("propose skip reason=never_restart target={}", out.target)
            return {"proposed_action": None, "report": _final_report(state, report)}
        if not self._container_is_down(messages_state, out.target):
            self._logger.info("propose skip reason=not_down target={}", out.target)
            return {"proposed_action": None, "report": _final_report(state, report)}

        action = Action(
            tool=out.tool,
            target=out.target,
            reason=out.reason,
            risk=out.risk,
        )
        self._logger.info(
            "propose action tool={} target={}", action.tool, action.target
        )
        return {"proposed_action": asdict(action), "report": report or None}

    @classmethod
    async def create(
        cls, chat: BaseChatModel, embeddings: Embeddings, logger: Logger
    ) -> Self:
        prompt = await build_propose_prompt(embeddings)
        return cls(chat, prompt, logger)

    @classmethod
    def _container_is_down(cls, messages: Sequence[BaseMessage], target: str) -> bool:
        insp = cls._last_inspect(messages, target)
        if insp is None:
            return False
        if insp.status in cls._DOWN_STATUSES:
            return True
        return insp.health == "unhealthy"

    @staticmethod
    def _last_inspect(
        messages: Sequence[BaseMessage], target: str
    ) -> DockerInspectResult | None:
        calls: dict[str, ToolCall] = {}
        for m in messages:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls or []:
                    cid = str(tc.get("id") or "")
                    if cid:
                        calls[cid] = tc

        found: DockerInspectResult | None = None
        for m in messages:
            if not isinstance(m, ToolMessage):
                continue
            matched = calls.get(str(m.tool_call_id or ""))
            name = m.name or (str(matched.get("name")) if matched else "")
            if name != DOCKER_INSPECT:
                continue
            args = dict(matched.get("args") or {}) if matched else {}
            container = str(args.get("container") or "")
            art = propose._as_inspect(m.artifact)
            if art is None or not art.ok:
                continue
            if not container:
                container = art.container
            if container != target:
                continue
            found = art
        return found

    @staticmethod
    def _as_inspect(artifact: object) -> DockerInspectResult | None:
        if isinstance(artifact, DockerInspectResult):
            return artifact
        if isinstance(artifact, dict):
            try:
                return DockerInspectResult.model_validate(artifact)
            except Exception:
                return None
        return None
