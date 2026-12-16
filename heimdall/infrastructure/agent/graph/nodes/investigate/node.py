from collections.abc import Sequence
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from heimdall.application.protocols import Logger

from .....constants import MAX_TOOL_CALLS_PER_ROUND
from ...context import investigate_context
from ...state import GraphState, StateUpdate
from .prompts import INVESTIGATE_SYSTEM


class investigate:
    def __init__(
        self, chat: BaseChatModel, tools: list[BaseTool], logger: Logger
    ) -> None:
        self._chat = chat
        self._tools = tools
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        messages = list(state.get("messages") or [])
        llm = self._chat.bind_tools(self._tools, tool_choice="auto")
        config: RunnableConfig = {
            "tags": ["investigate"],
            "metadata": {"node": "investigate"},
        }

        seed = [
            SystemMessage(content=INVESTIGATE_SYSTEM),
            HumanMessage(content=investigate_context(state)),
        ]
        needs_seed = not any(isinstance(m, SystemMessage) for m in messages)
        if needs_seed:
            messages = self._serialize_tool_turns(messages)
        prompt = [*seed, *messages] if needs_seed else messages

        used = self._tool_message_count(messages)
        response = await llm.ainvoke(prompt, config=config)
        response = self._trim_tool_calls(response, used=used)

        if needs_seed:
            out_messages: Sequence[BaseMessage] = [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *seed,
                *messages,
                response,
            ]
            projected = [*seed, *messages, response]
        else:
            out_messages = [response]
            projected = [*messages, response]

        out: StateUpdate = {"messages": out_messages}
        if needs_seed:
            out["_investigate_obs_before"] = 0
        elif not messages or not isinstance(messages[-1], ToolMessage):
            out["_investigate_obs_before"] = used

        return self._finalize_if_done(out, state, response, projected)

    def _finalize_if_done(
        self,
        out: StateUpdate,
        state: GraphState,
        response: AIMessage,
        projected: Sequence[BaseMessage],
    ) -> StateUpdate:
        if response.tool_calls:
            names = ",".join(str(tc.get("name") or "") for tc in response.tool_calls)
            self._logger.debug("investigate tools={}", names)
            return out

        notes_delta = (
            response.content
            if isinstance(response.content, str)
            else str(response.content or "")
        ).strip()
        previous = (state.get("investigation_notes") or "").strip()
        if notes_delta:
            out["investigation_notes"] = (
                f"{previous}\n\n{notes_delta}" if previous else notes_delta
            )

        out["investigate_rounds"] = (state.get("investigate_rounds") or 0) + 1
        before = int(state.get("_investigate_obs_before") or 0)
        after = self._tool_message_count(projected)
        gained = after > before
        out["investigate_gained_observations"] = gained
        self._logger.info(
            "investigate done rounds={} gained={}",
            out["investigate_rounds"],
            gained,
        )
        return out

    @staticmethod
    def _tool_message_count(messages: Sequence[BaseMessage]) -> int:
        return sum(
            1
            for m in messages
            if isinstance(m, ToolMessage)
            and not str(getattr(m, "tool_call_id", "") or "").startswith("preflight-")
        )

    @staticmethod
    def _trim_tool_calls(response: AIMessage, *, used: int) -> AIMessage:
        leftover = MAX_TOOL_CALLS_PER_ROUND - used
        if leftover <= 0:
            return response.model_copy(update={"tool_calls": []})
        if response.tool_calls and len(response.tool_calls) > leftover:
            return response.model_copy(
                update={"tool_calls": response.tool_calls[:leftover]}
            )
        return response

    @staticmethod
    def _serialize_tool_turns(
        messages: Sequence[BaseMessage],
    ) -> list[BaseMessage]:
        out: list[BaseMessage] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            calls = list(msg.tool_calls or []) if isinstance(msg, AIMessage) else []
            if not isinstance(msg, AIMessage) or len(calls) <= 1:
                out.append(msg)
                i += 1
                continue

            by_id: dict[str, ToolMessage] = {}
            j = i + 1
            while j < len(messages) and isinstance(messages[j], ToolMessage):
                matched = cast(ToolMessage, messages[j])
                by_id[str(matched.tool_call_id or "")] = matched
                j += 1

            content = msg.content if isinstance(msg.content, str) else ""
            for call in calls:
                out.append(AIMessage(content=content, tool_calls=[call]))
                result = by_id.get(str(call.get("id") or ""))
                if result is not None:
                    out.append(result)
            i = j
        return out
