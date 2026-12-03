from dataclasses import asdict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from heimdall.application.models import ToolCall
from heimdall.application.protocols import ChatModel
from heimdall.domain.models import Observation

from ...constants import MAX_TOOL_CALLS_PER_ROUND
from ..prompts import INVESTIGATE_SYSTEM
from ..state import GraphState, StateUpdate
from ..tools import Tools
from .utils import _context


def _observation_text(observation: Observation) -> str:
    if observation.ok:
        return observation.payload
    return f"ошибка: {observation.error}"


class investigate:
    def __init__(self, chat: ChatModel, tools: Tools) -> None:
        self._chat = chat
        self._tools = tools

    async def __call__(self, state: GraphState) -> StateUpdate:
        observations = list(state.get("observations") or [])
        before = len(observations)
        messages = [
            SystemMessage(content=INVESTIGATE_SYSTEM),
            HumanMessage(content=_context(state)),
        ]
        llm = self._chat.bind_tools(self._tools.as_list(), tool_choice="auto")
        budget = MAX_TOOL_CALLS_PER_ROUND
        notes_delta = ""

        while budget > 0:
            response = await llm.ainvoke(
                messages,
                config={"tags": ["investigate"], "metadata": {"node": "investigate"}},
            )
            if not response.tool_calls:
                notes_delta = (
                    response.content
                    if isinstance(response.content, str)
                    else str(response.content or "")
                ).strip()

                break

            calls = response.tool_calls[:budget]
            budget -= len(calls)
            messages.append(response)

            for call in calls:
                # TODO: научить Tools.__call__ принимать dict из ai.tool_calls напрямую
                observation = await self._tools(
                    ToolCall(
                        id=call["id"],
                        name=call["name"],
                        arguments=dict(call["args"]),
                    )
                )
                observations.append(asdict(observation))
                messages.append(
                    ToolMessage(
                        content=_observation_text(observation),
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
                )

        previous = (state.get("investigation_notes") or "").strip()
        notes: str | None = state.get("investigation_notes")
        if notes_delta:
            notes = f"{previous}\n\n{notes_delta}" if previous else notes_delta

        rounds = state.get("investigate_rounds") or 0
        return {
            "investigate_rounds": rounds + 1,
            "observations": observations,
            "investigation_notes": notes,
            "investigate_gained_observations": len(observations) > before,
        }
