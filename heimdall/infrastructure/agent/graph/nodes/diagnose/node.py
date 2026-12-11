from typing import cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from .....constants import DEFAULT_CONFIDENCE
from ...state import GraphState, StateUpdate
from ...utils import _append
from ..context import context
from .prompts import build_diagnose_prompt
from .result import DiagnoseResult


class diagnose:
    def __init__(self, chat: BaseChatModel, embeddings: Embeddings) -> None:
        self._chat = chat
        self._prompt = build_diagnose_prompt(embeddings)

    async def __call__(self, state: GraphState) -> StateUpdate:
        user = context(state, "diagnose")
        prompt = await self._prompt.ainvoke({"input": state["question"]})
        messages = prompt.to_messages()
        messages[-1] = HumanMessage(content=user)
        response = cast(
            DiagnoseResult,
            await self._chat.with_structured_output(
                DiagnoseResult, method="json_schema"
            ).ainvoke(
                messages,
                config={"tags": ["diagnose"], "metadata": {"node": "diagnose"}},
            ),
        )
        report = response.report
        if response.unknown:
            report = _append(report, f"Не проверено: {response.unknown}")
        return {
            "hypothesis": response.hypothesis or None,
            "confidence": self._confidence(response.confidence),
            "report": report or None,
        }

    @staticmethod
    def _confidence(value: object) -> float:
        if isinstance(value, bool):
            return DEFAULT_CONFIDENCE
        if isinstance(value, int | float):
            candidate = float(value)
        elif isinstance(value, str):
            try:
                candidate = float(value.strip())
            except ValueError:
                return DEFAULT_CONFIDENCE
        else:
            return DEFAULT_CONFIDENCE
        if 0.0 <= candidate <= 1.0:
            return candidate
        return DEFAULT_CONFIDENCE
