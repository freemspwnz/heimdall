from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from heimdall.application.protocols import ChatModel

from ...constants import DEFAULT_CONFIDENCE
from ..prompts import DIAGNOSE_SYSTEM
from ..state import GraphState, StateUpdate
from .utils import _append, _context


class DiagnoseResult(BaseModel):
    hypothesis: str
    confidence: float = Field(ge=0, le=1)
    unknown: str = ""
    report: str = ""


class diagnose:
    def __init__(self, chat: ChatModel) -> None:
        self._chat = chat

    async def __call__(self, state: GraphState) -> StateUpdate:
        response: DiagnoseResult = await self._chat.with_structured_output(
            DiagnoseResult, method="json_schema"
        ).ainvoke(
            [
                SystemMessage(content=DIAGNOSE_SYSTEM),
                HumanMessage(content=_context(state, "diagnose")),
            ],
            config={"tags": ["diagnose"], "metadata": {"node": "diagnose"}},
        )
        report = response.report
        if response.unknown:
            report = _append(report, f"Не проверено: {response.unknown}")  # noqa: RUF001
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
