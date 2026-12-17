from typing import Self, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from heimdall.application.protocols import Logger

from .....constants import DEFAULT_CONFIDENCE
from ...context import diagnose_context
from ...state import GraphState, StateUpdate
from ...utils import _append
from .prompts import build_diagnose_prompt
from .result import DiagnoseResult


class diagnose:
    def __init__(
        self, chat: BaseChatModel, prompt: ChatPromptTemplate, logger: Logger
    ) -> None:
        self._chat = chat
        self._prompt = prompt
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        user = diagnose_context(state)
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
        confidence = self._confidence(response.confidence)
        self._logger.info(
            "diagnose hypothesis={!r} confidence={}",
            response.hypothesis,
            confidence,
        )
        nudge = HumanMessage(
            content=(
                f"Гипотеза: {response.hypothesis}\n"
                f"Уверенность: {response.confidence}\n"
                f"Не проверено: {response.unknown}\n"
                "Продолжи расследование. \
                Не повторяй уже сделанные tool-вызовы без нужды."
            )
        )
        return {
            "hypothesis": response.hypothesis or None,
            "confidence": confidence,
            "report": report or None,
            "messages": [nudge],
        }

    @classmethod
    async def create(
        cls, chat: BaseChatModel, embeddings: Embeddings, logger: Logger
    ) -> Self:
        prompt = await build_diagnose_prompt(embeddings)
        return cls(chat, prompt, logger)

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
