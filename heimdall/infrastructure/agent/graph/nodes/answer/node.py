from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from heimdall.application.protocols import Logger

from ...context import answer_context
from ...state import GraphState, StateUpdate
from ...utils import _final_report
from .prompts import ANSWER_SYSTEM
from .result import AnswerResult


class answer:
    def __init__(self, chat: BaseChatModel, logger: Logger) -> None:
        self._chat = chat
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        response = cast(
            AnswerResult,
            await self._chat.with_structured_output(
                AnswerResult, method="json_schema"
            ).ainvoke(
                [
                    SystemMessage(content=ANSWER_SYSTEM),
                    HumanMessage(content=answer_context(state)),
                ],
                config={"tags": ["answer"], "metadata": {"node": "answer"}},
            ),
        )
        report = _final_report(state, response.report)
        self._logger.debug("answer done")
        return {"report": report}
