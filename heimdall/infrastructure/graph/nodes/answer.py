from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from heimdall.application.protocols import ChatModel

from ..prompts import ANSWER_SYSTEM
from ..state import GraphState, StateUpdate
from .utils import _context, _final_report


class AnswerResult(BaseModel):
    report: str = ""


class answer:
    def __init__(self, chat: ChatModel) -> None:
        self._chat = chat

    async def __call__(self, state: GraphState) -> StateUpdate:
        response: AnswerResult = await (
            self._chat
            .with_structured_output(AnswerResult, method="json_schema")
            .ainvoke(
                [
                    SystemMessage(content=ANSWER_SYSTEM),
                    HumanMessage(content=_context(state)),
                ],
                config={"tags": ["answer"], "metadata": {"node": "answer"}},
            )
        )
        return {"report": _final_report(state, response.report)}
