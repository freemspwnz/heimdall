from langchain_core.messages import HumanMessage, SystemMessage

from heimdall.application.protocols import ChatModel

from ..prompts import ANSWER_SYSTEM
from ..state import GraphState, StateUpdate
from .utils import _context, _final_report, _parse_json_object, _text


class answer:
    def __init__(self, chat: ChatModel) -> None:
        self._chat = chat

    async def __call__(self, state: GraphState) -> StateUpdate:
        response = await self._chat.ainvoke(
            [
                SystemMessage(content=ANSWER_SYSTEM),
                HumanMessage(content=_context(state)),
            ],
            config={"tags": ["answer"], "metadata": {"node": "answer"}},
        )
        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content or "")
        )
        data = _parse_json_object(content)
        report = _text(data.get("report"))
        return {"report": _final_report(state, report)}
