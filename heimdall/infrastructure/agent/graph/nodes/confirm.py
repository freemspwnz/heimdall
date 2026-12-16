from langgraph.types import interrupt

from heimdall.application.protocols import Logger

from ..state import GraphState, StateUpdate
from ..utils import _append, _final_report, _text

POSITIVE_ANSWERS = frozenset({"y", "yes"})

NO_ACTION_NOTE = "Команду не применял."


def _decision(answer: object) -> str:
    if isinstance(answer, str) and answer.strip().lower() in POSITIVE_ANSWERS:
        return "yes"
    return "no"


class confirm:
    def __init__(self, logger: Logger) -> None:
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        answer = interrupt({"proposed_action": state.get("proposed_action")})
        decision = _decision(answer)
        self._logger.info("confirm decision={}", decision)
        if decision == "yes":
            return {"human_decision": "yes"}
        report = _append(_text(state.get("report")), NO_ACTION_NOTE)
        return {"human_decision": "no", "report": _final_report(state, report)}
