from heimdall.application.protocols import Logger

from ...tools import Docker
from ..state import GraphState, StateUpdate
from ..utils import _text


class execute:
    def __init__(self, docker: Docker, logger: Logger) -> None:
        self._docker = docker
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        action = state.get("proposed_action")
        if state.get("human_decision") != "yes" or action is None:
            self._logger.debug("execute skipped")
            return {}
        target = _text(action.get("target"))
        observation = await self._docker.restart(target)
        self._logger.info("execute restart target={} ok={}", target, observation.ok)
        return {"execution_result": observation.model_dump()}
