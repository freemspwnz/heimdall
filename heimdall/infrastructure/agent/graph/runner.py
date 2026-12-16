import asyncio
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from heimdall.application.models import RunEvent
from heimdall.application.protocols import Logger

from .state import GraphState, is_interrupted, pending_action, report

BUSY_TEXT = "agent is busy"
BROKEN_PROPOSAL = "агент предложил действие, которое не удалось разобрать"


class LangGraphRunner:
    def __init__(
        self,
        graph: CompiledStateGraph[GraphState, Any, GraphState, GraphState],
        logger: Logger,
    ) -> None:
        self._graph = graph
        self._lock = asyncio.Lock()
        self._waiting: dict[str, asyncio.Future[bool]] = {}
        self._logger = logger.bind(module=self.__class__.__name__)

    async def start(self, question: str) -> AsyncIterator[RunEvent]:
        if self._lock.locked():
            self._logger.warning("ask busy")
            yield RunEvent(type="busy", text=BUSY_TEXT)
            return

        await self._lock.acquire()
        run_id = str(uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        q = question.replace("\n", " ")
        self._logger.info("ask start run_id={} question={!r}", run_id, q)
        try:
            try:
                payload: GraphState | Command[Any] = self._initial_state(question)
                while True:
                    async for update in self._graph.astream(
                        payload,
                        config,
                        stream_mode="updates",
                    ):
                        if not isinstance(update, dict):
                            continue
                        for node_name in update:
                            if node_name == "__interrupt__":
                                continue
                            yield RunEvent(
                                type="status",
                                text=str(node_name),
                                run_id=run_id,
                            )

                    state = await self._read_state(config)
                    if is_interrupted(state):
                        action = pending_action(state)
                        if action is None:
                            self._logger.error("ask broken_proposal run_id={}", run_id)
                            yield RunEvent(
                                type="error",
                                text=BROKEN_PROPOSAL,
                                run_id=run_id,
                            )
                            return
                        decision_future = self._register_wait(run_id)
                        self._logger.info(
                            "ask hitl run_id={} tool={} target={}",
                            run_id,
                            action.tool,
                            action.target,
                        )
                        yield RunEvent(
                            type="hitl",
                            run_id=run_id,
                            action=action,
                        )
                        decision = await self._await_decision(run_id, decision_future)
                        self._logger.debug(
                            "ask resume run_id={} accepted={}", run_id, decision
                        )
                        payload = Command(resume="yes" if decision else "no")
                        continue

                    self._logger.info("ask done run_id={}", run_id)
                    yield RunEvent(
                        type="report",
                        text=report(state),
                        run_id=run_id,
                    )
                    return
            except Exception as exc:
                self._logger.exception("ask failed run_id={}", run_id)
                yield RunEvent(type="error", text=str(exc), run_id=run_id)
        finally:
            self._lock.release()

    async def decide(
        self, run_id: str, accepted: bool
    ) -> Literal["unknown", "not_waiting", "ok"]:
        future = self._waiting.get(run_id)
        if future is None:
            self._logger.warning("decide unknown run_id={}", run_id)
            return "unknown"
        if future.done():
            self._logger.warning("decide not_waiting run_id={}", run_id)
            return "not_waiting"
        future.set_result(accepted)
        self._logger.info("decide ok run_id={} accepted={}", run_id, accepted)
        return "ok"

    def _register_wait(self, run_id: str) -> asyncio.Future[bool]:
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._waiting[run_id] = future
        return future

    async def _await_decision(
        self,
        run_id: str,
        future: asyncio.Future[bool],
    ) -> bool:
        try:
            return await future
        except asyncio.CancelledError:
            self._logger.warning("ask hitl cancelled run_id={}", run_id)
            if not future.done():
                future.set_result(False)
            return False
        finally:
            self._waiting.pop(run_id, None)

    async def _read_state(self, config: RunnableConfig) -> dict[str, Any]:
        snapshot = await self._graph.aget_state(config)
        values = snapshot.values
        state = dict(values) if isinstance(values, dict) else {}
        interrupts = getattr(snapshot, "interrupts", None) or ()
        if interrupts:
            state["__interrupt__"] = list(interrupts)
        return state

    @staticmethod
    def _initial_state(question: str) -> GraphState:
        return GraphState(
            question=question,
            messages=[],
            documents=[],
            hypothesis=None,
            confidence=None,
            investigate_rounds=0,
            proposed_action=None,
            human_decision=None,
            execution_result=None,
            report=None,
            investigation_notes=None,
            investigate_gained_observations=False,
            question_kind=None,
            runbooks=[],
            _investigate_obs_before=0,
        )
