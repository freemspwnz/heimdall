import json
import re
from dataclasses import asdict
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from heimdall.application.protocols import ChatModel
from heimdall.domain.models import Action

from ...constants import NEVER_RESTART
from ..prompts import PROPOSE_SYSTEM
from ..state import GraphState, StateUpdate
from ..tools.registry import DOCKER_INSPECT
from .utils import _context, _final_report


class ActionOut(BaseModel):
    tool: Literal["restart"] = Field(description="Единственное действие: restart")
    target: str = Field(description="Имя контейнера для рестарта")
    reason: str = Field(description="Почему нужен рестарт")
    risk: str = Field(description="Основной риск рестарта")


class ProposeResult(BaseModel):
    action: ActionOut | None = Field(
        description=(
            "Предлагаемое действие или null, если рестарт не нужен или небезопасно"
        )
    )
    report: str = Field(
        default="",
        description=(
            "Одно-три предложения по-русски: состояние сервиса или хоста "
            "по наблюдениям этого хода"
        ),
    )


class propose:
    _DOWN_STATUSES = frozenset({"exited", "dead", "restarting"})
    _STATUS_RE = re.compile(
        r'"Status"\s*:\s*"(running|created|restarting|removing|paused|exited|dead)"'
    )
    _HEALTH_RE = re.compile(r'"Health"\s*:\s*\{[^{}]*"Status"\s*:\s*"([^"]+)"')

    def __init__(self, chat: ChatModel) -> None:
        self._chat = chat

    async def __call__(self, state: GraphState) -> StateUpdate:
        response: ProposeResult = await self._chat.with_structured_output(
            ProposeResult, method="json_schema"
        ).ainvoke(
            [
                SystemMessage(content=PROPOSE_SYSTEM),
                HumanMessage(content=_context(state, "propose")),
            ],
            config={"tags": ["propose"], "metadata": {"node": "propose"}},
        )
        report = response.report
        out = response.action
        observations = state.get("observations") or []

        if (
            out is None
            or not out.target
            or out.target in NEVER_RESTART
            or not self._container_is_down(observations, out.target)
        ):
            return {"proposed_action": None, "report": _final_report(state, report)}

        action = Action(
            tool=out.tool,
            target=out.target,
            reason=out.reason,
            risk=out.risk,
        )
        return {"proposed_action": asdict(action), "report": report or None}

    @classmethod
    def _container_is_down(
        cls,
        observations: list[dict[str, object]],
        target: str,
    ) -> bool:
        payload = cls._last_inspect_payload(observations, target)
        if payload is None:
            return False
        state = cls._read_state(payload)
        if state is None:
            return False
        status, health = state
        if status in cls._DOWN_STATUSES:
            return True
        return health == "unhealthy"

    @staticmethod
    def _last_inspect_payload(
        observations: list[dict[str, object]],
        target: str,
    ) -> str | None:
        payload: str | None = None
        for item in observations:
            if item.get("tool") != DOCKER_INSPECT or item.get("target") != target:
                continue
            if item.get("ok") is not True:
                continue
            raw = item.get("payload")
            if isinstance(raw, str):
                payload = raw
        return payload

    @classmethod
    def _read_state(cls, payload: str) -> tuple[str, str] | None:
        parsed = cls._parse_object(payload)
        if parsed is not None:
            return cls._state_from_object(parsed)
        return cls._state_from_text(payload)

    @staticmethod
    def _parse_object(payload: str) -> dict[str, object] | None:
        try:
            parsed: object = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return {str(key): value for key, value in parsed.items()}
        return None

    @staticmethod
    def _state_from_object(parsed: dict[str, object]) -> tuple[str, str] | None:
        state = parsed.get("State")
        if not isinstance(state, dict):
            return None
        status = state.get("Status")
        health_block = state.get("Health")
        health = ""
        if isinstance(health_block, dict):
            raw = health_block.get("Status")
            if isinstance(raw, str):
                health = raw
        return (status if isinstance(status, str) else "", health)

    @classmethod
    def _state_from_text(cls, payload: str) -> tuple[str, str] | None:
        status_match = cls._STATUS_RE.search(payload)
        health_match = cls._HEALTH_RE.search(payload)
        if status_match is None and health_match is None:
            return None
        status = status_match.group(1) if status_match is not None else ""
        health = health_match.group(1) if health_match is not None else ""
        return status, health
