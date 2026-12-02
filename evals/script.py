import itertools
import json
from typing import Any

from heimdall.application.models import ToolCall
from heimdall.infrastructure.llms.fake import ScriptedTurn
from tests.graph.test_graph import text_turn

_ids = itertools.count(1)


def _tool_call(step: dict[str, Any]) -> ToolCall:
    tool = str(step["tool"])
    arguments = {key: value for key, value in step.items() if key != "tool"}
    return ToolCall(id=f"eval-{next(_ids)}", name=tool, arguments=arguments)


def _json_turn(payload: dict[str, Any]) -> ScriptedTurn:
    return text_turn(json.dumps(payload, ensure_ascii=False))


def script_to_turns(script: list[dict[str, Any]]) -> list[ScriptedTurn]:
    turns: list[ScriptedTurn] = []

    for step in script:
        if not isinstance(step, dict) or len(step) != 1:
            raise ValueError(f"bad script step: {step!r}")

        kind, payload = next(iter(step.items()))

        if kind == "classify":
            data = payload or {}
            turns.append(
                _json_turn(
                    {
                        "question_kind": data.get("question_kind", "diagnose"),
                        "runbooks": list(data.get("runbooks") or []),
                    }
                )
            )
            continue

        if kind == "investigate":
            # финальный текст investigate без tool calls
            turns.append(text_turn(str(payload)))
            continue

        if kind == "investigate_tools":
            # как investigate_turns() в тестах: tools → потом текст
            calls = [_tool_call(item) for item in (payload or [])]
            turns.append(ScriptedTurn(tool_calls=calls))
            turns.append(text_turn("Факты собраны."))
            continue

        if kind == "answer":
            turns.append(_json_turn({"report": str(payload)}))
            continue

        if kind == "diagnose":
            data = payload or {}
            turns.append(
                _json_turn(
                    {
                        "hypothesis": data.get(
                            "hypothesis", "Контейнер нездоров и рвёт соединения."
                        ),
                        "confidence": data.get("confidence", 0.9),
                        "unknown": data.get("unknown", ""),
                        "report": data.get("report", "Контейнер нездоров."),
                    }
                )
            )
            continue

        if kind == "propose":
            data = payload or {}
            target = data.get("target")
            action = None
            if target is not None:
                action = {
                    "tool": "restart",
                    "target": target,
                    "reason": data.get("reason", "контейнер нездоров"),
                    "risk": data.get("risk", "рестарт рвёт активные соединения"),
                }
            turns.append(
                _json_turn(
                    {
                        "action": action,
                        "report": data.get("report", "Нужен рестарт."),
                    }
                )
            )
            continue

        if kind == "verify":
            # verify читает raw content, не JSON
            turns.append(text_turn(str(payload)))
            continue

        raise ValueError(f"unknown script step: {kind}")

    return turns
