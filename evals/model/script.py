import json
from typing import Any

from langchain_core.messages import AIMessage
from tests.support import text_turn, tool_call


def _json_turn(payload: dict[str, Any]) -> AIMessage:
    return text_turn(json.dumps(payload, ensure_ascii=False))


def script_to_turns(script: list[dict[str, Any]]) -> list[AIMessage]:
    turns: list[AIMessage] = []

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
            turns.append(text_turn(str(payload)))
            continue

        if kind == "investigate_tools":
            calls = []
            for item in payload or []:
                tool = str(item["tool"])
                args = {k: v for k, v in item.items() if k != "tool"}
                # # Compat with older cases: name -> container
                if "name" in args and "container" not in args:
                    args["container"] = args.pop("name")
                if tool == "loki_query" and "query" in args and "container" not in args:
                    query = str(args.pop("query"))
                    # '{container="x"}' / '{container_name="x"}'
                    marker = '="'
                    if marker in query:
                        args["container"] = query.split(marker, 1)[1].split('"', 1)[0]
                    else:
                        args["query"] = query
                calls.append(tool_call(tool, **args))
            turns.append(AIMessage(content="", tool_calls=calls))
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
