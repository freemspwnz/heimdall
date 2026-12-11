import itertools
import json
from typing import Self

from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.agent.stores import LCInMemoryVectorStore
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

_ids = itertools.count()


def _formatted(message: str, args: tuple[object, ...]) -> str:
    return message.format(*args) if args else message


def tool_call(tool: str, **args: object) -> dict:
    return {
        "name": tool,
        "args": dict(args),
        "id": f"call-{next(_ids)}",
        "type": "tool_call",
    }


def postgres_chat() -> FakeChatModel:
    return FakeChatModel(
        responses=[
            classify_turn(),
            *investigate_turns(
                tool_call("docker_inspect", name="gitea"),
                tool_call("loki_query", query='{container="postgres"}'),
                tool_call("vm_query", query="pg_up"),
            ),
            diagnose_turn(0.9),
            propose_turn("gitea"),
            text_turn("Было: unhealthy. Сделали: рестарт. Стало: healthy."),
        ]
    )


def text_turn(content: str) -> AIMessage:
    return AIMessage(content=content)


def answer_turn(report: str) -> AIMessage:
    return text_turn(json.dumps({"report": report}, ensure_ascii=False))


def investigate_turns(*calls: dict) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=list(calls)),
        text_turn("Факты собраны."),
    ]


def classify_turn(kind: str = "diagnose", *runbooks: str) -> AIMessage:
    return text_turn(
        json.dumps(
            {"question_kind": kind, "runbooks": list(runbooks)},
            ensure_ascii=False,
        )
    )


def diagnose_turn(
    confidence: object = 0.9,
    *,
    report: str = "Контейнер нездоров.",
) -> AIMessage:
    return text_turn(
        json.dumps(
            {
                "hypothesis": "Контейнер нездоров и рвёт соединения.",
                "confidence": confidence,
                "unknown": "метрики exporter недоступны",
                "report": report,
            },
            ensure_ascii=False,
        )
    )


def propose_turn(target: str | None, *, report: str = "Нужен рестарт.") -> AIMessage:
    action = (
        None
        if target is None
        else {
            "tool": "restart",
            "target": target,
            "reason": "контейнер нездоров",
            "risk": "рестарт рвёт активные соединения",
        }
    )
    return text_turn(
        json.dumps({"action": action, "report": report}, ensure_ascii=False)
    )


def memory_store(embedder: Embeddings | None = None) -> LCInMemoryVectorStore:
    return LCInMemoryVectorStore(embedder or FakeEmbedder(), SilentLogger())


class SilentLogger:
    def trace(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def success(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def critical(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def exception(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def log(self, level: str, message: str, *args: object, **kwargs: object) -> None:
        return None

    def bind(self, **kwargs: object) -> Self:
        return self


class RecordingLogger(SilentLogger):
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.debug_lines: list[str] = []

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        self.debug_lines.append(_formatted(message, args))

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        self.lines.append(_formatted(message, args))

    def exception(self, message: str, *args: object, **kwargs: object) -> None:
        self.lines.append(_formatted(message, args))
