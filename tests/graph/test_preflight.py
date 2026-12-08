from dataclasses import asdict
from pathlib import Path

from heimdall.domain.models import Observation
from heimdall.infrastructure.agent.graph.nodes.preflight import preflight
from heimdall.infrastructure.agent.tools.registry import (
    DOCKER_INSPECT,
    DOCKER_LOGS,
    DOCKER_PS,
    LOKI_QUERY,
    VM_QUERY,
)
from langchain_core.messages import ToolCall
from tests.support import RecordingLogger, SilentLogger

RUNBOOKS_DIR = Path(__file__).resolve().parents[2] / "docs" / "knowledge" / "runbooks"


class RecordingTools:
    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def __call__(self, call: ToolCall) -> Observation:
        self.calls.append(call)
        name = call["name"]
        return Observation(source=name, ok=True, payload="ok", tool=name)


class FailingFirstTools(RecordingTools):
    async def __call__(self, call: ToolCall) -> Observation:
        name = call["name"]
        self.calls.append(call)
        if len(self.calls) == 1:
            raise RuntimeError("client exploded")
        return Observation(source=name, ok=True, payload="ok", tool=name)


def _state(*, text: str, from_disk: bool = True) -> dict:
    chunk: dict[str, object] = {"text": text, "source": "runbooks/x.md"}
    if from_disk:
        chunk["from_disk"] = True
    return {
        "question": "q",
        "retrieved_chunks": [chunk],
        "observations": [],
    }


async def test_closed_fence_runs_and_strips() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())
    state = _state(
        text=(
            "before\n"
            "```heimdall-calls\n"
            "docker_ps\n"
            "docker_inspect name=postgres\n"
            "```\n"
            "after"
        )
    )

    result = await node(state)

    chunk = result["retrieved_chunks"][0]
    assert "heimdall-calls" not in chunk["text"]
    assert chunk["text"] == "before\nafter"
    assert len(result["observations"]) == 2
    assert [call["id"] for call in tools.calls] == ["preflight-1", "preflight-2"]
    assert tools.calls[1]["args"] == {"name": "postgres"}


async def test_multiple_closed_fences_run_top_to_bottom() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())
    state = _state(
        text=(
            "before\n"
            "```heimdall-calls\n"
            "docker_inspect name=postgres\n"
            "```\n"
            "between\n"
            "```heimdall-calls\n"
            'loki_query query={container="postgres"} since=30m\n'
            "docker_ps\n"
            "```\n"
            "after"
        )
    )

    result = await node(state)

    assert result["retrieved_chunks"][0]["text"] == "before\nbetween\nafter"
    assert [call["name"] for call in tools.calls] == [
        "docker_inspect",
        "loki_query",
        "docker_ps",
    ]
    assert [call["id"] for call in tools.calls] == [
        "preflight-1",
        "preflight-2",
        "preflight-3",
    ]


async def test_quoted_value_and_first_equals() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())

    await node(
        _state(
            text=(
                "```heimdall-calls\n"
                'loki_query query={container="postgres"} since=30m\n'
                'docker_logs name="traefik x" tail=100\n'
                "```"
            )
        )
    )

    assert tools.calls[0]["args"] == {
        "query": '{container="postgres"}',
        "since": "30m",
    }
    assert tools.calls[1]["args"] == {"name": "traefik x", "tail": "100"}


async def test_empty_closed_fence_strips_without_calls() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())

    result = await node(_state(text="before\n```heimdall-calls\n\n```\nafter"))

    assert result["retrieved_chunks"][0]["text"] == "before\nafter"
    assert tools.calls == []


async def test_unclosed_eof_records_error_keeps_text() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())
    text = "before\n```heimdall-calls\ndocker_ps"

    result = await node(_state(text=text))

    assert result["retrieved_chunks"][0]["text"] == text
    assert result["observations"][0]["error"].startswith(
        "bad heimdall-calls fence: unclosed"
    )
    assert tools.calls == []


async def test_unclosed_then_closed_via_new_opener() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())

    result = await node(
        _state(
            text=(
                "```heimdall-calls\n"
                "docker_inspect name=ignored\n"
                "```heimdall-calls\n"
                "docker_ps\n"
                "```"
            )
        )
    )

    assert result["observations"][0]["error"].startswith(
        "bad heimdall-calls fence: unclosed"
    )
    assert [call["name"] for call in tools.calls] == ["docker_ps"]
    assert result["retrieved_chunks"][0]["text"] == (
        "```heimdall-calls\ndocker_inspect name=ignored"
    )


async def test_bad_line_continues() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())

    result = await node(_state(text="```heimdall-calls\nnot-a-call\ndocker_ps\n```"))

    assert result["observations"][0]["error"].startswith("bad heimdall-calls line:")
    assert [call["name"] for call in tools.calls] == ["docker_ps"]


async def test_without_from_disk_ignores_fence() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())
    text = "```heimdall-calls\ndocker_ps\n```"

    result = await node(_state(text=text, from_disk=False))

    assert tools.calls == []
    assert result["retrieved_chunks"][0]["text"] == text


async def test_info_string_is_not_opener() -> None:
    tools = RecordingTools()
    node = preflight(tools, SilentLogger())
    text = "```heimdall-calls python\ndocker_ps\n```"

    result = await node(_state(text=text))

    assert tools.calls == []
    assert result["retrieved_chunks"][0]["text"] == text
    assert result["observations"] == []


async def test_tool_exception_continues() -> None:
    tools = FailingFirstTools()
    logger = RecordingLogger()
    node = preflight(tools, logger)

    result = await node(
        _state(text="```heimdall-calls\ndocker_ps\ndocker_inspect name=db\n```")
    )

    assert result["observations"][0] == asdict(
        Observation(
            source="docker_ps",
            ok=False,
            payload="",
            error="client exploded",
            tool="docker_ps",
        )
    )
    assert result["observations"][1]["ok"] is True
    assert [call["id"] for call in tools.calls] == ["preflight-1", "preflight-2"]
    assert logger.lines == ["preflight tool failed"]


async def test_demo_knowledge_fences_use_read_tools() -> None:
    allowed_names = {LOKI_QUERY, VM_QUERY, DOCKER_PS, DOCKER_INSPECT, DOCKER_LOGS}

    for filename in ("postgres.md", "traefik.md", "host.md", "redis.md"):
        tools = RecordingTools()
        node = preflight(tools, SilentLogger())

        result = await node(_state(text=(RUNBOOKS_DIR / filename).read_text()))

        assert tools.calls, filename
        assert {call["name"] for call in tools.calls} <= allowed_names
        assert all(observation.get("ok") for observation in result["observations"])
