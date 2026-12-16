from heimdall.infrastructure.agent.graph.nodes.preflight import preflight
from heimdall.infrastructure.agent.tools.toolkit import (
    DOCKER_INSPECT,
    DOCKER_LOGS,
    DOCKER_PS,
    LOKI_QUERY,
    VM_QUERY,
)
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from tests.support import PROJECT_ROOT, RecordingLogger, SilentLogger

RUNBOOKS_DIR = PROJECT_ROOT / "docs" / "knowledge" / "runbooks"


class _NamedTool:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeToolkit:
    def get_tools(self) -> list[_NamedTool]:
        return [
            _NamedTool(DOCKER_PS),
            _NamedTool(DOCKER_INSPECT),
            _NamedTool(DOCKER_LOGS),
            _NamedTool(LOKI_QUERY),
            _NamedTool(VM_QUERY),
        ]


def _state(*, text: str, from_disk: bool = True) -> dict:
    metadata: dict[str, object] = {"source": "runbooks/x.md"}
    if from_disk:
        metadata["from_disk"] = True
    return {
        "question": "q",
        "documents": [Document(page_content=text, metadata=metadata)],
        "messages": [],
    }


def _planned_calls(result: dict) -> list[dict]:
    messages = result.get("messages") or []
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, AIMessage)
    return list(message.tool_calls or [])


async def test_closed_fence_runs_and_strips() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]
    state = _state(
        text=(
            "before\n"
            "```heimdall-calls\n"
            "docker_ps\n"
            "docker_inspect container=postgres\n"
            "```\n"
            "after"
        )
    )

    result = await node(state)

    doc = result["documents"][0]
    assert isinstance(doc, Document)
    assert "heimdall-calls" not in doc.page_content
    assert doc.page_content == "before\nafter"
    assert doc.metadata.get("from_disk") is True
    calls = _planned_calls(result)
    assert [call["id"] for call in calls] == ["preflight-1", "preflight-2"]
    assert calls[1]["args"] == {"container": "postgres"}
    assert any(
        "preflight planned" in line
        and "count=2" in line
        and "docker_ps" in line
        and "docker_inspect" in line
        for line in logger.lines
    )


async def test_multiple_closed_fences_run_top_to_bottom() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    state = _state(
        text=(
            "before\n"
            "```heimdall-calls\n"
            "docker_inspect container=postgres\n"
            "```\n"
            "between\n"
            "```heimdall-calls\n"
            "loki_query container=postgres since=30m\n"
            "docker_ps\n"
            "```\n"
            "after"
        )
    )

    result = await node(state)

    assert result["documents"][0].page_content == "before\nbetween\nafter"
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == [
        "docker_inspect",
        "loki_query",
        "docker_ps",
    ]
    assert [call["id"] for call in calls] == [
        "preflight-1",
        "preflight-2",
        "preflight-3",
    ]


async def test_quoted_value_and_first_equals() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(
        _state(
            text=(
                "```heimdall-calls\n"
                'loki_query container=postgres filter=|="fatal" since=30m\n'
                'docker_logs container="traefik x" tail=100\n'
                "```"
            )
        )
    )

    calls = _planned_calls(result)
    assert calls[0]["args"] == {
        "container": "postgres",
        "filter": '|="fatal"',
        "since": "30m",
    }
    assert calls[1]["args"] == {"container": "traefik x", "tail": "100"}


async def test_empty_closed_fence_strips_without_calls() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(_state(text="before\n```heimdall-calls\n\n```\nafter"))

    assert result["documents"][0].page_content == "before\nafter"
    assert "messages" not in result


async def test_unclosed_eof_logs_warning_keeps_text() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]
    text = "before\n```heimdall-calls\ndocker_ps"

    result = await node(_state(text=text))

    assert result["documents"][0].page_content == text
    assert "messages" not in result
    assert any("bad heimdall-calls fence" in line for line in logger.lines)


async def test_unclosed_then_closed_via_new_opener() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(
        _state(
            text=(
                "```heimdall-calls\n"
                "docker_inspect container=ignored\n"
                "```heimdall-calls\n"
                "docker_ps\n"
                "```"
            )
        )
    )

    assert any("bad heimdall-calls fence" in line for line in logger.lines)
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]
    assert result["documents"][0].page_content == (
        "```heimdall-calls\ndocker_inspect container=ignored"
    )


async def test_bad_line_continues() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(_state(text="```heimdall-calls\nnot-a-call\ndocker_ps\n```"))

    assert any("bad heimdall-calls line" in line for line in logger.lines)
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_without_from_disk_ignores_fence() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "```heimdall-calls\ndocker_ps\n```"

    result = await node(_state(text=text, from_disk=False))

    assert "messages" not in result
    assert result["documents"][0].page_content == text


async def test_info_string_is_not_opener() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "```heimdall-calls python\ndocker_ps\n```"

    result = await node(_state(text=text))

    assert "messages" not in result
    assert result["documents"][0].page_content == text


async def test_unknown_tool_is_skipped() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(_state(text="```heimdall-calls\nnot_a_tool\ndocker_ps\n```"))

    assert any("unknown preflight tool" in line for line in logger.lines)
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_demo_knowledge_fences_use_read_tools() -> None:
    allowed_names = {LOKI_QUERY, VM_QUERY, DOCKER_PS, DOCKER_INSPECT, DOCKER_LOGS}
    required_args = {
        DOCKER_INSPECT: {"container"},
        DOCKER_LOGS: {"container"},
        LOKI_QUERY: {"container"},
        DOCKER_PS: set(),
        VM_QUERY: set(),
    }

    for filename in (
        "postgres.md",
        "traefik.md",
        "host.md",
        "redis.md",
        "tunnel.md",
        "gitea.md",
    ):
        node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

        result = await node(_state(text=(RUNBOOKS_DIR / filename).read_text()))

        calls = _planned_calls(result)
        assert calls, filename
        assert {call["name"] for call in calls} <= allowed_names
        for call in calls:
            name = call["name"]
            missing = required_args[name] - set(call["args"])
            assert not missing, (filename, name, call["args"], missing)
