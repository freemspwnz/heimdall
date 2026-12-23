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


async def test_checks_section_runs_and_strips() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]
    state = _state(
        text=(
            "before\n"
            "## Checks\n"
            "docker_ps\n"
            "docker_inspect container=postgres\n"
            "## After\n"
            "after"
        )
    )

    result = await node(state)

    doc = result["documents"][0]
    assert isinstance(doc, Document)
    assert "## Checks" not in doc.page_content
    assert doc.page_content == "before\n## After\nafter"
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


async def test_multiple_checks_sections_run_top_to_bottom() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    state = _state(
        text=(
            "before\n"
            "## Checks\n"
            "docker_inspect container=postgres\n"
            "## Mid\n"
            "between\n"
            "## Checks\n"
            "loki_query container=postgres since=30m\n"
            "docker_ps\n"
            "## After\n"
            "after"
        )
    )

    result = await node(state)

    assert (
        result["documents"][0].page_content
        == "before\n## Mid\nbetween\n## After\nafter"
    )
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
                "## Checks\n"
                'loki_query container=postgres filter=|="fatal" since=30m\n'
                'docker_logs container="traefik x" tail=100\n'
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


async def test_empty_checks_section_strips_without_calls() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(_state(text="before\n## Checks\n\n## After\nafter"))

    assert result["documents"][0].page_content == "before\n## After\nafter"
    assert "messages" not in result


async def test_missing_checks_section_is_noop() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "before\n## Restart\nkeep going"

    result = await node(_state(text=text))

    assert result["documents"][0].page_content == text
    assert "messages" not in result


async def test_lowercase_checks_header_is_ignored() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "## checks\ndocker_ps"

    result = await node(_state(text=text))

    assert result["documents"][0].page_content == text
    assert "messages" not in result


async def test_h1_closes_checks_section() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(
        _state(
            text=(
                "## Checks\n"
                "docker_ps\n"
                "# Other\n"
                "docker_inspect container=postgres\n"
                "keep this"
            )
        )
    )

    assert (
        result["documents"][0].page_content
        == "# Other\ndocker_inspect container=postgres\nkeep this"
    )
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_h3_does_not_close_checks_section() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(
        _state(text="## Checks\n### Nested\ndocker_ps\n## After\nlater")
    )

    assert result["documents"][0].page_content == "## After\nlater"
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_legacy_fence_is_plain_text() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "```heimdall-calls\ndocker_ps\n```"

    result = await node(_state(text=text))

    assert result["documents"][0].page_content == text
    assert "messages" not in result


async def test_bad_line_continues() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(_state(text="## Checks\nnot-a-call\ndocker_ps"))

    assert any(
        "bad preflight line" in line and "runbooks/x.md" in line
        for line in logger.lines
    )
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_without_from_disk_ignores_checks() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    text = "## Checks\ndocker_ps"

    result = await node(_state(text=text, from_disk=False))

    assert "messages" not in result
    assert result["documents"][0].page_content == text


async def test_unknown_tool_is_skipped() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(_state(text="## Checks\nnot_a_tool\ndocker_ps"))

    assert any(
        "unknown preflight tool" in line and "runbooks/x.md" in line
        for line in logger.lines
    )
    calls = _planned_calls(result)
    assert [call["name"] for call in calls] == ["docker_ps"]


async def test_demo_knowledge_checks_use_read_tools() -> None:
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
