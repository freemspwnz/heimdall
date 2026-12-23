import pytest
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
from tests.support import (
    PROJECT_ROOT,
    RecordingLogger,
    SilentLogger,
    runbook_store,
)

SOURCE = "runbooks/x.md"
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


def _chunk(text: str, h2: str | None = None, source: str = SOURCE) -> Document:
    metadata = {"source": source}
    if h2 is not None:
        metadata["h2"] = h2
    return Document(page_content=text, metadata=metadata)


def _state(*documents: Document, runbooks: list[str] | None = None) -> dict:
    return {
        "question": "q",
        "documents": list(documents),
        "messages": [],
        "runbooks": ["x.md"] if runbooks is None else runbooks,
    }


def _planned_calls(result: dict) -> list[dict]:
    messages = result.get("messages") or []
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, AIMessage)
    return list(message.tool_calls or [])


async def test_checks_chunk_runs_and_leaves_documents() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]
    when = _chunk("# X\n## Когда\nbefore", "Когда")
    after = _chunk("## After\nafter", "After")
    # The header splitter leaves two trailing spaces on some lines.
    checks = _chunk(
        "## Checks  \ndocker_ps\n\ndocker_inspect container=postgres  ", "Checks"
    )

    result = await node(_state(when, checks, after))

    assert result["documents"] == [when, after]
    calls = _planned_calls(result)
    assert [call["id"] for call in calls] == ["preflight-1", "preflight-2"]
    assert [call["name"] for call in calls] == ["docker_ps", "docker_inspect"]
    assert calls[1]["args"] == {"container": "postgres"}
    assert logger.lines == ["preflight planned count=2 tools=docker_ps,docker_inspect"]


async def test_every_checks_chunk_runs_in_document_order() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    nested = _chunk("### Nested\nloki_query container=postgres since=30m", "Checks")
    nested.metadata["h3"] = "Nested"

    result = await node(
        _state(
            _chunk("## Checks\ndocker_inspect container=postgres", "Checks"),
            nested,
            _chunk("## Mid\nbetween", "Mid"),
            _chunk("## Checks\ndocker_ps", "Checks", source="runbooks/y.md"),
            runbooks=["x.md", "y.md"],
        )
    )

    assert [doc.page_content for doc in result["documents"]] == ["## Mid\nbetween"]
    calls = _planned_calls(result)
    assert [(call["id"], call["name"]) for call in calls] == [
        ("preflight-1", "docker_inspect"),
        ("preflight-2", "loki_query"),
        ("preflight-3", "docker_ps"),
    ]


async def test_quoted_value_and_first_equals() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(
        _state(
            _chunk(
                "## Checks\n"
                'loki_query container=postgres filter=|="fatal" since=30m\n'
                'docker_logs container="traefik x" tail=100\n',
                "Checks",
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


async def test_empty_checks_chunk_is_removed_without_calls() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    result = await node(_state(_chunk("## Checks", "Checks")))

    assert result == {"documents": []}


@pytest.mark.parametrize("h2", [None, "Restart", "checks", "Checks extra"])
async def test_other_sections_are_left_alone(h2: str | None) -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    doc = _chunk("docker_ps", h2)

    assert await node(_state(doc)) == {"documents": [doc]}


@pytest.mark.parametrize("source", ["inventory.md", "runbooks/other.md", ""])
async def test_foreign_document_disables_checks(source: str) -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    documents = [
        _chunk("## Checks\ndocker_ps", "Checks"),
        _chunk("hit", source=source),
    ]

    assert await node(_state(*documents)) == {"documents": documents}


async def test_document_without_source_disables_checks() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    documents = [
        _chunk("## Checks\ndocker_ps", "Checks"),
        Document(page_content="hit"),
    ]

    assert await node(_state(*documents)) == {"documents": documents}


async def test_no_selected_runbooks_disables_checks() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]
    doc = _chunk("## Checks\ndocker_ps", "Checks")

    assert await node(_state(doc, runbooks=[])) == {"documents": [doc]}


async def test_no_documents_is_noop() -> None:
    node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

    assert await node(_state()) == {"documents": []}


async def test_bad_line_and_unknown_tool_are_skipped() -> None:
    logger = RecordingLogger()
    node = preflight(FakeToolkit(), logger)  # type: ignore[arg-type]

    result = await node(
        _state(_chunk("## Checks\nnot-a-call\nnot_a_tool\ndocker_ps", "Checks"))
    )

    assert [call["name"] for call in _planned_calls(result)] == ["docker_ps"]
    assert logger.lines[:2] == [
        "bad preflight line source=runbooks/x.md: not-a-call",
        "unknown preflight tool source=runbooks/x.md: not_a_tool",
    ]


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
        text = (RUNBOOKS_DIR / filename).read_text(encoding="utf-8")
        store = await runbook_store({filename: text})
        documents = await store.aget_by_meta({})
        node = preflight(FakeToolkit(), SilentLogger())  # type: ignore[arg-type]

        result = await node(_state(*documents, runbooks=[filename]))

        calls = _planned_calls(result)
        assert calls, filename
        assert {call["name"] for call in calls} <= allowed_names
        for call in calls:
            name = call["name"]
            missing = required_args[name] - set(call["args"])
            assert not missing, (filename, name, call["args"], missing)
        assert result["documents"]
        assert all("Checks" != doc.metadata["h2"] for doc in result["documents"])
