import pytest
from heimdall.infrastructure.agent.graph.nodes.context import _facts_block
from heimdall.infrastructure.agent.tools import ReadToolkit
from heimdall.infrastructure.agent.tools.toolkit import (
    DOCKER_INSPECT,
    DOCKER_LOGS,
    DOCKER_PS,
    LOKI_QUERY,
    VM_QUERY,
)
from langchain_core.messages import AIMessage, ToolMessage
from tests.support import FakeDocker, FakeLoki, FakeVictoriaMetrics


def _toolkit() -> ReadToolkit:
    return ReadToolkit(FakeDocker(), FakeLoki(), FakeVictoriaMetrics())


def _by_name(toolkit: ReadToolkit) -> dict[str, object]:
    return {t.name: t for t in toolkit.get_tools()}


@pytest.mark.asyncio
async def test_loki_query_keeps_container_and_default_window() -> None:
    tools = _by_name(_toolkit())
    content, artifact = await tools[LOKI_QUERY].coroutine(
        container="postgres", filter='|= "fatal"'
    )
    assert "postgres" in content
    assert artifact.container == "postgres"
    assert artifact.since == "15m"
    assert artifact.filter == '|= "fatal"'


@pytest.mark.asyncio
async def test_docker_logs_keep_container_name() -> None:
    tools = _by_name(_toolkit())
    content, artifact = await tools[DOCKER_LOGS].coroutine(
        container="postgres", tail=20
    )
    assert artifact.container == "postgres"
    assert artifact.tail == 20
    assert "postgres" in content


@pytest.mark.asyncio
async def test_other_reads_keep_their_call() -> None:
    tools = _by_name(_toolkit())
    _, inspect = await tools[DOCKER_INSPECT].coroutine(container="traefik")
    _, ps = await tools[DOCKER_PS].coroutine()
    _, metric = await tools[VM_QUERY].coroutine(query="pg_up")
    assert inspect.container == "traefik"
    assert ps.ok is True
    assert metric.query == "pg_up"


def test_facts_block_prints_call_and_skips_empty_fields() -> None:
    text = _facts_block(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": LOKI_QUERY,
                        "args": {
                            "container": "postgres",
                            "since": "15m",
                        },
                        "id": "1",
                        "type": "tool_call",
                    },
                    {
                        "name": DOCKER_PS,
                        "args": {},
                        "id": "2",
                        "type": "tool_call",
                    },
                ],
            ),
            ToolMessage(
                content="FATAL: x",
                tool_call_id="1",
                name=LOKI_QUERY,
                artifact={"ok": True, "error": None},
            ),
            ToolMessage(
                content="running",
                tool_call_id="2",
                name=DOCKER_PS,
                artifact={"ok": True, "error": None},
            ),
        ]
    )
    assert "loki_query target=postgres since=15m" in text
    assert "FATAL: x" in text
    assert "[docker_ps] ок" in text
    assert "running" in text


@pytest.mark.asyncio
async def test_toolkit_returns_content_and_artifact() -> None:
    tools = _by_name(ReadToolkit(FakeDocker(), FakeLoki(), FakeVictoriaMetrics()))
    content, artifact = await tools[DOCKER_INSPECT].coroutine(container="gitea")
    assert isinstance(content, str)
    assert artifact.ok is True
    assert artifact.container == "gitea"
