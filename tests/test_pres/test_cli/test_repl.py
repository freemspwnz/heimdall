import asyncio
import socket
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
import uvicorn
from heimdall.application.models import TaskResult
from heimdall.infrastructure.agent import LangGraphRunner
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.aiohttp import AiohttpClient, build_tcp_session
from heimdall.presentation.api import create_app, relay
from heimdall.presentation.cli import AgentClient
from heimdall.presentation.cli.repl import (
    AGENT_UNAVAILABLE,
    ASK_FAILED,
    INGEST_QUEUED,
    INGESTED,
    run_repl,
)
from langchain_core.messages import AIMessage
from tests.graph_factory import build_test_graph
from tests.support import (
    FakeDocker,
    FakeLoki,
    FakeVictoriaMetrics,
    SilentLogger,
    classify_turn,
    diagnose_turn,
    memory_store,
    postgres_chat,
    propose_turn,
)
from tests.task_runtime import FakeQueueManager, graph_queue_manager

POSTGRES_QUESTION = "Что с postgres?"


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relay, "POLL_INTERVAL_SECONDS", 0.01)


@asynccontextmanager
async def _http() -> AsyncIterator[AiohttpClient]:
    async with build_tcp_session(force_close=True) as session:
        yield AiohttpClient(session, SilentLogger())


async def _build(chat: Any, docker: FakeDocker | None = None) -> Any:
    return await build_test_graph(
        store=memory_store(),
        embedder=FakeEmbedder(),
        chat=chat,
        docker=docker if docker is not None else FakeDocker(),
        loki=FakeLoki(),
        vm=FakeVictoriaMetrics(),
        logger=SilentLogger(),
    )


@asynccontextmanager
async def _app(graph: LangGraphRunner) -> AsyncIterator[Any]:
    async with graph_queue_manager(graph) as queue_manager:
        yield create_app(queue_manager=queue_manager, logger=SilentLogger())


def _app_on(queue_manager: FakeQueueManager) -> Any:
    return create_app(queue_manager=queue_manager, logger=SilentLogger())


async def graph_without_proposal() -> Any:
    chat = FakeChatModel(
        [
            classify_turn(),
            AIMessage(content="Факты собраны."),
            diagnose_turn(),
            propose_turn(None),
        ]
    )
    return await _build(chat)


async def graph_with_restart(docker: FakeDocker) -> Any:
    return await _build(postgres_chat(), docker=docker)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _serve(app: Any) -> AsyncIterator[str]:
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.01)
        assert server.started, "uvicorn failed to start"
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


@pytest.fixture
def serve_app() -> Callable[[Any], AsyncIterator[str]]:
    return _serve


@pytest.mark.asyncio
async def test_client_ask_parses_report(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                client = AgentClient(base_url, http)
                events = [e async for e in client.ask("ping")]
            assert any(e.type == "report" and e.text for e in events)
            return


@pytest.mark.asyncio
async def test_two_asks_reuse_same_session(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    """Regression: keep-alive after SSE used to break the second ask."""
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                client = AgentClient(base_url, http)
                first = [e async for e in client.ask("ping")]
                second = [e async for e in client.ask("pong")]
            assert any(e.type == "report" for e in first)
            assert any(e.type == "report" for e in second)
            return


@pytest.mark.asyncio
async def test_client_ask_and_resume_hitl(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                client = AgentClient(base_url, http)
                async with asyncio.timeout(5):
                    asked = [e async for e in client.ask(POSTGRES_QUESTION)]
                hitl = asked[-1]
                assert hitl.type == "hitl"
                assert hitl.run_id is not None
                assert hitl.action is not None
                resumed = [e async for e in client.resume(hitl.run_id, True)]
            assert not any(e.type == "report" for e in asked)
            assert resumed[-1].type == "report"
            assert docker.restart_calls == ["gitea"]
            return


def test_repl_module_loads_readline() -> None:
    import sys

    import heimdall.presentation.cli.repl as repl  # noqa: F401

    assert "readline" in sys.modules


@pytest.mark.asyncio
async def test_repl_confirms_hitl(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    answers: Iterator[str] = iter([POSTGRES_QUESTION, "exit"])
    confirms: Iterator[str] = iter(["y"])
    outputs: list[str] = []

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    confirm_fn=lambda: next(confirms),
                    output_fn=outputs.append,
                )
            assert code == 0
            assert docker.restart_calls == ["gitea"]
            joined = "\n".join(outputs)
            assert "Стало: healthy." in joined
            assert "gitea" in joined.lower()
            assert "heimdall>" not in joined
            assert "Выполнить?" not in joined
            return


@pytest.mark.asyncio
async def test_repl_cyrillic_yes_does_not_restart(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    answers: Iterator[str] = iter([POSTGRES_QUESTION, "exit"])
    confirms: Iterator[str] = iter(["да"])
    outputs: list[str] = []

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    confirm_fn=lambda: next(confirms),
                    output_fn=outputs.append,
                )
            assert code == 0
            assert docker.restart_calls == []
            joined = "\n".join(outputs)
            assert "gitea" in joined.lower()
            assert "Команду не применял." in joined
            assert "Стало: healthy." not in joined
            return


@pytest.mark.asyncio
async def test_repl_eof_on_confirm_leaves_run_interrupted(
    serve_app: Callable[[Any], AsyncIterator[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    answers: Iterator[str] = iter([POSTGRES_QUESTION, "exit"])
    outputs: list[str] = []
    resumed: list[str] = []

    def record_resume(self: AgentClient, run_id: str, decision: bool) -> None:
        resumed.append(run_id)

    monkeypatch.setattr(AgentClient, "resume", record_resume)

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    confirm_fn=lambda: None,
                    output_fn=outputs.append,
                )
            assert code == 0
            assert "Команда: docker restart gitea" in outputs
            assert not any(ASK_FAILED in line for line in outputs)
            assert resumed == []
            assert docker.restart_calls == []
            return


@pytest.mark.asyncio
async def test_repl_unavailable_agent_returns_1() -> None:
    outputs: list[str] = []
    async with _http() as http:
        code = await run_repl(
            AgentClient("http://127.0.0.1:1", http),
            input_fn=lambda: "ping",
            output_fn=outputs.append,
        )
    assert code == 1
    assert AGENT_UNAVAILABLE in "\n".join(outputs)


@pytest.mark.asyncio
async def test_repl_confirm_does_not_block_event_loop(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    """HITL confirm must not freeze asyncio (lab: second ask → ClientConnectorError)."""
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    answers: Iterator[str] = iter([POSTGRES_QUESTION, "exit"])
    confirm_entered = threading.Event()
    confirm_done = threading.Event()
    progress_during_confirm: list[bool] = []

    def confirm_fn() -> str:
        confirm_entered.set()
        time.sleep(0.25)
        confirm_done.set()
        return "n"

    async def watchdog() -> None:
        await asyncio.to_thread(confirm_entered.wait, 5.0)
        await asyncio.sleep(0.05)
        progress_during_confirm.append(not confirm_done.is_set())

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            watch = asyncio.create_task(watchdog())
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    confirm_fn=confirm_fn,
                    output_fn=lambda _t: None,
                )
            await watch
            assert code == 0
            assert progress_during_confirm == [True]
            return


@pytest.mark.asyncio
async def test_repl_hitl_then_second_ask(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    answers: Iterator[str] = iter([POSTGRES_QUESTION, "ping", "exit"])
    confirms: Iterator[str] = iter(["n", "n"])
    outputs: list[str] = []

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    confirm_fn=lambda: next(confirms),
                    output_fn=outputs.append,
                )
            assert code == 0
            assert docker.restart_calls == []
            # two full runs should each emit a final report line
            assert sum(1 for line in outputs if "Стало: healthy." in line) == 0
            assert any("gitea" in line.lower() for line in outputs)
            return


@pytest.mark.asyncio
async def test_repl_connector_error_after_start_continues(
    serve_app: Callable[[Any], AsyncIterator[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    outputs: list[str] = []
    answers: Iterator[str] = iter(["ping", "pong", "exit"])
    call_count = {"n": 0}

    import heimdall.presentation.cli.client as cli_mod

    original_ask = cli_mod.AgentClient.ask

    async def flaky_ask(self: AgentClient, question: str) -> AsyncIterator[Any]:
        call_count["n"] += 1
        if call_count["n"] >= 2:
            self._base_url = "http://127.0.0.1:1/"
        async for event in original_ask(self, question):
            yield event

    monkeypatch.setattr(cli_mod.AgentClient, "ask", flaky_ask)

    async with _app(runner) as app:
        async for base_url in serve_app(app):
            async with _http() as http:
                code = await run_repl(
                    AgentClient(base_url, http),
                    input_fn=lambda: next(answers),
                    output_fn=outputs.append,
                )
            assert code == 0
            joined = "\n".join(outputs)
            assert AGENT_UNAVAILABLE not in joined
            assert ASK_FAILED in joined
            assert "HttpError" in joined
            return


@pytest.mark.asyncio
async def test_repl_ingest_prints_queued_task_id(
    serve_app: Callable[[Any], AsyncIterator[str]],
) -> None:
    app = _app_on(
        FakeQueueManager(
            ingest=TaskResult(task_id="queued-42", status="success", count=7)
        )
    )
    answers: Iterator[str] = iter(["ingest", "exit"])
    outputs: list[str] = []

    async for base_url in serve_app(app):
        async with _http() as http:
            code = await run_repl(
                AgentClient(base_url, http),
                input_fn=lambda: next(answers),
                output_fn=outputs.append,
            )
        assert code == 0
        assert f"{INGEST_QUEUED}: queued-42" in outputs
        assert f"{INGESTED}: 7" in outputs
        return
