import subprocess
import sys
from contextlib import asynccontextmanager
from typing import Any

import pytest
from heimdall import entrypoints
from heimdall.infrastructure.taskiq.queue import TaskiqQueueManager

_IMPORT_CHECK = """
import sys
import heimdall.entrypoints
heavy = {
    "heimdall.infrastructure.agent",
    "heimdall.infrastructure.container",
    "langgraph",
    "langchain_gigachat",
    "sentence_transformers",
    "torch",
}
print(sorted(heavy & set(sys.modules)))
"""


async def test_serve_starts_with_redis_and_listen_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    configs: list[Any] = []
    opened: list[str] = []

    class FakeServer:
        def __init__(self, config: Any) -> None:
            configs.append(config)

        async def serve(self) -> None:
            return None

    @asynccontextmanager
    async def fake_queue(redis_url: str, logger: Any):
        opened.append(redis_url)
        yield TaskiqQueueManager.__new__(TaskiqQueueManager)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(entrypoints, "build_queue_manager", fake_queue)
    monkeypatch.setattr(entrypoints.uvicorn, "Server", FakeServer)
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setenv("HEIMDALL_LISTEN", "127.0.0.1:9000")

    assert await entrypoints.serve() == 0

    [config] = configs
    assert (config.host, config.port) == ("127.0.0.1", 9000)
    assert opened == ["redis://127.0.0.1:1/0"]
    assert isinstance(config.app.state.queue_manager, TaskiqQueueManager)


def test_serve_does_not_import_graph_or_models() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"
