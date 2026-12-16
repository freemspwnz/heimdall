import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import Logger
from heimdall.infrastructure.agent.tools import VictoriaMetrics
from tests.support import RecordingLogger, SilentLogger


def _response(status: int, body: dict[str, object] | str) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    payload = body if isinstance(body, str) else json.dumps(body)
    resp.text = AsyncMock(return_value=payload)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _client(session: MagicMock, logger: Logger | None = None) -> VictoriaMetrics:
    return VictoriaMetrics("http://vm:8428", session, logger or SilentLogger())


@pytest.mark.asyncio
async def test_vm_query_formats_vector() -> None:
    body: dict[str, object] = {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {
                    "metric": {"__name__": "pg_up", "instance": "postgres-exporter"},
                    "value": [1710000000, "1"],
                }
            ],
        },
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).query("pg_up")
    assert obs.ok is True
    assert "pg_up" in obs.series
    assert "1" in obs.series
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    params = session.get.call_args.kwargs["params"]
    assert url.endswith("/api/v1/query")
    assert params["query"] == "pg_up"


@pytest.mark.asyncio
async def test_vm_http_500_is_observation_error() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "boom"))
    obs = await _client(session).query("pg_up")
    assert obs.ok is False
    assert "500" in (obs.error or "")


@pytest.mark.asyncio
async def test_vm_timeout_becomes_observation_error() -> None:
    session = MagicMock()

    class _Timeout:
        async def __aenter__(self) -> None:
            raise TimeoutError("slow")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_Timeout())
    obs = await _client(session).query("pg_up")
    assert obs.ok is False
    assert obs.error


@pytest.mark.asyncio
async def test_vm_client_error_becomes_observation_error() -> None:
    session = MagicMock()

    class _ClientErr:
        async def __aenter__(self) -> None:
            raise HttpError("boom")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_ClientErr())
    obs = await _client(session).query("pg_up")
    assert obs.ok is False
    assert "boom" in (obs.error or "")


@pytest.mark.asyncio
async def test_vm_http_500_error_is_truncated() -> None:
    huge = "x" * 8000
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, huge))
    obs = await _client(session).query("pg_up")
    assert obs.ok is False
    assert obs.error is not None
    assert len(obs.error) <= 4010
    assert "500" in obs.error


@pytest.mark.asyncio
async def test_vm_empty_result_is_ok() -> None:
    body: dict[str, object] = {
        "status": "success",
        "data": {"resultType": "vector", "result": []},
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).query("pg_up")
    assert obs.ok is True
    assert obs.summary == "no data"


@pytest.mark.asyncio
async def test_vm_query_logs_args_and_ok() -> None:
    body: dict[str, object] = {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {
                    "metric": {"__name__": "pg_up"},
                    "value": [1710000000, "1"],
                }
            ],
        },
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    logger = RecordingLogger()
    obs = await _client(session, logger).query(query="pg_up", job="postgres")
    assert obs.ok is True
    assert any(
        "vm_query" in line and "pg_up" in line and "job=postgres" in line
        for line in logger.lines
    )
    assert any("vm_query" in line and "ok" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_vm_query_logs_failure() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "boom"))
    logger = RecordingLogger()
    obs = await _client(session, logger).query("pg_up")
    assert obs.ok is False
    assert any("vm_query" in line and "failed" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_vm_query_logs_missing_args() -> None:
    session = MagicMock()
    logger = RecordingLogger()
    obs = await _client(session, logger).query()
    assert obs.ok is False
    assert any("vm_query" in line and "failed" in line for line in logger.lines)
