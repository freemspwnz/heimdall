import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import Logger
from heimdall.infrastructure.agent.tools import Loki
from heimdall.infrastructure.constants import MAX_OBSERVATION_LINES
from tests.support import RecordingLogger, SilentLogger


def _response(status: int, body: dict[str, object] | str) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    payload = body if isinstance(body, str) else json.dumps(body)
    resp.text = AsyncMock(return_value=payload)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _client(session: MagicMock, logger: Logger | None = None) -> Loki:
    return Loki("http://loki:3100", session, logger or SilentLogger())


@pytest.mark.asyncio
async def test_loki_query_ok_truncates_and_flattens() -> None:
    body: dict[str, object] = {
        "data": {
            "result": [
                {
                    "stream": {"container": "postgres"},
                    "values": [[str(i), f"log-{i}"] for i in range(120)],
                }
            ]
        }
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).query("postgres", since="15m")
    assert obs.ok is True
    payload_lines = obs.lines.splitlines()
    assert len(payload_lines) <= 100
    assert payload_lines == [f"container=postgres log-{i}" for i in range(20, 120)]
    assert "log-0" not in obs.lines
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    params = session.get.call_args.kwargs["params"]
    assert url.endswith("/loki/api/v1/query_range")
    assert params["query"] == '{container_name="postgres"}'
    assert params["direction"] == "backward"
    assert params["limit"] == str(MAX_OBSERVATION_LINES)


@pytest.mark.asyncio
async def test_loki_prefixes_container_name_label() -> None:
    body: dict[str, object] = {
        "data": {
            "result": [
                {
                    "stream": {
                        "container_name": "postgres",
                        "service_name": "postgres",
                    },
                    "values": [["100", "FATAL: sorry"]],
                }
            ]
        }
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).query("postgres")
    assert obs.lines == "container_name=postgres FATAL: sorry"


@pytest.mark.asyncio
async def test_loki_timeout_becomes_observation_error() -> None:
    session = MagicMock()

    class _Timeout:
        async def __aenter__(self) -> None:
            raise TimeoutError("slow")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_Timeout())
    obs = await _client(session).query("postgres")
    assert obs.ok is False
    assert obs.error


@pytest.mark.asyncio
async def test_loki_http_500_is_observation_error() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "nope"))
    obs = await _client(session).query("traefik")
    assert obs.ok is False
    assert "500" in (obs.error or "")


@pytest.mark.asyncio
async def test_loki_client_error_becomes_observation_error() -> None:
    session = MagicMock()

    class _ClientErr:
        async def __aenter__(self) -> None:
            raise HttpError("boom")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_ClientErr())
    obs = await _client(session).query("postgres")
    assert obs.ok is False
    assert "boom" in (obs.error or "")


@pytest.mark.asyncio
async def test_loki_http_500_error_is_truncated() -> None:
    huge = "x" * 8000
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, huge))
    obs = await _client(session).query("traefik")
    assert obs.ok is False
    assert obs.error is not None
    assert len(obs.error) <= 4010
    assert "500" in obs.error


@pytest.mark.asyncio
async def test_loki_empty_streams_is_ok() -> None:
    body: dict[str, object] = {"data": {"result": []}}
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).query("missing")
    assert obs.ok is True
    assert "no streams" in obs.summary


@pytest.mark.asyncio
async def test_loki_query_logs_args_and_ok() -> None:
    body: dict[str, object] = {
        "data": {
            "result": [
                {
                    "stream": {"container_name": "postgres"},
                    "values": [["1", "FATAL"]],
                }
            ]
        }
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    logger = RecordingLogger()
    obs = await _client(session, logger).query(
        "postgres", filter='|= "FATAL"', since="1h"
    )
    assert obs.ok is True
    assert any(
        "loki_query" in line
        and "postgres" in line
        and "since=1h" in line
        and "FATAL" in line
        for line in logger.lines
    )
    assert any("loki_query" in line and "ok" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_loki_query_logs_failure() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "nope"))
    logger = RecordingLogger()
    obs = await _client(session, logger).query("traefik")
    assert obs.ok is False
    assert any("loki_query" in line and "failed" in line for line in logger.lines)
