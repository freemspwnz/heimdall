import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import Logger
from heimdall.infrastructure.agent.tools import Docker
from tests.support import RecordingLogger, SilentLogger

JsonBody = dict[str, object] | list[object]


def _response(status: int, body: JsonBody | str | bytes) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    if isinstance(body, bytes):
        resp.read = AsyncMock(return_value=body)
        resp.text = AsyncMock(return_value=body.decode("utf-8", errors="replace"))
    else:
        payload = body if isinstance(body, str) else json.dumps(body)
        resp.text = AsyncMock(return_value=payload)
        resp.read = AsyncMock(return_value=payload.encode())
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _client(session: MagicMock, logger: Logger | None = None) -> Docker:
    return Docker("unix:///var/run/docker.sock", session, logger or SilentLogger())


@pytest.mark.asyncio
async def test_docker_ps_formats_containers() -> None:
    session = MagicMock()
    session.get = MagicMock(
        return_value=_response(
            200,
            [
                {
                    "Names": ["/postgres"],
                    "State": "running",
                    "Status": "Up 6 days (healthy)",
                }
            ],
        )
    )
    obs = await _client(session).ps()
    assert obs.ok is True
    assert any(c.container == "postgres" for c in obs.containers)
    text = obs.for_model()
    assert "postgres" in text
    assert "healthy" in text.lower() or "running" in text.lower()
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    params = session.get.call_args.kwargs["params"]
    assert url == "http://localhost/containers/json"
    assert params["all"] == "1"


@pytest.mark.asyncio
async def test_restart_postgres_blocked_without_http() -> None:
    session = MagicMock()
    session.post = MagicMock()
    obs = await _client(session).restart("postgres")
    assert obs.ok is False
    assert "forbidden" in (obs.error or "").lower()
    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_restart_vaultwarden_allowed() -> None:
    session = MagicMock()
    session.post = MagicMock(return_value=_response(204, ""))
    obs = await _client(session).restart("vaultwarden")
    assert obs.ok is True
    session.post.assert_called()
    url = session.post.call_args.args[0]
    assert url == "http://localhost/containers/vaultwarden/restart"


@pytest.mark.asyncio
async def test_restart_jellyfin_allowed() -> None:
    session = MagicMock()
    session.post = MagicMock(return_value=_response(204, ""))
    obs = await _client(session).restart("jellyfin")
    assert obs.ok is True
    session.post.assert_called()
    url = session.post.call_args.args[0]
    assert url == "http://localhost/containers/jellyfin/restart"


@pytest.mark.asyncio
async def test_restart_gitea_allowed() -> None:
    session = MagicMock()
    session.post = MagicMock(return_value=_response(204, ""))
    obs = await _client(session).restart("gitea")
    assert obs.ok is True
    session.post.assert_called()
    url = session.post.call_args.args[0]
    assert url == "http://localhost/containers/gitea/restart"


@pytest.mark.asyncio
async def test_docker_inspect_returns_container_state() -> None:
    body: dict[str, object] = {
        "Name": "/postgres",
        "RestartCount": 2,
        "State": {
            "Status": "running",
            "OOMKilled": False,
            "ExitCode": 0,
            "StartedAt": "2026-01-01T00:00:00Z",
            "Health": {"Status": "healthy", "Log": [{"Output": "x" * 5000}]},
        },
        "Config": {"Env": ["SECRET=1"]},
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    obs = await _client(session).inspect("postgres")
    assert obs.ok is True
    assert obs.container == "postgres"
    assert obs.health == "healthy"
    assert obs.restart_count == 2
    assert "SECRET" not in obs.for_model()
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    assert url == "http://localhost/containers/postgres/json"


@pytest.mark.asyncio
async def test_docker_logs_returns_text() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, "ready for connections"))
    obs = await _client(session).logs("postgres")
    assert obs.ok is True
    assert "ready for connections" in obs.lines
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    params = session.get.call_args.kwargs["params"]
    assert url == "http://localhost/containers/postgres/logs"
    assert params["stdout"] == "1"
    assert params["stderr"] == "1"
    assert params["tail"] == "100"


@pytest.mark.asyncio
async def test_docker_ps_http_500_is_observation_error() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "engine down"))
    obs = await _client(session).ps()
    assert obs.ok is False
    assert "500" in (obs.error or "")


@pytest.mark.asyncio
async def test_docker_ps_timeout_becomes_observation_error() -> None:
    session = MagicMock()

    class _Timeout:
        async def __aenter__(self) -> None:
            raise TimeoutError("slow")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_Timeout())
    obs = await _client(session).ps()
    assert obs.ok is False
    assert obs.error


@pytest.mark.asyncio
async def test_docker_ps_client_error_becomes_observation_error() -> None:
    session = MagicMock()

    class _ClientErr:
        async def __aenter__(self) -> None:
            raise HttpError("boom")

        async def __aexit__(self, *args: object) -> None:
            return None

    session.get = MagicMock(return_value=_ClientErr())
    obs = await _client(session).ps()
    assert obs.ok is False
    assert "boom" in (obs.error or "")


@pytest.mark.asyncio
async def test_docker_logs_demuxes_multiplexed_frames() -> None:
    payload = b"ready for connections\n"
    frame = b"\x01\x00\x00\x00" + len(payload).to_bytes(4, "big") + payload
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, frame))
    obs = await _client(session).logs("postgres")
    assert obs.ok is True
    assert obs.lines == "ready for connections\n"


@pytest.mark.asyncio
async def test_docker_http_500_error_is_truncated() -> None:
    huge = "x" * 8000
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, huge))
    obs = await _client(session).ps()
    assert obs.ok is False
    assert obs.error is not None
    assert len(obs.error) <= 4010
    assert "500" in obs.error


@pytest.mark.asyncio
async def test_docker_ps_logs_ok_summary() -> None:
    session = MagicMock()
    session.get = MagicMock(
        return_value=_response(
            200,
            [
                {
                    "Names": ["/postgres"],
                    "State": "running",
                    "Status": "Up 6 days (healthy)",
                }
            ],
        )
    )
    logger = RecordingLogger()
    obs = await _client(session, logger).ps()
    assert obs.ok is True
    assert any("docker_ps" in line and "ok" in line for line in logger.lines)
    assert any("1 containers" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_docker_inspect_logs_container() -> None:
    body: dict[str, object] = {
        "Name": "/vaultwarden",
        "RestartCount": 0,
        "State": {"Status": "running", "ExitCode": 0},
    }
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, body))
    logger = RecordingLogger()
    await _client(session, logger).inspect("vaultwarden")
    assert any(
        "docker_inspect" in line and "vaultwarden" in line for line in logger.lines
    )


@pytest.mark.asyncio
async def test_docker_logs_logs_container_and_tail() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(200, "ready"))
    logger = RecordingLogger()
    await _client(session, logger).logs("postgres", tail=50)
    assert any(
        "docker_logs" in line and "postgres" in line and "tail=50" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_docker_restart_logs_forbidden() -> None:
    session = MagicMock()
    logger = RecordingLogger()
    obs = await _client(session, logger).restart("postgres")
    assert obs.ok is False
    assert any(
        "docker_restart" in line and "postgres" in line and "failed" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_docker_ps_logs_failure() -> None:
    session = MagicMock()
    session.get = MagicMock(return_value=_response(500, "engine down"))
    logger = RecordingLogger()
    obs = await _client(session, logger).ps()
    assert obs.ok is False
    assert any("docker_ps" in line and "failed" in line for line in logger.lines)
