import logging
from importlib.metadata import version
from pathlib import Path

import pytest
from heimdall.infrastructure.loguru import get_logger


def test_get_logger_masks_secrets(capsys: pytest.CaptureFixture[str]) -> None:
    credentials = "super-secret-token"
    dsn = "postgresql://heimdall:db-secret@127.0.0.1:5432/heimdall"
    log = get_logger(secrets=[credentials, dsn], level="INFO")
    log.info("cred {} dsn {}", credentials, dsn)
    written = capsys.readouterr().out
    assert "super-secret-token" not in written
    assert "db-secret" not in written
    assert "****" in written
    assert "heimdall" in written
    assert "wednesday" not in written
    assert version("heimdall") in written
    assert "INFO" in written
    assert not any(
        line.lstrip().startswith("{") for line in written.splitlines() if line
    )
    assert logging.getLogger("uvicorn.access").level == logging.WARNING


def test_log_level_comes_from_argument(capsys: pytest.CaptureFixture[str]) -> None:
    log = get_logger(secrets=[], level="ERROR")
    log.info("info-hidden")
    log.error("error-visible")
    written = capsys.readouterr().out
    assert "info-hidden" not in written
    assert "error-visible" in written


def test_loguru_and_get_logger_stay_inside_the_composition_root() -> None:
    root = Path("heimdall")
    allowed_factory_imports = {
        root / "entrypoints.py",
        root / "infrastructure" / "taskiq" / "events.py",
    }
    logger_pkg = root / "infrastructure" / "loguru"
    factory_imports = (
        "from heimdall.infrastructure.loguru import get_logger",
        "from ..loguru import get_logger",
        "from .loguru import get_logger",
        "from ...loguru import get_logger",
        "from ....loguru import get_logger",
    )
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path == logger_pkg or logger_pkg in path.parents:
            continue
        assert "from loguru" not in text
        assert "import loguru" not in text
        if path not in allowed_factory_imports:
            assert not any(item in text for item in factory_imports)
