import pytest
from heimdall.infrastructure.settings import CliSettings, ServerSettings, WorkerSettings
from pydantic import ValidationError


def test_worker_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("LOKI_URL", "http://127.0.0.1:3100")
    monkeypatch.delenv("VICTORIAMETRICS_URL", raising=False)
    monkeypatch.delenv("EMBEDDER_TYPE", raising=False)
    monkeypatch.delenv("EMBEDDER_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDER_PREFIXES", raising=False)
    monkeypatch.delenv("EMBEDDER_URL", raising=False)
    monkeypatch.delenv("CROSS_ENCODER_TYPE", raising=False)
    monkeypatch.delenv("CROSS_ENCODER_MODEL", raising=False)
    monkeypatch.delenv("CROSS_ENCODER_URL", raising=False)
    s = WorkerSettings(_env_file=None)
    assert s.gigachat_credentials == "secret-key"
    assert s.loki_url == "http://127.0.0.1:3100"
    assert s.victoriametrics_url == "http://127.0.0.1:8428"
    assert s.docker_host == "unix:///var/run/docker.sock"
    assert s.docker_socket_path == "/var/run/docker.sock"
    assert s.gigachat_base_url == "https://api.giga.chat/v1"
    assert s.embedder_type == "local"
    assert s.embedder_model == "intfloat/multilingual-e5-base"
    assert s.embedder_prefixes == "e5"
    assert s.embedder_url == "http://127.0.0.1:9931"
    assert s.cross_encoder_type == "local"
    assert s.cross_encoder_model == "BAAI/bge-reranker-v2-m3"
    assert s.cross_encoder_url == "http://127.0.0.1:9932"


def test_worker_settings_gigachat_ultra_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.delenv("GIGACHAT_BASE_URL", raising=False)
    monkeypatch.delenv("GIGACHAT_CHAT_MODEL", raising=False)
    s = WorkerSettings(_env_file=None)
    assert s.gigachat_base_url == "https://api.giga.chat/v1"
    assert s.gigachat_chat_model == "GigaChat-3-Ultra"


def test_worker_settings_optional_paths_and_gigachat_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.delenv("GIGACHAT_SCOPE", raising=False)
    monkeypatch.delenv("EMBEDDER_TYPE", raising=False)
    monkeypatch.delenv("EMBEDDER_MODEL", raising=False)
    monkeypatch.delenv("CHECKPOINT_PATH", raising=False)
    monkeypatch.delenv("KNOWLEDGE_DIR", raising=False)
    s = WorkerSettings(_env_file=None)
    assert s.gigachat_scope == "GIGACHAT_API_PERS"
    assert s.embedder_type == "local"
    assert s.embedder_model == "intfloat/multilingual-e5-base"
    assert s.checkpoint_path == "heimdall-checkpoints.sqlite"
    assert s.knowledge_dir.as_posix() == "docs/knowledge"


def test_worker_settings_gigachat_embedder_requires_embeddings_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("EMBEDDER_TYPE", "gigachat")
    monkeypatch.delenv("EMBEDDER_MODEL", raising=False)
    with pytest.raises(ValidationError, match="Embeddings"):
        WorkerSettings(_env_file=None)


def test_worker_settings_gigachat_embedder_accepts_embeddings_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("EMBEDDER_TYPE", "gigachat")
    monkeypatch.setenv("EMBEDDER_MODEL", "Embeddings")
    s = WorkerSettings(_env_file=None)
    assert s.embedder_type == "gigachat"
    assert s.embedder_model == "Embeddings"


def test_worker_settings_embedder_type_llamacpp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("EMBEDDER_TYPE", "llamacpp")
    monkeypatch.setenv("EMBEDDER_MODEL", "multilingual-e5-base")
    s = WorkerSettings(_env_file=None)
    assert s.embedder_type == "llamacpp"
    assert s.embedder_model == "multilingual-e5-base"


def test_worker_settings_embedder_prefixes_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("EMBEDDER_PREFIXES", "none")
    s = WorkerSettings(_env_file=None)
    assert s.embedder_prefixes == "none"


def test_server_settings_listen_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEIMDALL_LISTEN", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    s = ServerSettings(_env_file=None)
    assert s.heimdall_listen == "0.0.0.0:8080"
    assert s.redis_url == "redis://redis:6379/0"
    assert s.log_level == "INFO"
    assert s.parse_listen(s.heimdall_listen) == ("0.0.0.0", 8080)


def test_server_settings_do_not_need_worker_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.setenv("REDIS_URL", "redis://:pw@redis:6379/0")
    monkeypatch.setenv("HEIMDALL_LISTEN", "127.0.0.1:9000")
    s = ServerSettings(_env_file=None)
    assert s.redis_url == "redis://:pw@redis:6379/0"
    assert s.parse_listen(s.heimdall_listen) == ("127.0.0.1", 9000)


def test_cli_settings_url_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEIMDALL_URL", raising=False)
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    s = CliSettings(_env_file=None)
    assert s.heimdall_url == "http://127.0.0.1:8080"


def test_cli_settings_url_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEIMDALL_URL", "http://agent:8080")
    s = CliSettings(_env_file=None)
    assert s.heimdall_url == "http://agent:8080"


def test_worker_settings_log_level_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    s = WorkerSettings(_env_file=None)
    assert s.log_level == "DEBUG"


def test_worker_settings_log_level_defaults_to_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    s = WorkerSettings(_env_file=None)
    assert s.log_level == "INFO"


def test_worker_settings_rejects_non_unix_docker_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
    with pytest.raises(ValidationError, match="unix://"):
        WorkerSettings(_env_file=None)


def test_postgres_dsn_normalized_to_asyncpg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN", "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )
    s = WorkerSettings(_env_file=None)
    assert s.postgres_dsn == (
        "postgresql+asyncpg://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )


def test_postgres_dsn_asyncpg_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv(
        "POSTGRES_DSN",
        "postgresql+asyncpg://heimdall:heimdall@127.0.0.1:5432/heimdall",
    )
    s = WorkerSettings(_env_file=None)
    assert s.postgres_dsn == (
        "postgresql+asyncpg://heimdall:heimdall@127.0.0.1:5432/heimdall"
    )


def test_postgres_dsn_rejects_bad_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-key")
    monkeypatch.setenv("POSTGRES_DSN", "mysql://localhost/db")
    with pytest.raises(ValidationError, match="POSTGRES_DSN"):
        WorkerSettings(_env_file=None)
