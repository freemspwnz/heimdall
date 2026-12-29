from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    redis_url: str = "redis://redis:6379/0"
    heimdall_listen: str = "0.0.0.0:8080"
    log_level: str = "INFO"

    @staticmethod
    def parse_listen(listen: str) -> tuple[str, int]:
        host, port = listen.rsplit(":", 1)
        return host, int(port)
