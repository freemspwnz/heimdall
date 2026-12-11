from langchain_gigachat import GigaChat

from heimdall.application.protocols import Logger

from ...settings import Settings
from .callback import ModelLogHandler


def build_gigachat(settings: Settings, logger: Logger) -> GigaChat:
    return GigaChat(
        base_url=settings.gigachat_base_url,
        credentials=settings.gigachat_credentials,
        scope=settings.gigachat_scope,
        model=settings.gigachat_chat_model,
        verify_ssl_certs=settings.gigachat_verify_ssl,
        callbacks=[ModelLogHandler(settings.gigachat_chat_model, logger)],
    )
