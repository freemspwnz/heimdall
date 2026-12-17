import asyncio

from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import Logger

from ...settings import Settings
from .gigachat import build_giga_embedder
from .local import LocalEmbedder, load_sentence_transformer


def build_embedder(
    settings: Settings, semaphore: asyncio.Semaphore, logger: Logger
) -> Embeddings:
    return (
        build_giga_embedder(settings, semaphore, logger)
        if settings.embedder == "gigachat"
        else LocalEmbedder(
            model=load_sentence_transformer(settings.local_embedder_model),
            logger=logger,
        )
    )
