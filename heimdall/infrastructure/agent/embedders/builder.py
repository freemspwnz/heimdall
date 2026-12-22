import asyncio

from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import Logger

from ...settings import Settings
from .gigachat import build_giga_embedder
from .local import LocalEmbedder, load_sentence_transformer
from .prefixes import _embedder_prefixes


def build_embedder(
    settings: Settings, semaphore: asyncio.Semaphore, logger: Logger
) -> Embeddings:
    query_prefix, passage_prefix = _embedder_prefixes(settings.embedder_prefixes)
    return (
        build_giga_embedder(settings, semaphore, logger)
        if settings.embedder_type == "gigachat"
        else LocalEmbedder(
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            model=load_sentence_transformer(settings.embedder_model),
            logger=logger,
        )
    )

