import asyncio

from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import HttpClient, Logger

from ...settings import WorkerSettings
from .gigachat import build_giga_embedder
from .llamacpp import LlamaCppEmbeddings
from .local import LocalEmbedder, load_sentence_transformer
from .prefixes import _embedder_prefixes


def build_embeddings(
    settings: WorkerSettings,
    semaphore: asyncio.Semaphore,
    http: HttpClient,
    logger: Logger,
) -> Embeddings:
    query_prefix, passage_prefix = _embedder_prefixes(settings.embedder_prefixes)
    if settings.embedder_type == "gigachat":
        return build_giga_embedder(settings, semaphore, logger)
    if settings.embedder_type == "llamacpp":
        logger.debug(
            "building embedder, type: llamacpp, model: {}",
            settings.embedder_model,
        )
        return LlamaCppEmbeddings(
            settings.embedder_url,
            settings.embedder_model,
            query_prefix,
            passage_prefix,
            http,
            logger,
        )
    return LocalEmbedder(
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        model=load_sentence_transformer(settings.embedder_model),
        logger=logger,
    )
