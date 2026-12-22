from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from langchain_core.embeddings import Embeddings

from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.application.protocols import Logger

from .prefixes import _apply_prefix

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@cache
def load_sentence_transformer(model_name: str) -> SentenceTransformer:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "sentence-transformers is not installed; run: uv sync --group transformers"
        ) from exc
    return SentenceTransformer(model_name)


class LocalEmbedder(Embeddings):
    def __init__(
        self,
        *,
        query_prefix: str,
        passage_prefix: str,
        model: SentenceTransformer,
        logger: Logger,
    ) -> None:
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._model = model
        self._logger = logger.bind(module=self.__class__.__name__)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], query=True)[0]

    def _encode(self, texts: list[str], *, query: bool) -> list[list[float]]:
        if not texts:
            return []
        kind = "query" if query else "documents"
        self._logger.debug("embed {} count={}", kind, len(texts))
        prefix = self._query_prefix if query else self._passage_prefix
        prefixed = _apply_prefix(texts, prefix)
        try:
            raw = self._model.encode(prefixed, normalize_embeddings=True)
        except Exception as exc:
            self._logger.exception("embed failed kind={}", kind)
            raise EmbeddingsUnavailable(str(exc)) from exc
        return [[float(v) for v in vector] for vector in raw]
