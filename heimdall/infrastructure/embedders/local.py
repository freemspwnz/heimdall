from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.embeddings import Embeddings

from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.application.protocols import Logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def load_sentence_transformer(model_name: str) -> SentenceTransformer:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "sentence-transformers is not installed; run: uv sync --group embeddings"
        ) from exc
    return SentenceTransformer(model_name)


class LocalEmbedder(Embeddings):
    """Local E5-style embedder via sentence-transformers."""
    
    _QUERY_PREFIX = "query: "
    _PASSAGE_PREFIX = "passage: "
    
    def __init__(self, *, model: SentenceTransformer, logger: Logger) -> None:
        self._model = model
        self._logger = logger
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, query=False)
    
    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], query=True)[0]

    def _encode(self, texts: list[str], *, query: bool) -> list[list[float]]:
        if not texts:
            return []
        kind = "query" if query else "documents"
        self._logger.info("embed {} count={}", kind, len(texts))
        prefix = self._QUERY_PREFIX if query else self._PASSAGE_PREFIX
        prefixed = [prefix + text for text in texts]
        try:
            raw = self._model.encode(prefixed, normalize_embeddings=True)
        except Exception as exc:
            self._logger.exception("embed failed kind={}", kind)
            raise EmbeddingsUnavailable(str(exc)) from exc
        return [[float(v) for v in vector] for vector in raw]