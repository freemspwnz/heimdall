from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from langchain_core.cross_encoders import BaseCrossEncoder

from heimdall.application.exceptions import CrossEncoderUnavailable
from heimdall.application.protocols import Logger

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


def load_cross_encoder(model_name: str = DEFAULT_MODEL_NAME) -> CrossEncoder:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise CrossEncoderUnavailable(
            "sentence-transformers is not installed; run: uv sync --group transformers"
        ) from exc
    return cast("CrossEncoder", CrossEncoder(model_name))


class LocalCrossEncoder(BaseCrossEncoder):
    def __init__(self, *, model: CrossEncoder, logger: Logger) -> None:
        self._model = model
        self._logger = logger.bind(module=self.__class__.__name__)

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        if not text_pairs:
            return []
        self._logger.debug("score pairs={}", len(text_pairs))
        try:
            raw = self._model.predict(text_pairs, show_progress_bar=False)
        except Exception as exc:
            raise CrossEncoderUnavailable(str(exc)) from exc
        return self._as_scores(raw)

    @staticmethod
    def _as_scores(raw: Any) -> list[float]:
        values = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        if values and isinstance(values[0], list):
            values = [row[-1] for row in values]
        return [float(score) for score in values]
