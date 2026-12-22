from typing import Any

import pytest
from heimdall.application.exceptions import CrossEncoderUnavailable
from heimdall.infrastructure.agent.cross_encoders import (
    LocalCrossEncoder,
    load_cross_encoder,
)
from tests.support import SilentLogger


class _FakeModel:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        text_pairs: list[tuple[str, str]],
        *,
        show_progress_bar: bool = True,
    ) -> Any:
        self.calls.append(
            {
                "text_pairs": list(text_pairs),
                "show_progress_bar": show_progress_bar,
            }
        )
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _Array:
    def __init__(self, values: list[float] | list[list[float]]) -> None:
        self._values = values

    def tolist(self) -> list[float] | list[list[float]]:
        return list(self._values)


def test_local_cross_encoder_scores_pairs() -> None:
    model = _FakeModel([0.2, 0.9])
    encoder = LocalCrossEncoder(model=model, logger=SilentLogger())
    pairs = [("query", "doc a"), ("query", "doc b")]
    assert encoder.score(pairs) == [0.2, 0.9]
    assert model.calls[0]["text_pairs"] == pairs
    assert model.calls[0]["show_progress_bar"] is False


def test_local_cross_encoder_empty_input_returns_empty() -> None:
    model = _FakeModel([1.0])
    encoder = LocalCrossEncoder(model=model, logger=SilentLogger())
    assert encoder.score([]) == []
    assert model.calls == []


def test_local_cross_encoder_converts_array_scores() -> None:
    model = _FakeModel(_Array([0.1, 0.4]))
    encoder = LocalCrossEncoder(model=model, logger=SilentLogger())
    assert encoder.score([("query", "a"), ("query", "b")]) == [0.1, 0.4]


def test_local_cross_encoder_uses_last_logit_for_pair_scores() -> None:
    model = _FakeModel([[0.1, 0.8], [0.7, 0.3]])
    encoder = LocalCrossEncoder(model=model, logger=SilentLogger())
    assert encoder.score([("query", "a"), ("query", "b")]) == [0.8, 0.3]


def test_load_cross_encoder_missing_package_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "sentence_transformers":
            raise ImportError("missing")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(CrossEncoderUnavailable, match="sentence-transformers"):
        load_cross_encoder("BAAI/bge-reranker-v2-m3")


def test_local_cross_encoder_wraps_predict_errors() -> None:
    model = _FakeModel(RuntimeError("boom"))
    encoder = LocalCrossEncoder(model=model, logger=SilentLogger())
    with pytest.raises(CrossEncoderUnavailable, match="boom"):
        encoder.score([("query", "doc")])
