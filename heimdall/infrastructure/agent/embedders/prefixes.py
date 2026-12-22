from typing import Literal


def _embedder_prefixes(kind: Literal["e5", "none"]) -> tuple[str, str]:
    if kind == "e5":
        return "query: ", "passage: "
    return "", ""


def _apply_prefix(texts: list[str], prefix: str) -> list[str]:
    if not prefix:
        return list(texts)
    return [prefix + text for text in texts]
