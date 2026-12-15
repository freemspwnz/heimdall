from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str


@dataclass(frozen=True)
class Action:
    tool: str
    target: str
    reason: str
    risk: str
