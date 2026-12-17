import json
from pathlib import Path

import pytest
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph.edges import after_investigate
from heimdall.infrastructure.agent.graph.nodes.answer import answer
from heimdall.infrastructure.agent.graph.nodes.classify import classify
from heimdall.infrastructure.agent.graph.nodes.classify.prompts import CLASSIFY_SYSTEM
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.graph.utils import COVERAGE_NOTE
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.constants import DEFAULT_QUESTION_KIND
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from tests.support import RecordingLogger, SilentLogger


async def _classify(chat: object, logger: object | None = None) -> classify:
    return await classify.create(chat, FakeEmbedder(), logger or SilentLogger())  # type: ignore[arg-type]


def _base_state(**overrides: object) -> GraphState:
    state: GraphState = {
        "question": "какие сервисы видишь?",
        "documents": [],
        "messages": [],
        "hypothesis": None,
        "confidence": None,
        "investigate_rounds": 0,
        "proposed_action": None,
        "human_decision": None,
        "execution_result": None,
        "report": None,
        "investigation_notes": None,
        "investigate_gained_observations": False,
        "question_kind": None,
        "runbooks": [],
        "_investigate_obs_before": 0,
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


def _kind_turn(kind: str, runbooks: list[str] | None = None) -> AIMessage:
    payload: dict[str, object] = {"question_kind": kind}
    if runbooks is not None:
        payload["runbooks"] = runbooks
    return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def _patch_runbooks(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(
        "heimdall.infrastructure.agent.paths.RUNBOOKS_DIR",
        root,
    )


def _write(root: Path, name: str, text: str) -> None:
    (root / name).write_text(text, encoding="utf-8")


POSTGRES = (
    "# Postgres: база\n"
    "\n"
    "между заголовком и секцией\n"
    "\n"
    "## Когда\n"
    "что с базой?\n"
    "\n"
    "## Куда смотреть\n"
    "docker inspect postgres\n"
)

TUNNEL = """# Туннель

## Когда
почему отвалился туннель?
"""


class _RaisingChat:
    def with_structured_output(self, *args: object, **kwargs: object) -> "_RaisingChat":
        return self

    async def ainvoke(
        self, input: object = None, config: object = None, **kwargs: object
    ) -> BaseMessage:
        raise RuntimeError("chat down")


@pytest.mark.asyncio
async def test_classify_writes_status() -> None:
    logger = RecordingLogger()
    node = await _classify(FakeChatModel(responses=[_kind_turn("status", [])]), logger)
    update = await node(_base_state())
    assert update == {"question_kind": "status", "runbooks": []}
    assert any("status" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_classify_rejects_unknown_kind() -> None:
    node = await _classify(FakeChatModel(responses=[_kind_turn("poetry", [])]))
    update = await node(_base_state())
    assert update == {"question_kind": DEFAULT_QUESTION_KIND, "runbooks": []}


@pytest.mark.asyncio
async def test_classify_rejects_non_json() -> None:
    node = await _classify(FakeChatModel(responses=[AIMessage(content="не json")]))
    update = await node(_base_state())
    assert update == {"question_kind": DEFAULT_QUESTION_KIND, "runbooks": []}


@pytest.mark.asyncio
async def test_classify_exception_defaults_to_diagnose() -> None:
    logger = RecordingLogger()
    node = await _classify(_RaisingChat(), logger)
    update = await node(_base_state())
    assert update == {"question_kind": DEFAULT_QUESTION_KIND, "runbooks": []}
    assert any("classify failed" in line for line in logger.lines)


def test_after_investigate_routes_status_to_answer() -> None:
    assert after_investigate(_base_state(question_kind="status")) == "answer"
    assert after_investigate(_base_state(question_kind="meta")) == "answer"


def test_after_investigate_routes_action_path_to_diagnose() -> None:
    assert after_investigate(_base_state(question_kind="diagnose")) == "diagnose"
    assert after_investigate(_base_state(question_kind="action")) == "diagnose"
    assert after_investigate(_base_state(question_kind=None)) == "diagnose"
    assert after_investigate(_base_state(question_kind="poetry")) == "diagnose"


@pytest.mark.asyncio
async def test_answer_writes_report_from_notes() -> None:
    chat = FakeChatModel(
        responses=[
            AIMessage(
                content=json.dumps(
                    {"report": "В метриках видны postgres и loki."},
                    ensure_ascii=False,
                )
            )
        ]
    )
    logger = RecordingLogger()
    node = answer(chat, logger)
    update = await node(
        _base_state(
            investigation_notes="Вижу postgres и loki.",
            documents=[
                Document(
                    page_content="сервисы: postgres, loki",
                    metadata={"source": "inventory.md"},
                )
            ],
        )
    )
    assert update.get("proposed_action") is None
    assert "proposed_action" not in update
    report = update["report"]
    assert isinstance(report, str)
    assert "postgres" in report
    assert "loki" in report
    assert any("answer done" in line for line in logger.debug_lines)


@pytest.mark.asyncio
async def test_answer_empty_report_uses_final_report_fallback() -> None:
    chat = FakeChatModel(
        responses=[AIMessage(content=json.dumps({"report": ""}, ensure_ascii=False))]
    )
    node = answer(chat, SilentLogger())
    update = await node(
        _base_state(
            messages=[
                ToolMessage(
                    content="no streams",
                    tool_call_id="t1",
                    name="loki_query",
                    artifact={"ok": True, "summary": "no streams", "error": None},
                )
            ]
        )
    )
    report = update["report"]
    assert isinstance(report, str)
    assert COVERAGE_NOTE in report


@pytest.mark.asyncio
async def test_classify_catalog_sends_name_title_and_first_section(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "tunnel.md", TUNNEL)
    _write(tmp_path, "postgres.md", POSTGRES)
    (tmp_path / "skip.md").mkdir()
    chat = FakeChatModel(responses=[_kind_turn("diagnose", [])])
    await (await _classify(chat))(_base_state())
    messages = chat.calls[0]["messages"]
    assert isinstance(messages, list)
    assert messages[0].content == CLASSIFY_SYSTEM
    user = messages[-1].content
    assert "Вопрос: какие сервисы видишь?" in user
    assert user.index("postgres.md") < user.index("tunnel.md")
    assert "# Postgres: база" in user
    assert "## Когда" in user
    assert "что с базой?" in user
    assert "между заголовком и секцией" not in user
    assert "docker inspect postgres" not in user
    assert "skip.md" not in user
    assert len(messages) > 2
    assert "бд" in CLASSIFY_SYSTEM
    assert "заголовку и секции" not in CLASSIFY_SYSTEM


@pytest.mark.asyncio
async def test_classify_skips_unreadable_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "postgres.md", POSTGRES)
    bad = tmp_path / "bad.md"
    bad.write_text("# Bad\n\n## Когда\nsecret\n", encoding="utf-8")
    bad.chmod(0)
    try:
        chat = FakeChatModel(responses=[_kind_turn("diagnose", ["postgres.md"])])
        update = await (await _classify(chat))(_base_state())
    finally:
        bad.chmod(0o644)
    user = chat.calls[0]["messages"][-1].content
    assert "secret" not in user
    assert "postgres.md" in user
    assert len(chat.calls) == 1
    assert update == {"question_kind": "diagnose", "runbooks": ["postgres.md"]}


@pytest.mark.asyncio
async def test_classify_skips_invalid_utf8_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "postgres.md", POSTGRES)
    (tmp_path / "bad.md").write_bytes(b"# Bad\n\n## When\nsecret-utf8\xff\n")
    chat = FakeChatModel(responses=[_kind_turn("diagnose", ["postgres.md"])])
    update = await (await _classify(chat))(_base_state())
    user = chat.calls[0]["messages"][-1].content
    assert "secret-utf8" not in user
    assert "bad.md" not in user
    assert "postgres.md" in user
    assert len(chat.calls) == 1
    assert update == {"question_kind": "diagnose", "runbooks": ["postgres.md"]}


@pytest.mark.asyncio
async def test_classify_keeps_exact_names_and_valid_kind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "postgres.md", POSTGRES)
    _write(tmp_path, "tunnel.md", TUNNEL)
    raw = {
        "question_kind": "status",
        "runbooks": [
            "../inventory.md",
            "postgres.md",
            "postgres.md",
            "nope.md",
            " tunnel.md ",
            "runbooks/postgres.md",
        ],
    }
    chat = FakeChatModel(
        responses=[AIMessage(content=json.dumps(raw, ensure_ascii=False))]
    )
    update = await (await _classify(chat))(_base_state())
    assert update == {"question_kind": "status", "runbooks": ["postgres.md"]}


@pytest.mark.asyncio
async def test_classify_invalid_kind_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "postgres.md", POSTGRES)
    chat = FakeChatModel(responses=[_kind_turn("poetry", ["postgres.md"])])
    update = await (await _classify(chat))(_base_state())
    assert update == {"question_kind": DEFAULT_QUESTION_KIND, "runbooks": []}


@pytest.mark.asyncio
async def test_missing_runbooks_key_defaults_to_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path)
    _write(tmp_path, "postgres.md", POSTGRES)
    chat = FakeChatModel(responses=[_kind_turn("status")])
    update = await (await _classify(chat))(_base_state())
    assert update == {"question_kind": "status", "runbooks": []}


@pytest.mark.asyncio
async def test_empty_catalog_still_calls_the_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_runbooks(monkeypatch, tmp_path / "missing")
    chat = FakeChatModel(responses=[_kind_turn("meta", [])])
    update = await (await _classify(chat))(_base_state())
    assert len(chat.calls) == 1
    assert update == {"question_kind": "meta", "runbooks": []}
