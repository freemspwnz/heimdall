import json

import pytest
from heimdall.application.protocols import VectorStore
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
from tests.support import RecordingLogger, SilentLogger, memory_store, runbook_store


async def _classify(
    chat: object,
    logger: object | None = None,
    store: VectorStore | None = None,
) -> classify:
    return await classify.create(
        chat,  # type: ignore[arg-type]
        FakeEmbedder(),
        store or memory_store(),
        logger or SilentLogger(),  # type: ignore[arg-type]
    )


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


async def _catalog_text(store: VectorStore) -> str:
    chat = FakeChatModel(responses=[_kind_turn("diagnose", [])])
    await (await _classify(chat, store=store))(_base_state())
    messages = chat.calls[0]["messages"]
    assert isinstance(messages, list)
    return str(messages[-1].content).split("Каталог:\n\n", 1)[1]


@pytest.mark.asyncio
async def test_classify_sends_question_and_catalog() -> None:
    store = await runbook_store({"postgres.md": POSTGRES})
    chat = FakeChatModel(responses=[_kind_turn("diagnose", [])])
    await (await _classify(chat, store=store))(_base_state())
    messages = chat.calls[0]["messages"]
    assert isinstance(messages, list)
    assert len(messages) > 2
    assert messages[0].content == CLASSIFY_SYSTEM
    assert messages[-1].content.startswith("Вопрос: какие сервисы видишь?\n\n")


@pytest.mark.asyncio
async def test_catalog_has_name_title_and_when_section_sorted_by_name() -> None:
    store = await runbook_store({"tunnel.md": TUNNEL, "postgres.md": POSTGRES})
    assert await _catalog_text(store) == (
        "postgres.md\n# Postgres: база\n## Когда\nчто с базой?\n\n"
        "tunnel.md\n# Туннель\n## Когда\nпочему отвалился туннель?"
    )


@pytest.mark.asyncio
async def test_catalog_does_not_depend_on_chunk_order() -> None:
    text = (
        "# Диск\n\n## Куда смотреть\n\n```bash\n# место\ndf -h\n```\n\n"
        "## Когда\n\nместо кончилось\n\n### Детали\n\nподробности\n"
    )
    store = await runbook_store({"disk.md": text})
    expected = "disk.md\n# Диск\n## Когда\nместо кончилось"
    assert await _catalog_text(store) == expected
    await store.areplace_all(list(reversed(await store.aget_by_meta({}))))
    assert await _catalog_text(store) == expected


@pytest.mark.asyncio
async def test_catalog_without_when_omits_section() -> None:
    store = await runbook_store(
        {"redis.md": "# Redis\n\n## Симптомы\n\nочередь\n\n## Рестарт\n\nнельзя\n"}
    )
    await store.areplace_all(list(reversed(await store.aget_by_meta({}))))
    assert await _catalog_text(store) == "redis.md\n# Redis"


@pytest.mark.asyncio
async def test_catalog_with_multiple_when_uses_first_store_hit() -> None:
    store = memory_store()
    await store.areplace_all(
        [
            Document(
                page_content="## Когда\nпервый",
                metadata={
                    "source": "runbooks/disk.md",
                    "h1": "Диск",
                    "h2": "Когда",
                },
            ),
            Document(
                page_content="## Когда\nвторой",
                metadata={
                    "source": "runbooks/disk.md",
                    "h1": "Диск",
                    "h2": "Когда",
                },
            ),
        ]
    )
    assert await _catalog_text(store) == "disk.md\n# Диск\n## Когда\nпервый"
    await store.areplace_all(list(reversed(await store.aget_by_meta({}))))
    assert await _catalog_text(store) == "disk.md\n# Диск\n## Когда\nвторой"


@pytest.mark.asyncio
async def test_catalog_title_comes_from_h1_metadata() -> None:
    store = memory_store()
    await store.areplace_all(
        [
            Document(
                page_content="## Когда\nместо кончилось",
                metadata={
                    "source": "runbooks/disk.md",
                    "h1": "Диск",
                    "h2": "Когда",
                },
            )
        ]
    )
    assert await _catalog_text(store) == "disk.md\n# Диск\n## Когда\nместо кончилось"


@pytest.mark.asyncio
async def test_catalog_file_without_headers_is_listed_by_name() -> None:
    store = await runbook_store({"plain.md": "просто текст\n"})
    assert await _catalog_text(store) == "plain.md"


@pytest.mark.asyncio
async def test_catalog_skips_everything_but_top_level_runbooks() -> None:
    store = memory_store()
    await store.areplace_all(
        [
            Document(page_content="## Когда\nx", metadata=metadata)
            for metadata in (
                {"source": "inventory.md", "h2": "Когда"},
                {"source": "runbooks/nested/deep.md", "h2": "Когда"},
                {"source": "runbooks/notes.txt", "h2": "Когда"},
                {"h2": "Когда"},
            )
        ]
    )
    assert await _catalog_text(store) == ""


@pytest.mark.asyncio
async def test_classify_keeps_exact_names_and_valid_kind() -> None:
    store = await runbook_store({"postgres.md": POSTGRES, "tunnel.md": TUNNEL})
    chat = FakeChatModel(
        responses=[
            _kind_turn(
                "status",
                [
                    "../inventory.md",
                    "inventory.md",
                    "postgres.md",
                    "postgres.md",
                    "nope.md",
                    " tunnel.md ",
                    "runbooks/postgres.md",
                ],
            )
        ]
    )
    update = await (await _classify(chat, store=store))(_base_state())
    assert update == {"question_kind": "status", "runbooks": ["postgres.md"]}


@pytest.mark.asyncio
async def test_classify_invalid_kind_defaults() -> None:
    store = await runbook_store({"postgres.md": POSTGRES})
    chat = FakeChatModel(responses=[_kind_turn("poetry", ["postgres.md"])])
    update = await (await _classify(chat, store=store))(_base_state())
    assert update == {"question_kind": DEFAULT_QUESTION_KIND, "runbooks": []}


@pytest.mark.asyncio
async def test_missing_runbooks_key_defaults_to_empty() -> None:
    store = await runbook_store({"postgres.md": POSTGRES})
    chat = FakeChatModel(responses=[_kind_turn("status")])
    update = await (await _classify(chat, store=store))(_base_state())
    assert update == {"question_kind": "status", "runbooks": []}


@pytest.mark.asyncio
async def test_empty_store_still_calls_the_model() -> None:
    chat = FakeChatModel(responses=[_kind_turn("meta", ["postgres.md"])])
    update = await (await _classify(chat))(_base_state())
    assert len(chat.calls) == 1
    assert update == {"question_kind": "meta", "runbooks": []}
