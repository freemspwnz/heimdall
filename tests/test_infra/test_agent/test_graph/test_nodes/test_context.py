from heimdall.infrastructure.agent.graph.context.sections import facts_block
from heimdall.infrastructure.agent.tools.toolkit import DOCKER_PS, LOKI_QUERY
from langchain_core.messages import AIMessage, ToolMessage


def test_facts_block_prints_call_and_skips_empty_fields() -> None:
    text = facts_block(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": LOKI_QUERY,
                        "args": {
                            "container": "postgres",
                            "since": "15m",
                        },
                        "id": "1",
                        "type": "tool_call",
                    },
                    {
                        "name": DOCKER_PS,
                        "args": {},
                        "id": "2",
                        "type": "tool_call",
                    },
                ],
            ),
            ToolMessage(
                content="FATAL: x",
                tool_call_id="1",
                name=LOKI_QUERY,
                artifact={"ok": True, "error": None},
            ),
            ToolMessage(
                content="running",
                tool_call_id="2",
                name=DOCKER_PS,
                artifact={"ok": True, "error": None},
            ),
        ]
    )
    assert "loki_query target=postgres since=15m" in text
    assert "FATAL: x" in text
    assert "[docker_ps] ок" in text
    assert "running" in text
