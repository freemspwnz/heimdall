from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from tests.support import RecordingLogger, SilentLogger


def test_splits_on_h2_and_h3_into_metadata() -> None:
    text = (
        "# Hosts\n\noverview\n\n"
        "## Postgres\n\npg body\n\n"
        "### Symptoms\n\nbad connections\n\n"
        "### Restart\n\nrestart after logs\n"
    )
    docs = MarkdownSplitter(SilentLogger()).split_text(text)
    assert len(docs) >= 3
    assert any(
        d.metadata.get("h2") == "Postgres"
        and "pg body" in d.page_content
        and "## Postgres" in d.page_content
        for d in docs
    )
    assert any(
        d.metadata.get("h3") == "Symptoms"
        and "bad connections" in d.page_content
        and "### Symptoms" in d.page_content
        for d in docs
    )
    assert any(
        d.metadata.get("h3") == "Restart"
        and "restart after logs" in d.page_content
        and "### Restart" in d.page_content
        for d in docs
    )
    assert all(not d.page_content.startswith("inventory.md") for d in docs)


def test_long_section_is_recursively_split() -> None:
    para1 = "postgres " + ("aaa " * 220)
    para2 = "border " + ("bbb " * 220)
    text = f"## Database\n\n{para1}\n\n{para2}\n"
    assert len(text) > 800
    docs = MarkdownSplitter(SilentLogger()).split_text(text)
    assert len(docs) >= 2
    assert all(d.metadata.get("h2") == "Database" for d in docs)
    assert all(len(d.page_content) <= 800 for d in docs)
    joined = "\n".join(d.page_content for d in docs)
    assert "postgres" in joined
    assert "border" in joined


def test_split_logs_header_and_final_counts() -> None:
    logger = RecordingLogger()
    text = "## A\n\none\n\n## B\n\ntwo\n"
    docs = MarkdownSplitter(logger).split_text(text)
    assert len(docs) >= 2
    assert any(
        "header_docs=" in line and "chunks=" in line for line in logger.debug_lines
    )
