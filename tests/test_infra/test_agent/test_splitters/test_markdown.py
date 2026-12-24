import pytest
from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter
from tests.support import RecordingLogger, SilentLogger

SOURCE = {"source": "runbooks/x.md"}


def _create(text: str) -> list[Document]:
    return MarkdownSplitter(SilentLogger()).create_documents([text], [SOURCE])


def test_is_a_text_splitter_returning_strings() -> None:
    splitter = MarkdownSplitter(SilentLogger())
    assert isinstance(splitter, TextSplitter)
    assert splitter.split_text("## A\n\none\n\n## B\n\ntwo\n") == [
        # Blank lines come out of the header splitter as trailing spaces.
        "## A  \none",
        "## B  \ntwo",
    ]


def test_create_documents_keeps_source_and_headers() -> None:
    text = (
        "# Hosts\n\noverview\n\n"
        "## Postgres\n\npg body\n\n"
        "### Symptoms\n\nbad connections\n"
    )
    docs = _create(text)
    assert [doc.metadata for doc in docs] == [
        {**SOURCE, "h1": "Hosts"},
        {**SOURCE, "h1": "Hosts", "h2": "Postgres"},
        {**SOURCE, "h1": "Hosts", "h2": "Postgres", "h3": "Symptoms"},
    ]
    assert "overview" in docs[0].page_content
    assert "## Postgres" in docs[1].page_content
    assert "pg body" in docs[1].page_content
    assert "### Symptoms" in docs[2].page_content
    assert "bad connections" in docs[2].page_content


def test_create_documents_pairs_texts_with_metadatas() -> None:
    docs = MarkdownSplitter(SilentLogger()).create_documents(
        ["## A\n\none\n", "## B\n\ntwo\n"],
        metadatas=[{"source": "a.md"}, {"source": "b.md"}],
    )
    assert [doc.metadata for doc in docs] == [
        {"source": "a.md", "h2": "A"},
        {"source": "b.md", "h2": "B"},
    ]


def test_create_documents_without_metadatas() -> None:
    docs = MarkdownSplitter(SilentLogger()).create_documents(["## A\n\none\n"])
    assert [doc.metadata for doc in docs] == [{"h2": "A"}]


def test_split_documents_keeps_metadata() -> None:
    docs = MarkdownSplitter(SilentLogger()).split_documents(
        [Document(page_content="## A\n\none\n", metadata=dict(SOURCE))]
    )
    assert [doc.metadata for doc in docs] == [{**SOURCE, "h2": "A"}]


def test_long_section_is_recursively_split() -> None:
    para1 = "postgres " + ("aaa " * 220)
    para2 = "border " + ("bbb " * 220)
    docs = _create(f"## Database\n\n{para1}\n\n{para2}\n")
    assert len(docs) >= 2
    assert all(doc.metadata == {**SOURCE, "h2": "Database"} for doc in docs)
    assert all(len(doc.page_content) <= 800 for doc in docs)
    joined = "\n".join(doc.page_content for doc in docs)
    assert "postgres" in joined
    assert "border" in joined


def test_h1_is_stored_in_metadata() -> None:
    docs = _create("# Hosts\n\noverview\n\n## Postgres\n\npg body\n")
    assert [doc.metadata.get("h1") for doc in docs] == ["Hosts", "Hosts"]


def test_h1_closes_previous_h2_section() -> None:
    docs = _create(
        "## Checks\n\ndocker_ps\n\n# Other\n\nstill checks?\n\n## After\n\nx\n"
    )
    assert [doc.metadata for doc in docs] == [
        {**SOURCE, "h2": "Checks"},
        {**SOURCE, "h1": "Other"},
        {**SOURCE, "h1": "Other", "h2": "After"},
    ]
    assert "still checks?" not in docs[0].page_content
    assert docs[1].metadata.get("h2") is None


def test_long_checks_section_stays_whole() -> None:
    calls = [f"docker_inspect container=service-{index}" for index in range(60)]
    body = "\n".join(calls)
    docs = _create(f"## Когда\n\nx\n\n## Checks\n\n{body}\n")
    checks = [doc for doc in docs if doc.metadata.get("h2") == "Checks"]
    assert len(checks) == 1
    assert len(checks[0].page_content) > 800
    lines = [line.strip() for line in checks[0].page_content.splitlines()]
    assert lines == ["## Checks", *calls]


@pytest.mark.parametrize("text", ["", "\n\n  \n"])
def test_blank_text_gives_no_chunks(text: str) -> None:
    assert _create(text) == []


def test_split_logs_header_and_final_counts() -> None:
    logger = RecordingLogger()
    MarkdownSplitter(logger).create_documents(["## A\n\none\n\n## B\n\ntwo\n"])
    assert logger.debug_lines == ["split header_docs=2 chunks=2"]
