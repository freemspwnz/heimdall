import asyncio
import readline  # noqa: F401  # side-effect: hook GNU readline into input()
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import partial

from heimdall.application.exceptions import HttpError, IngestError
from heimdall.application.models import RunEvent
from heimdall.domain.models import Action

from .client import AgentClient

AGENT_UNAVAILABLE = "агент не запущен, запустите python -m heimdall serve"
ASK_FAILED = "не удалось выполнить запрос"
INGEST_FAILED = "не удалось загрузить данные"
INGEST_QUEUED = "загрузка поставлена в очередь"
INGESTED = "загружено фрагментов"
REPL_PROMPT = "heimdall> "
REPL_EXIT_WORDS = frozenset({"exit", "quit"})
POSITIVE_ANSWERS = frozenset({"y", "yes"})
PROMPT = "Выполнить? [y/N]: "
INGEST_WORDS = frozenset({"ingest", "ingest-data", "reload"})

InputFn = Callable[[], str | None]


_CLIENT_ERRORS = (
    TimeoutError,
    HttpError,
    OSError,
)


def _default_input() -> str | None:
    try:
        return input(REPL_PROMPT)
    except EOFError:
        return None


def _default_confirm() -> str | None:
    try:
        return input(PROMPT)
    except EOFError:
        return None


async def run_repl(
    client: AgentClient,
    input_fn: InputFn = _default_input,
    confirm_fn: InputFn = _default_confirm,
    output_fn: Callable[[str], None] = print,
) -> int:
    if not await _guard(client.probe, output_fn, AGENT_UNAVAILABLE):
        return 1

    while True:
        raw = await asyncio.to_thread(input_fn)
        if raw is None:
            return 0
        question = raw.strip()
        if not question:
            continue
        if question.lower() in REPL_EXIT_WORDS:
            return 0
        if question.lower() in INGEST_WORDS:
            try:
                count = await client.ingest(
                    on_queued=lambda tid: output_fn(f"{INGEST_QUEUED}: {tid}")
                )
            except IngestError as exc:
                output_fn(f"{INGEST_FAILED}: {exc}")
            except _CLIENT_ERRORS as exc:
                output_fn(f"{INGEST_FAILED}: {type(exc).__name__}: {exc}")
            else:
                output_fn(f"{INGESTED}: {count}")
            continue

        await _guard(
            partial(_ask, client, question, confirm_fn, output_fn),
            output_fn,
            ASK_FAILED,
        )


async def _ask(
    client: AgentClient,
    question: str,
    confirm_fn: InputFn,
    output_fn: Callable[[str], None],
) -> None:
    events = client.ask(question)
    while True:
        hitl = await _print_events(events, output_fn)
        if hitl is None:
            return
        if hitl.run_id is None:
            output_fn("missing run_id for hitl")
            return
        answer = await asyncio.to_thread(confirm_fn)
        if answer is None:
            return
        events = client.resume(hitl.run_id, _decision_from_answer(answer))


async def _print_events(
    events: AsyncIterator[RunEvent],
    output_fn: Callable[[str], None],
) -> RunEvent | None:
    """Print one SSE stream to its end; return the hitl event if it stopped there."""
    hitl: RunEvent | None = None
    async for event in events:
        if event.type == "hitl":
            hitl = event
            if event.action is not None:
                for line in _format_action(event.action):
                    output_fn(line)
        elif event.text:
            output_fn(event.text)
    return hitl


async def _guard(
    action: Callable[[], Awaitable[object]],
    output_fn: Callable[[str], None],
    message: str,
) -> bool:
    try:
        await action()
        return True
    except _CLIENT_ERRORS as exc:
        output_fn(f"{message}: {type(exc).__name__}: {exc}")
        return False


def _format_action(action: Action) -> list[str]:
    return [
        f"Команда: docker restart {action.target}",
        f"Причина: {action.reason}",
        f"Риск: {action.risk}",
    ]


def _decision_from_answer(answer: str) -> bool:
    return answer.strip().lower() in POSITIVE_ANSWERS
