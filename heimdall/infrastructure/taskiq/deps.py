from typing import Annotated, cast

from taskiq import Context, TaskiqDepends

from heimdall.application.protocols import Logger
from heimdall.application.use_cases import Ingest, Investigate, Resume

ContextDep = Annotated[Context, TaskiqDepends()]


def get_ingest(context: ContextDep) -> Ingest:
    return cast(Ingest, context.state.ingest)


def get_investigate(context: ContextDep) -> Investigate:
    return cast(Investigate, context.state.investigate)


def get_resume(context: ContextDep) -> Resume:
    return cast(Resume, context.state.resume)


def get_logger(context: ContextDep) -> Logger:
    return cast(Logger, context.state.logger)


IngestDep = Annotated[Ingest, TaskiqDepends(get_ingest)]
InvestigateDep = Annotated[Investigate, TaskiqDepends(get_investigate)]
ResumeDep = Annotated[Resume, TaskiqDepends(get_resume)]
LoggerDep = Annotated[Logger, TaskiqDepends(get_logger)]
