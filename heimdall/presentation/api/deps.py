from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request

from heimdall.application.protocols import Logger
from heimdall.application.use_cases import Decide, Ingest, Investigate


@dataclass
class FastAPIDeps:
    ingest: Ingest
    decide: Decide
    investigate: Investigate
    logger: Logger


def get_ingest(request: Request) -> Ingest:
    return cast(Ingest, request.app.state.deps.ingest)


IngestDep = Annotated[Ingest, Depends(get_ingest)]


def get_decide(request: Request) -> Decide:
    return cast(Decide, request.app.state.deps.decide)


DecideDep = Annotated[Decide, Depends(get_decide)]


def get_investigate(request: Request) -> Investigate:
    return cast(Investigate, request.app.state.deps.investigate)


InvestigateDep = Annotated[Investigate, Depends(get_investigate)]


def get_fa_logger(request: Request) -> Logger:
    return cast(Logger, request.app.state.deps.logger)


LoggerDep = Annotated[Logger, Depends(get_fa_logger)]
