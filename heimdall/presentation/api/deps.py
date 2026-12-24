from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request

from heimdall.application.protocols import Logger, Scheduler
from heimdall.application.use_cases import Decide, Investigate, Resume


@dataclass
class FastAPIDeps:
    decide: Decide
    investigate: Investigate
    resume: Resume
    scheduler: Scheduler
    logger: Logger


def get_decide(request: Request) -> Decide:
    return cast(Decide, request.app.state.deps.decide)


DecideDep = Annotated[Decide, Depends(get_decide)]


def get_investigate(request: Request) -> Investigate:
    return cast(Investigate, request.app.state.deps.investigate)


InvestigateDep = Annotated[Investigate, Depends(get_investigate)]


def get_resume(request: Request) -> Resume:
    return cast(Resume, request.app.state.deps.resume)


ResumeDep = Annotated[Resume, Depends(get_resume)]


def get_scheduler(request: Request) -> Scheduler:
    return cast(Scheduler, request.app.state.deps.scheduler)


SchedulerDep = Annotated[Scheduler, Depends(get_scheduler)]


def get_fa_logger(request: Request) -> Logger:
    return cast(Logger, request.app.state.deps.logger)


LoggerDep = Annotated[Logger, Depends(get_fa_logger)]
