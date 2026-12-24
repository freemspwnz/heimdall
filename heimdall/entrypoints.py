import sys

import uvicorn
from dotenv import load_dotenv

from .infrastructure.aiohttp import AiohttpClient, build_tcp_session
from .infrastructure.container import Container
from .infrastructure.logger import get_logger
from .infrastructure.settings import Settings
from .presentation.api import FastAPIDeps, create_app
from .presentation.cli import AgentClient, run_repl

EMBEDDINGS_UNAVAILABLE = "эмбеддинги недоступны"
STARTUP_FAILED = "не удалось запустить агента, проверьте .env и доступность сервисов"
INGEST_FAILED = "не удалось проиндексировать базу знаний"


async def serve() -> int:
    load_dotenv(override=True)
    settings = Settings()
    logger = get_logger(settings)
    async with Container.open(settings, logger) as c:
        app_deps = FastAPIDeps(
            decide=c.decide_uc,
            investigate=c.investigate_uc,
            resume=c.resume_uc,
            scheduler=c.scheduler,
            logger=c.logger,
        )
        app = create_app(deps=app_deps)
        host, port = settings.parse_listen(settings.heimdall_listen)
        config = uvicorn.Config(app, host=host, port=port, log_config=None)
        server = uvicorn.Server(config)
        await server.serve()
    return 0


async def cli() -> int:
    settings = Settings()
    logger = get_logger(settings)
    try:
        async with build_tcp_session(force_close=True) as session:
            http = AiohttpClient(session, logger)
            client = AgentClient(settings.heimdall_url, http)
            return await run_repl(client)
    except Exception as exc:
        print(f"{STARTUP_FAILED}: {exc}", file=sys.stderr)
        return 1
