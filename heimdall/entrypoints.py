import sys

import uvicorn

from .infrastructure.aiohttp import AiohttpClient, build_tcp_session
from .infrastructure.loguru import get_logger
from .infrastructure.settings import CliSettings, ServerSettings
from .infrastructure.taskiq import build_queue_manager
from .presentation.api import create_app
from .presentation.cli import AgentClient, run_repl

STARTUP_FAILED = "не удалось запустить агента, проверьте .env и доступность сервисов"


async def serve() -> int:
    settings = ServerSettings()
    logger = get_logger(secrets=[settings.redis_url], level=settings.log_level)
    async with build_queue_manager(settings.redis_url, logger) as queue_manager:
        app = create_app(queue_manager=queue_manager, logger=logger)
        host, port = settings.parse_listen(settings.heimdall_listen)
        config = uvicorn.Config(app, host=host, port=port, log_config=None)
        server = uvicorn.Server(config)
        await server.serve()
    return 0


async def cli() -> int:
    settings = CliSettings()
    logger = get_logger(secrets=[], level=settings.log_level)
    try:
        async with build_tcp_session(force_close=True) as session:
            http = AiohttpClient(session, logger)
            client = AgentClient(settings.heimdall_url, http)
            return await run_repl(client)
    except Exception as exc:
        print(f"{STARTUP_FAILED}: {exc}", file=sys.stderr)
        return 1
