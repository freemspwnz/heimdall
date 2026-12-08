import os

from celery import Celery
from dotenv import load_dotenv

load_dotenv()

redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0")
app = Celery("heimdall", broker=redis_url, backend=redis_url)
app.conf.task_track_started = True

from . import (  # noqa: E402
    signals,  # noqa: F401
    tasks,  # noqa: F401
)
