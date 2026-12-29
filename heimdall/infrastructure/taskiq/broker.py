from typing import Any

from taskiq import AsyncBroker, AsyncResultBackend
from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend


def build_broker(redis_url: str) -> AsyncBroker:

    result_backend: AsyncResultBackend[Any] = RedisAsyncResultBackend(
        redis_url=redis_url,
        keep_results=True,
        result_ex_time=600,  # 10 minutes to keep the result in redis
        result_px_time=None,
        max_connection_pool_size=None,
        serializer=None,  # probably usefull
        prefix_str=None,  # probably usefull
    )

    return ListQueueBroker(
        url=redis_url,
        task_id_generator=None,
        queue_name="heimdall_queue",
        max_connection_pool_size=None,
        socket_timeout=None,
    ).with_result_backend(result_backend)
