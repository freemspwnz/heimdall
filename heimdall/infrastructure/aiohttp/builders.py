import aiohttp


def build_tcp_session(force_close: bool = False) -> aiohttp.ClientSession:

    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=force_close)
    )


def build_unix_session(path: str) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=path))


def build_timeout(
    total: float | None = None,
    connect: float | None = None,
    sock_read: float | None = None,
    sock_connect: float | None = None,
) -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(
        total=total,
        connect=connect,
        sock_read=sock_read,
        sock_connect=sock_connect,
    )
