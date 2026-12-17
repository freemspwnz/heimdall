# Туннель: 3x-ui

## Когда

«Почему отвалился туннель?», VPN / прокси с телефона или ноутбука не работает; нет доступа через 3x-ui; контейнер `3x-ui` exited, restarting или unhealthy.

## Куда смотреть

1. `docker inspect 3x-ui` — статус, порты, Last started / ExitCode.
2. Loki: `{container="3x-ui"}` за 15–30 минут (panic, bind, TLS, auth).
3. `docker ps` на хосте — жив ли только туннель или упало ещё что-то рядом.

## Рестарт

Рестарт `3x-ui` запрещён. Ответ — состояние контейнера и ошибки в логах. Команду рестарта не писать.

```heimdall-calls
docker_inspect container=3x-ui
loki_query container=3x-ui since=30m
```
