# Traefik: маршрут 404 / 502

## Когда

Сервис за Traefik не открывается: HTTP 404 (маршрут не найден) или 502 (бэкенд недоступен); вопрос про прокси, TLS или «сайт не открывается» при живом DNS.

## Куда смотреть

1. Loki / `docker logs` `traefik` — router, upstream, TLS.
2. Бэкенд из вопроса или inventory (часто `gitea`) — `docker inspect` статуса и health.
3. `docker inspect traefik` — сам прокси running?
4. Бэкенд не running при живом traefik → чинить бэкенд по его ранбуку. Оба running и в логах traefik upstream/TLS → проблема прокси.

## Рестарт

Рестарт `traefik` запрещён. Команду рестарта traefik не писать.
Упавший бэкенд из inventory, кроме never-restart (`postgres`, `redis`, `3x-ui`), можно предложить к рестарту после confirm — для demo это в первую очередь `gitea`, и только если inspect показывает не running / unhealthy / exited. Живой healthy бэкенд из-за 502 не рестартить.

```heimdall-calls
docker_inspect container=traefik
loki_query container=traefik since=30m
docker_logs container=traefik tail=100
```
