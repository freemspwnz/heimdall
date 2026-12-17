# Gitea: недоступен / unhealthy

## Когда

Вопросы про Gitea; git push/pull не идут; UI не открывается; контейнер `gitea` unhealthy или exited; 502 на gitea при живом traefik.

## Куда смотреть

1. `docker inspect gitea` — Status, Health, ExitCode.
2. Loki: `{container="gitea"}` за 15–30 минут.
3. Ошибки БД / connection к postgres → ранбук postgres; `postgres` не рестартить.
4. 502 только на UI — параллельно traefik (маршруты), но сначала статус самого `gitea`.

## Рестарт

Рестарт `gitea` разрешён только если контейнер не running, unhealthy или exited — после подтверждения `y` / `yes`. Живой healthy gitea не рестартить.

```heimdall-calls
docker_inspect container=gitea
loki_query container=gitea since=30m
```
