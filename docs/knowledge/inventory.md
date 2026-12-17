# Инвентарь homelab

Homelab на одном Docker-хосте (Intel N100): агент Heimdall крутится на том же хосте, что и сервисы. Ниже — сервисы с ранбуками в `runbooks/`.

## host
- scope: все контейнеры хоста
- restartable: false
- logs: Docker / Loki по имени контейнера

## postgres
- container: postgres
- related: postgres-exporter
- restartable: false
- logs: Loki `{container="postgres"}`
- metrics: `pg_up` / postgres-exporter

## redis
- container: redis
- restartable: false
- logs: Loki `{container="redis"}`

## gitea
- container: gitea
- related: gitea-runner, postgres
- restartable: true
- logs: Loki `{container="gitea"}`

## traefik
- container: traefik
- restartable: false
- logs: Loki `{container="traefik"}`

## tunnel
- containers: 3x-ui
- restartable: false
- logs: Loki `{container="3x-ui"}`
