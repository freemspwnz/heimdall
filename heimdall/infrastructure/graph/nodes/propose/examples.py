PROPOSE_EXAMPLES = [
    {
        "input": (
            "Вопрос: почини gitea\n"
            "Гипотеза: Gitea упал и остался в exited\n"
            "Наблюдения: docker_inspect gitea — Status=exited\n"
            "Заметки: рестарт безопасен"
        ),
        "output": (
            '{"action":{"tool":"restart","target":"gitea",'
            '"reason":"Контейнер exited, сервис недоступен",'
            '"risk":"Краткий даунтайм UI/git на время рестарта"},'
            '"report":"Gitea в статусе exited; предлагаю рестарт контейнера."}'
        ),
    },
    {
        "input": (
            "Вопрос: postgres не отвечает\n"
            "Гипотеза: Postgres unhealthy из-за No space left on device\n"
            "Наблюдения: docker_inspect postgres — Status=running, Health=unhealthy; "
            "лог FATAL No space left on device"
        ),
        "output": (
            '{"action":null,'
            '"report":"Postgres running/unhealthy: в логе No space left on device; '
            'рестарт запрещён для postgres и не устранит нехватку места."}'
        ),
    },
    {
        "input": (
            "Вопрос: что с whoami?\n"
            "Гипотеза: Whoami в норме\n"
            "Наблюдения: docker_inspect whoami — Status=running, Health=healthy; up=1"
        ),
        "output": (
            '{"action":null,'
            '"report":"whoami running/healthy, up=1; действие не нужно."}'
        ),
    },
    {
        "input": (
            "Вопрос: туннель отвалился\n"
            "Гипотеза: контейнер жив, обрыв на сети/upstream\n"
            "Наблюдения: docker_inspect tunnel — Status=running, Health=healthy; "
            "лог connection reset by peer"
        ),
        "output": (
            '{"action":null,'
            '"report":"tunnel running/healthy; обрыв в логе на peer/upstream, '
            'рестарт контейнера не показан."}'
        ),
    },
    {
        "input": (
            "Вопрос: redis тупит\n"
            "Гипотеза: Redis unhealthy после OOM\n"
            "Наблюдения: docker_inspect redis — Status=running, Health=unhealthy"
        ),
        "output": (
            '{"action":null,'
            '"report":"Redis running/unhealthy; рестарт для redis запрещён."}'
        ),
    },
    {
        "input": (
            "Вопрос: подними jellyfin\n"
            "Гипотеза: Jellyfin завис и помечен unhealthy\n"
            "Наблюдения: docker_inspect jellyfin — Status=running, Health=unhealthy"
        ),
        "output": (
            '{"action":{"tool":"restart","target":"jellyfin",'
            '"reason":"Контейнер unhealthy, сервис не проходит healthcheck",'
            '"risk":"Краткий перерыв медиа на время рестарта"},'
            '"report":"jellyfin running/unhealthy; предлагаю рестарт."}'
        ),
    },
]
