from langchain_core.prompts import ChatPromptTemplate

_ROLE = "Ты Heimdall, DevOps-агент домашней инфраструктуры на одном Docker-хосте."

COVERAGE_NOTE = (
    "Часть источников ничего не вернула: покрытие наблюдаемости неполное, "
    "это не сбой агента."
)

EMPTY_REPORT = "Данных не хватило, чтобы сделать вывод."


_EXAMPLE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}"),
        ("ai", "{output}"),
    ]
)
