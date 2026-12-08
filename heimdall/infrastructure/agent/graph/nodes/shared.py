from langchain_core.prompts import ChatPromptTemplate

_ROLE = "Ты Heimdall, DevOps-агент домашней инфраструктуры на одном Docker-хосте."

_EXAMPLE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}"),
        ("ai", "{output}"),
    ]
)
