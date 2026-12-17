from langchain_core.embeddings import Embeddings
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from ..shared import _EXAMPLE_PROMPT, _ROLE
from .examples import CLASSIFY_EXAMPLES

CLASSIFY_SYSTEM = f"""\
{_ROLE}
Во входных данных: вопрос пользователя и каталог runbook-файлов \
(имя файла, заголовок, секция «Когда»).
Задача: классифицировать вопрос и выбрать подходящие runbooks из каталога.
Выбирай файл по сервису из вопроса; postgres — только если речь про базу/БД/postgres.
Туннель, VPN, 3x-ui → tunnel; Loki/VictoriaMetrics/Grafana → observability; \
список контейнеров на хосте → host.
При сомнении выбери diagnose.
Вопрос про «бд» может указывать на файл postgres, даже если этого слова нет в имени.
"""


async def build_classify_prompt(embeddings: Embeddings) -> ChatPromptTemplate:
    selector = await SemanticSimilarityExampleSelector.afrom_examples(
        CLASSIFY_EXAMPLES,
        embeddings,
        InMemoryVectorStore,
        k=3,
        input_keys=["input"],
    )

    few_shot = FewShotChatMessagePromptTemplate(
        example_selector=selector,
        example_prompt=_EXAMPLE_PROMPT,
    )

    return ChatPromptTemplate.from_messages(
        [
            ("system", CLASSIFY_SYSTEM),
            few_shot,
            ("human", "{input}"),
        ]
    )
