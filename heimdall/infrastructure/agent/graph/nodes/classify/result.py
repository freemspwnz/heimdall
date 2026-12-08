from typing import Literal

from pydantic import BaseModel, Field


class ClassifyResult(BaseModel):
    question_kind: Literal["meta", "status", "diagnose", "action"] = Field(
        description=(
            "meta — возможности агента, инвентарь, «что видишь», без починки; "
            "status — текущее состояние сервиса или хоста; "
            "diagnose — почему сломано / что не так / разбор причины; "
            "action — просьба что-то сделать (например рестарт)"
        )
    )
    runbooks: list[str] = Field(
        default_factory=list,
        description=(
            "Имена файлов из каталога, скопированные символ в символ; "
            "пустой список, если вопрос ни про один файл; несколько имён допустимы"
        ),
    )
