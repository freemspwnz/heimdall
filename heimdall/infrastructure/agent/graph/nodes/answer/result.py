from pydantic import BaseModel, Field


class AnswerResult(BaseModel):
    report: str = Field(
        default="",
        description="Одно-три предложения по-русски: ответ по фактам и знаниям",
    )
