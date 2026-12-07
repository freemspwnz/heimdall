from pydantic import BaseModel


class AskBody(BaseModel):
    question: str


class ResumeBody(BaseModel):
    decision: bool
