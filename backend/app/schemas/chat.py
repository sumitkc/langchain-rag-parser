from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class AskRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


class AskResult(BaseModel):
    answer: str
