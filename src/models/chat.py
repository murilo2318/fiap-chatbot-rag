from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)
    collection: str | None = None
    history: list[ChatMessage] = []


class ChatResponse(BaseModel):
    response: str
