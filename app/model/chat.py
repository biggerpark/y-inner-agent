from typing import Any,Literal

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[HistoryMessage] = Field(default_factory=list)


class ToolExecution(BaseModel):
    step: int
    tool_name: str
    is_error: bool = False


class ChatResponse(BaseModel):
    answer: str
    tool_executions: list[ToolExecution] = Field(default_factory=list)


class ChatResApiRequest(BaseModel):
    model: str | None = None
    stream: bool = True
    input: str | list[Any]
    temperature: float | None = 0.1
    max_output_tokens: int | None = 1400
