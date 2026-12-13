from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str


class AgentRequest(BaseModel):
    query: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(description="ID используемых для ответа документов.")
    needs_human_support: bool = Field(description="Требуется ли помощь поддержки.")


class AgentResponse(BaseModel):
    answer: str
    ticket_id: int | None