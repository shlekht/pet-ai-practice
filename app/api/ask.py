from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import init_agent
from app.ai.llm import get_llm
from app.db.session import get_session
from app.schemas.ask import AgentRequest, ChatRequest, ChatResponse
from app.services.chat import answer

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    session: Annotated[Session, Depends(get_session)],
):
    response = answer(session=session, query=payload.query, llm=llm)

    if response.needs_human_support:
        print("Уведомление в поддержку.")

    return response


@router.post("/ask_agent")
def ask_agent(payload: AgentRequest, llm: Annotated[BaseChatModel, Depends(get_llm)]):
    agent = init_agent(llm)

    results = agent.invoke(
        {"messages": [{"role": "user", "content": payload.query}]},
        config={"configurable": {"thread_id": payload.thread_id}},
    )

    return ChatResponse(answer=results["messages"][-1].text)
