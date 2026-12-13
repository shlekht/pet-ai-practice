from langchain.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context


def answer(session, query: str, llm: BaseChatModel) -> ChatResponse:
    context = get_context(session, query)

    if not context:
        return ChatResponse(answer="В базе знаний нет информации для ответа.", source_ids=[], needs_human_support=True)

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", f"Контекст: {context}. Вопрос: {query}")]
    )

    llm = llm.with_structured_output(ChatResponse)

    chain = prompt | llm
    return chain.invoke({"context": context, "query": query})


