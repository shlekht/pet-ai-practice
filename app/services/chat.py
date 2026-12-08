from langchain.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context


def answer(session, query: str, llm: BaseChatModel):
    context = get_context(session, query)

    if not context:
        return "В базе знаний нет информации для ответа."

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", f"Контекст: {context}. Вопрос: {query}")]
    )

    chain = prompt | llm
    return chain.invoke({"context": context, "query": query}).text


