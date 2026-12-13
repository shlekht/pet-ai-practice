from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompts import SYSTEM_PROMPT
from app.db.session import session_maker
from app.repositories.support_tickets import save_ticket
from app.schemas.ask import AgentResponse
from app.services.knowledge import get_context

memory_saver = InMemorySaver()

BILLING_ID = "mock_id_1"


@tool
def get_subscprition():
    """Возвращает тариф, статус подписки и идентификатор платёжного аккаунта"""
    # Мок данные. в реальном проекте было бы из БД
    return {"billing_id": BILLING_ID, "status": "active", "plan": "pro"}


@tool
def get_payment_history(billing_id: str):
    """Возвращает платежи для billing_account_id из результата get_subscription"""
    if billing_id != ...:
        return "Аккаунт не найден"
    # Мок данные. в реальном проекте было бы из БД
    return [
        {"date": "2026-11-15", "amount": 1500, "currency": "USD", "status": "paid"},
        {"date": "2026-11-18", "amount": 4444, "currency": "RUB", "status": "declined"},
    ]


@tool
def create_support_ticket(description: str, runtime: ToolRuntime):
    """Создаёт обращение в поддержку с описанием проблемы пользователя"""
    thread_id = runtime.config["configurable"]["thread_id"]

    with session_maker.begin() as session:
        ticket_id = save_ticket(session, thread_id, description)
    return {"ticket_id": ticket_id}


@tool
def search_base(query: str):
    """Ищет документы векторным поиском по запросу пользователя"""
    with session_maker() as session:
        return get_context(session, query)


def init_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base, get_subscprition, get_payment_history, create_support_ticket],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse)
    )
