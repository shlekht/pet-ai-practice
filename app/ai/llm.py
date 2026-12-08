from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import settings


@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.CHAT_MODEL,
        model_provider=settings.CHAT_MODEL_PROVIDER,
        api_key=settings.CHAT_API_KEY,
    )
