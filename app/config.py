from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    DATABASE_URL: str
    CHAT_API_KEY: str
    CHAT_MODEL: str 
    CHAT_MODEL_PROVIDER: str
    EMBEDDING_MODEL: str 
    EMBEDDING_DIMENSIONS: int
    MAX_DISTANCE: float

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env")


settings = Settings() # type: ignore