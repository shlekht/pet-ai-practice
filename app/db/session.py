from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

engine = create_engine(str(settings.DATABASE_URL))

session_maker = sessionmaker(engine, expire_on_commit=False)

def get_session() -> Generator[Session]:
    with session_maker() as session:
        yield session
        