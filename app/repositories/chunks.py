from sqlalchemy import select

from app.config import settings
from app.db.models import Chunk


def search_chunks(session, vector: list[float], top_k: int = 3):
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = (
        select(Chunk.id, Chunk.content, distance)
        .where(distance <= settings.MAX_DISTANCE)
        .order_by(distance)
        .limit(top_k)
    )
    return session.execute(stmt).all()


def add_chunks(session, chunks: list[str], vectors: list[list[float]]):
    new_chunks = [
        Chunk(content=text, embedding=vector) for text, vector in zip(chunks, vectors)
    ]
    session.add_all(new_chunks)
