from sqlalchemy import select

from app.db.models import Chunk


def search_chunks(session, vector: list[float], top_k: int = 3):
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = select(Chunk.id, Chunk.content, distance).order_by(distance).limit(top_k)
    return session.execute(stmt).all()


def add_chunks(session, texts: list[str], vectors: list[list[float]]):
    new_chunks = [
        Chunk(content=text, embedding=vector) for text, vector in zip(texts, vectors)
    ]
    session.add_all(new_chunks)
