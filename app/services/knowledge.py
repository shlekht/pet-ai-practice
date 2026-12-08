from app.ai.embedding import embed
from app.ai.embedding_task_type import EmbeddingTaskType
from app.repositories.chunks import search_chunks


def search(session, query: str, top_k: int = 3):
    vector = embed([query], task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)[0]
    return search_chunks(session, vector, top_k=top_k)


def get_context(session, query: str):
    return [{"id": id, "content": content} for id, content in search(session, query)]
