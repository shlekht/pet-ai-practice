from google import genai
from google.genai.types import EmbedContentConfig
from langchain.embeddings import init_embeddings

from app.ai.embedding_task_type import EmbeddingTaskType
from app.config import settings


def get_embeddings():
    return init_embeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.CHAT_API_KEY,
        deminsion=settings.EMBEDDING_DIMENSIONS,
    )


# def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float] | None]:
#     with genai.Client(api_key=settings.CHAT_API_KEY) as client:
#         response = client.models.embed_content(
#             model=settings.EMBEDDING_MODEL,
#             contents=texts,
#             config=EmbedContentConfig(
#                 output_dimensionality=settings.EMBEDDING_DIMENSIONS, task_type=task_type
#             ),
#         )

#     if response.embeddings:
#         return [embedding.values for embedding in response.embeddings]
#     return []

def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    embeddings = get_embeddings()

    if task_type == EmbeddingTaskType.RETRIEVAL_QUERY:
        return [embeddings.embed_query(text) for text in texts]
    return embeddings.embed_documents(texts)
