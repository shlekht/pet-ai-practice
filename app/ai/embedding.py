from google import genai
from google.genai.types import EmbedContentConfig

from app.ai.embedding_task_type import EmbeddingTaskType
from app.config import settings


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float] | None]:
    with genai.Client(api_key=settings.CHAT_API_KEY) as client:
        response = client.models.embed_content(
            model=settings.EMBEDDING_MODEL,
            contents=texts,
            config=EmbedContentConfig(
                output_dimensionality=settings.EMBEDDING_DIMENSIONS, task_type=task_type
            ),
        )

    if response.embeddings:
        return [embedding.values for embedding in response.embeddings]
    return []