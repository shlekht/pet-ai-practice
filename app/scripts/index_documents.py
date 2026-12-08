from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ai.embedding import embed
from app.ai.embedding_task_type import EmbeddingTaskType
from app.config import BASE_DIR
from app.db.session import session_maker
from app.repositories.chunks import add_chunks


def main():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
    chunks = []

    for doc_text in doc_texts:
        chunks.extend(splitter.split_text(doc_text))

    vectors = embed(texts=chunks, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with session_maker.begin() as session:
        add_chunks(session=session, chunks=chunks, vectors=vectors)


if __name__ == "__main__":
    main()
