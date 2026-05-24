from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from config import FAISS_INDEX_DIR


def get_embedding_model() -> OpenAIEmbeddings:
    """Create the embedding model used for vector search."""
    return OpenAIEmbeddings()


def create_vector_store(chunks: list[str]) -> FAISS:
    """Create a FAISS vector store from text chunks."""
    embeddings = get_embedding_model()
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, index_dir: str = FAISS_INDEX_DIR) -> None:
    """Save FAISS index locally."""
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    vector_store.save_local(index_dir)


def load_vector_store(index_dir: str = FAISS_INDEX_DIR) -> FAISS:
    """Load FAISS index from local storage."""
    embeddings = get_embedding_model()
    return FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def search_similar_chunks(query: str, top_k: int = 4) -> list[str]:
    """Retrieve the most relevant chunks for a user query."""
    vector_store = load_vector_store()
    docs = vector_store.similarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]
