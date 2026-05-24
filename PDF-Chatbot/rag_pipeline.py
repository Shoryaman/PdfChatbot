from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

from config import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K
from pdf_loader import extract_text_from_pdf
from vector_store import create_vector_store, save_vector_store, search_similar_chunks


def split_text_into_chunks(text: str) -> list[str]:
    """Split large PDF text into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_text(text)


def process_pdf(file_path: str) -> dict:
    """Extract PDF text, chunk it, create embeddings, and save FAISS index."""
    text = extract_text_from_pdf(file_path)

    if not text.strip():
        raise ValueError("No readable text found in the PDF.")

    chunks = split_text_into_chunks(text)
    vector_store = create_vector_store(chunks)
    save_vector_store(vector_store)

    return {
        "message": "PDF processed successfully",
        "total_chunks": len(chunks),
    }


def build_prompt(query: str, context_chunks: list[str]) -> str:
    """Create the final prompt using retrieved chunks as context."""
    context = "\n\n".join(context_chunks)

    return f"""
You are a helpful assistant. Answer the question only using the given context.
If the answer is not present in the context, say that the information is not available in the PDF.

Context:
{context}

Question:
{query}

Answer:
""".strip()


def answer_question(query: str) -> dict:
    """Retrieve relevant chunks and generate an answer using the LLM."""
    relevant_chunks = search_similar_chunks(query, top_k=TOP_K)
    prompt = build_prompt(query, relevant_chunks)

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    response = llm.invoke(prompt)

    return {
        "question": query,
        "answer": response.content,
        "source_chunks": relevant_chunks,
    }
