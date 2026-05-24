from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from config import UPLOAD_DIR
from rag_pipeline import answer_question, process_pdf

app = FastAPI(
    title="PDF Chatbot API",
    description="A RAG-based API for asking questions from PDF documents.",
    version="1.0.0",
)

Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def health_check():
    return {"message": "PDF Chatbot API is running"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a PDF file."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_path = Path(UPLOAD_DIR) / file.filename

    try:
        content = await file.read()
        file_path.write_bytes(content)

        result = process_pdf(str(file_path))
        return result

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
def ask_question(request: QuestionRequest):
    """Ask a question from the uploaded PDF content."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        return answer_question(request.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
