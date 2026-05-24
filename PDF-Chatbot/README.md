# PDF Chatbot

A learning project that implements a RAG-based PDF chatbot. Users can upload a PDF document and ask questions from its content using semantic search and an LLM.

## Tech Stack

- Python
- FastAPI
- LangChain
- FAISS
- OpenAI API
- PyPDF

## Features

- Upload PDF files
- Extract text from PDF documents
- Split text into smaller chunks
- Generate embeddings for semantic search
- Store embeddings using FAISS
- Retrieve relevant chunks for a user query
- Generate contextual answers using an LLM

## Architecture Flow

```text
PDF Upload
   ↓
Text Extraction
   ↓
Text Chunking
   ↓
Embedding Generation
   ↓
FAISS Vector Store
   ↓
User Query
   ↓
Relevant Chunk Retrieval
   ↓
LLM Response
```

## Project Structure

```text
PDF-Chatbot/
├── main.py
├── rag_pipeline.py
├── pdf_loader.py
├── vector_store.py
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/your-username/pdf-chatbot.git
cd pdf-chatbot
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Create a `.env` file:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

6. Run the FastAPI server:

```bash
uvicorn main:app --reload
```

7. Open API docs:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### Upload PDF

```http
POST /upload-pdf
```

Uploads a PDF, extracts text, creates chunks, generates embeddings, and stores them in FAISS.

### Ask Question

```http
POST /ask
```

Accepts a user query and returns an answer based on the uploaded PDF content.

## Limitations

- Currently designed as a learning/demo project.
- Requires an OpenAI API key.
- Works best with text-based PDFs.
- Scanned PDFs may need OCR support.
- FAISS index is stored locally.

## Interview Explanation

This project uses Retrieval-Augmented Generation. Instead of sending the full PDF to the LLM, the PDF is first chunked and converted into embeddings. FAISS retrieves the most relevant chunks for a query, and those chunks are passed to the LLM as context. This improves answer relevance, reduces token usage, and handles larger documents better.
