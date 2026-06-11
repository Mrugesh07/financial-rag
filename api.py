import os
import sys
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

# add src/ to path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from pdf_loader import load_pdf
from chunker    import chunk_pages
from embeder    import build_index, save, load
from retriver   import search
from llm        import ask

app = FastAPI(
    title="Financial Document Analyzer API",
    description="Upload company annual reports and ask questions like a financial analyst",
    version="1.0.0"
)

DATA_DIR  = "data"
INDEX_DIR = "index"


# request and response models
# pydantic makes sure the data coming in and going out is the right type
class QuestionRequest(BaseModel):
    doc_name: str
    question: str

class QuestionResponse(BaseModel):
    answer:   str
    sources:  list[dict]
    doc_name: str

class DocumentResponse(BaseModel):
    doc_name:   str
    chunks:     int
    pages:      int
    avg_tokens: int


@app.get("/")
def root():
    # health check — tells you the API is running
    return {"status": "running", "message": "Financial Document Analyzer API"}


@app.get("/documents")
def list_documents():
    # return all documents that have been indexed
    # we check the index/ folder for .faiss files
    os.makedirs(INDEX_DIR, exist_ok=True)

    files = os.listdir(INDEX_DIR)
    docs  = [f.replace(".faiss", "") for f in files if f.endswith(".faiss")]

    return {"documents": docs, "count": len(docs)}


@app.post("/upload", response_model=DocumentResponse)
def upload_document(file: UploadFile = File(...)):
    # accept a PDF file, run the full pipeline, return stats
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # save the uploaded file to data/
    os.makedirs(DATA_DIR, exist_ok=True)
    pdf_path = os.path.join(DATA_DIR, file.filename)

    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # get a clean document name from the filename
    doc_name = os.path.splitext(file.filename)[0].lower().replace(" ", "_")

    # check if this document is already indexed — skip embedding if so
    index_path = os.path.join(INDEX_DIR, f"{doc_name}.faiss")

    if os.path.exists(index_path):
        index, chunks = load(doc_name)
    else:
        # run the full pipeline — extract, chunk, embed, save
        pages  = load_pdf(pdf_path)
        chunks = chunk_pages(pages)
        index, chunks = build_index(chunks, doc_name)
        save(index, chunks, doc_name)

    return DocumentResponse(
        doc_name   = doc_name,
        chunks     = len(chunks),
        pages      = max(c["page"] for c in chunks),
        avg_tokens = sum(c["token_count"] for c in chunks) // len(chunks)
    )


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    # take a question and doc_name, return answer with sources
    index_path = os.path.join(INDEX_DIR, f"{request.doc_name}.faiss")

    if not os.path.exists(index_path):
        raise HTTPException(
            status_code=404,
            detail=f"Document '{request.doc_name}' not found. Upload it first via /upload"
        )

    # retrieve relevant chunks then generate answer
    chunks = search(request.question, doc_name=request.doc_name, k=5)
    answer = ask(request.question, chunks)

    # clean up sources — only send what the client needs
    sources = [
        {
            "page":    c["page"],
            "section": c["section"],
            "score":   c["score"],
            "text":    c["text"][:200]   # first 200 chars as preview
        }
        for c in chunks
    ]

    return QuestionResponse(
        answer   = answer,
        sources  = sources,
        doc_name = request.doc_name
    )
