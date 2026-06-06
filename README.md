# Financial Document Analyzer

A RAG (Retrieval-Augmented Generation) system that reads company annual
reports and answers questions like a financial analyst.

Built with Python, FAISS, and Ollama — runs completely free and locally.

## What it does

- Upload any company annual report in PDF format
- Ask questions in plain English
- Get answers with exact page number citations
- Works with any company — Siemens, Tesla, Apple, Microsoft, etc.

## Tech Stack

| Component     | Technology               |
|---------------|--------------------------|
| PDF parsing   | PyMuPDF                  |
| Tokenization  | tiktoken                 |
| Embeddings    | nomic-embed-text (Ollama)|
| Vector DB     | FAISS                    |
| LLM           | llama3.2 (Ollama)        |
| UI            | Streamlit                |
| Language      | Python                   |

## How it works
PDF upload
→ extract text page by page
→ split into 256-token chunks
→ convert chunks to vectors (embeddings)
→ store vectors in FAISS index
→ user asks a question
→ question converted to vector
→ find most similar chunks in FAISS
→ send chunks + question to LLM
→ get answer with page citations

## Project Structure
financial-rag/
├── app.py              # Streamlit UI
├── requirements.txt    # Python dependencies
└── src/
├── pdf_loader.py   # extract text from PDF pages
├── chunker.py      # split pages into token-bounded chunks
├── embeder.py      # embed chunks and build FAISS index
├── retriver.py     # search FAISS for relevant chunks
├── llm.py          # send chunks to LLM and get answer
└── main.py         # command line interface

## Setup

### 1. Install Ollama

Download from ollama.com then pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Ollama

```bash
ollama serve
```

### 4. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Example questions
What is the total revenue?
What are the main risk factors?
How did each business segment perform?
What is the net profit?
What is the company strategy for next year?
How much was spent on research and development?

## Cost

Completely free. Everything runs locally on your machine using Ollama.
No API keys required.
