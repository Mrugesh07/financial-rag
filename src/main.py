# main.py
# Full RAG pipeline — interactive Q&A on Siemens Annual Report 2024

import os
from pdf_loader import load_pdf
from chunker    import chunk_pages
from embeder    import build_index, save, load
from retriver   import search
from llm        import ask

PDF_PATH  = "data/Siemens-Annual-Report-2024.pdf"
INDEX_DIR = "index"


def build_or_load_index(chunks):
    """Build FAISS index once, load from disk on every subsequent run."""
    index_path = os.path.join(INDEX_DIR, "siemens.faiss")
    if os.path.exists(index_path):
        print("Index found — loading from disk (skipping embedding).")
        return load()
    else:
        print("No index found — embedding now (one-time setup)...")
        index, chunks = build_index(chunks)
        save(index, chunks)
        return index, chunks


def preprocess_query(question: str) -> str:
    """
    Improve retrieval for common financial questions by
    expanding the query with terms the document actually uses.
    """
    q = question.lower()
    if any(w in q for w in ["revenue", "sales", "turnover"]):
        return question + " Siemens fiscal 2024 orders revenue results"
    if any(w in q for w in ["profit", "net income", "earnings"]):
        return question + " net income profit loss fiscal 2024"
    if any(w in q for w in ["risk", "risks", "threat"]):
        return question + " risk factors outlook"
    if any(w in q for w in ["debt", "liability", "borrowing"]):
        return question + " financial position capital structure"
    if any(w in q for w in ["cash", "liquidity", "flow"]):
        return question + " cash flow liquidity financing"
    return question


def answer_question(question: str) -> None:
    """Run full RAG pipeline for one question and print the result."""
    print(f"\n{'═' * 60}")
    print(f"  Q: {question}")
    print(f"{'═' * 60}\n")

    # Retrieve relevant chunks
    expanded_query = preprocess_query(question)
    chunks = search(expanded_query, k=5)

    if not chunks:
        print("No relevant sections found.")
        return

    # Generate answer
    print("  Thinking...\n")
    answer = ask(question, chunks)

    print(answer)

    # Show sources
    print(f"\n{'─' * 60}")
    print("  📚 Sources:")
    for c in chunks:
        print(f"     Page {c['page']:>3} | {c['section']:28s} | score {c['score']}")
    print(f"{'─' * 60}\n")


if __name__ == "__main__":

    # ── Step 1: Load and chunk ─────────────────────────────────────
    pages = load_pdf(PDF_PATH)
    if not pages:
        print("No pages found."); exit()

    chunks = chunk_pages(pages)
    if not chunks:
        print("No chunks produced."); exit()

    # ── Step 2: Load or build index ────────────────────────────────
    index, chunks = build_or_load_index(chunks)

    print(f"\n✅ Ready — {index.ntotal} chunks indexed from Siemens Annual Report 2024")
    print("   Type your question and press Enter. Type 'quit' to exit.\n")

    # ── Step 3: Interactive Q&A loop ───────────────────────────────
    SAMPLE_QUESTIONS = [
        "What is the total revenue of Siemens in 2024?",
        "What are the main risk factors?",
        "What is the net profit or net income?",
        "How did the Digital Industries segment perform?",
        "What is Siemens strategy for the next years?",
    ]

    print("  Sample questions you can ask:")
    for i, q in enumerate(SAMPLE_QUESTIONS, 1):
        print(f"    {i}. {q}")
    print()

    while True:
        try:
            question = input("  Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("  Goodbye!")
            break

        answer_question(question)
