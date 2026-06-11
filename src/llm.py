import os
import requests

OLLAMA_CHAT_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/api/chat"
LLM_MODEL       = "llama3.2"

# generic system prompt — works for any company's annual report
SYSTEM_PROMPT = """You are a professional financial analyst assistant who reads and explains company annual reports.

You will be given excerpts from a company annual report and a question.

Your job:
1. Answer the question using ONLY the provided excerpts
2. Always cite the page number like this: (Page 12)
3. Explain financial terms in plain English
4. For numbers: state the figure then explain what it means
5. For risks: list them as bullet points with a plain English explanation
6. If the answer is not in the excerpts say: This information was not found in the retrieved sections
7. Never make up numbers or facts
8. Keep answers clear and concise

Tone: Professional but easy to understand. Like a junior analyst briefing a manager."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    # combine all retrieved chunks into one context block
    # each chunk is labelled with its page number and section for citation
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i} - Page {chunk['page']}, "
            f"Section: {chunk['section']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)
    return f"Document excerpts:\n\n{context}\n\nQuestion: {question}"


def ask(question: str, chunks: list[dict]) -> str:
    prompt = build_prompt(question, chunks)

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model":    LLM_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9
            }
        },
        timeout=120
    )

    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.status_code} {response.text}")

    return response.json()["message"]["content"]
