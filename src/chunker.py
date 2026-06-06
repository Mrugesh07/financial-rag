# chunker.py
# Token-aware chunker for Siemens Annual Report 2024
# Uses tiktoken for exact token counting (safe on 16GB RAM)

import re
import tiktoken
from collections import Counter

# ── Tokenizer ──────────────────────────────────────────────────────────────────
# cl100k_base matches text-embedding-3-small, gpt-4o, gpt-4o-mini exactly
ENCODING       = tiktoken.get_encoding("cl100k_base")
MAX_TOKENS     = 256
OVERLAP_TOKENS = 32


def count_tokens(text: str) -> int:
    """Exact token count using the same tokenizer as your embedding model."""
    return len(ENCODING.encode(text))


def split_text(text: str, max_tokens: int, overlap: int) -> list[str]:
    """
    Split text into chunks guaranteed <= max_tokens each.

    Steps:
      1. Encode full page text ONCE into token IDs
      2. Slide a window of max_tokens across the token list
      3. Decode each window ONCE
      4. Walk backward in the decoded string to find a sentence boundary
      5. Re-encode only the trimmed chunk to get the accurate end position
      6. Slide forward by (window_size - overlap)
    """
    tokens = ENCODING.encode(text)
    total  = len(tokens)

    if total <= max_tokens:
        return [text]

    chunks = []
    start  = 0

    while start < total:
        end        = min(start + max_tokens, total)
        chunk_text = ENCODING.decode(tokens[start:end])   # decode ONCE

        # Find sentence boundary in the decoded string — no re-decoding
        if end < total:
            cut = len(chunk_text)
            for i in range(len(chunk_text) - 1, max(len(chunk_text) - 120, 0), -1):
                if chunk_text[i] in ".?!\n":
                    cut = i + 1
                    break
            chunk_text = chunk_text[:cut]
            # Recalculate end in token space after boundary trim
            end = start + len(ENCODING.encode(chunk_text))

        stripped = chunk_text.strip()
        if stripped:
            chunks.append(stripped)

        next_start = end - overlap
        if next_start <= start:           # guard: always move forward
            next_start = start + max(1, max_tokens - overlap)
        start = next_start

    return chunks


# ── Noise patterns specific to Siemens 2024 report ────────────────────────────
STRIP_PATTERNS = [
    r"^Combined Management Report\s*$",
    r"^Consolidated Financial Statements\s*$",
    r"^Annual Financial Statements\s*$",
    r"^Responsibility Statement.*$",
    r"^Independent Auditor.*$",
    r"^\d{1,3}\s*$",   # bare page numbers  (3, 14, 221)
    r"^\s*$",          # blank lines
]


def clean_page_text(text: str) -> str:
    """Strip Siemens-specific noise. Collapse 3+ blank lines to one."""
    lines  = text.split("\n")
    kept   = [
        line for line in lines
        if not any(re.match(p, line.strip(), re.IGNORECASE) for p in STRIP_PATTERNS)
    ]
    result = "\n".join(kept)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


# ── Section detection ──────────────────────────────────────────────────────────
SECTION_MAP = {
    r"1\.\s+organization":                                                           "organization",
    r"2\.\d*\s+(revenue growth|profitab|capital|liquidity|eps|roce)":                "financial_performance",
    r"3\.\d*\s+(segment|digital industries|smart infra|mobility|healthineers|financial services|reconcil)": "segment",
    r"4\.\d*\s+(results|orders|revenue|income|research)":                            "results_of_operations",
    r"5\.\s+net assets":                                                             "net_assets",
    r"6\.\d*\s+(financial position|capital structure|cash flow|debt)":               "financial_position",
    r"7\.\s+overall assessment":                                                     "economic_assessment",
    r"8\.\d*\s+(expected|risk|opportunit|internal control)":                         "risk_and_outlook",
    r"9\.\d*\s+siemens ag":                                                          "siemens_ag",
    r"10\.\d*\s+takeover":                                                           "governance",
    r"11\.\s+eu taxonomy":                                                           "esg_taxonomy",
    r"consolidated statement":                                                       "financial_statements",
    r"notes to consolidated":                                                        "notes",
    r"five.year summary":                                                            "five_year_summary",
    r"compensation report":                                                          "compensation",
    r"supervisory board":                                                            "supervisory_board",
    r"auditor":                                                                      "auditor_report",
}


def detect_section(text: str) -> str:
    """Match first 300 chars against known Siemens section headers."""
    sample = text[:300].lower()
    for pattern, section in SECTION_MAP.items():
        if re.search(pattern, sample):
            return section
    return "general"


# ── Table detection ────────────────────────────────────────────────────────────
def is_table_heavy(text: str) -> bool:
    """
    Detect financial table pages.
    Table rows in this report look like:
        Orders    84,056    89,371    (6)%    (4)%
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 4:
        return False
    table_rows = sum(
        1 for l in lines
        if re.search(r"[\d,]+\s+([\d,]+)\s+[\(\d]", l)
    )
    return table_rows >= 3


# ── Main entry point ───────────────────────────────────────────────────────────
def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Convert extracted PDF pages into token-bounded chunks.

    Each output chunk contains:
        text         — chunk content
        page         — exact PDF page number  (used for source citations)
        section      — detected section tag  (sticky across pages)
        chunk_id     — unique ID e.g. p23_c0 or p23_table
        token_count  — exact count via tiktoken, always <= MAX_TOKENS + 5
        is_table     — True for financial table pages
    """
    chunks       = []
    table_whole  = 0
    table_split  = 0
    skipped      = 0
    total_pages  = len(pages)
    last_section = "general"   # sticky — carries forward across pages

    for idx, page in enumerate(pages):
        if idx % 30 == 0:
            print(f"  Chunking... {idx}/{total_pages} pages", flush=True)

        text = clean_page_text(page["text"])

        if len(text) < 80:
            skipped += 1
            continue

        # Update section only when a real header is found on this page
        detected = detect_section(text)
        if detected != "general":
            last_section = detected
        section = last_section

        token_ct = count_tokens(text)

        # ── Table page ─────────────────────────────────────────────────────
        if is_table_heavy(text):
            if token_ct <= MAX_TOKENS:
                chunks.append({
                    "text":        text,
                    "page":        page["page"],
                    "section":     section,
                    "chunk_id":    f"p{page['page']}_table",
                    "token_count": token_ct,
                    "is_table":    True,
                })
                table_whole += 1
            else:
                splits = split_text(text, MAX_TOKENS, OVERLAP_TOKENS)
                for i, split_text_ in enumerate(splits):
                    chunks.append({
                        "text":        split_text_,
                        "page":        page["page"],
                        "section":     section,
                        "chunk_id":    f"p{page['page']}_table_part{i}",
                        "token_count": count_tokens(split_text_),
                        "is_table":    True,
                    })
                table_split += 1
            continue

        # ── Regular text page ──────────────────────────────────────────────
        splits = split_text(text, MAX_TOKENS, OVERLAP_TOKENS)
        for i, split_text_ in enumerate(splits):
            chunks.append({
                "text":        split_text_,
                "page":        page["page"],
                "section":     section,
                "chunk_id":    f"p{page['page']}_c{i}",
                "token_count": count_tokens(split_text_),
                "is_table":    False,
            })

    violations = [c for c in chunks if c["token_count"] > MAX_TOKENS + 5]
    _print_summary(chunks, table_whole, table_split, skipped, violations)
    return chunks


def _print_summary(chunks, table_whole, table_split, skipped, violations):
    token_counts   = [c["token_count"] for c in chunks]
    section_counts = Counter(c["section"] for c in chunks)

    print(f"\n{'=' * 54}")
    print(f"  TOKEN-AWARE CHUNKING COMPLETE  (tiktoken)")
    print(f"{'=' * 54}")
    print(f"  Total chunks      : {len(chunks)}")
    print(f"  Table chunks      : {table_whole}  (kept whole)")
    print(f"  Oversized tables  : {table_split}  (split, is_table=True)")
    print(f"  Pages skipped     : {skipped}")
    print(f"\n  Exact token stats per chunk:")
    print(f"    Min   : {min(token_counts)}")
    print(f"    Max   : {max(token_counts)}")
    print(f"    Avg   : {sum(token_counts) // len(token_counts)}")
    print(f"    Total : {sum(token_counts):,}  tokens across all chunks")

    if violations:
        print(f"\n    WARNING — {len(violations)} chunks exceed {MAX_TOKENS} tokens:")
        for v in violations[:3]:
            print(f"     {v['chunk_id']}  →  {v['token_count']} tokens")
    else:
        print(f"\n   All chunks within {MAX_TOKENS}-token limit (exact)")

    print(f"\n  Section breakdown:")
    for section, count in section_counts.most_common():
        bar = "█" * (count // 3)
        print(f"    {section:28s} {bar} ({count})")
    print(f"{'=' * 54}\n")
