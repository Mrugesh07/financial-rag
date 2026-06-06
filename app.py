import streamlit as st
import sys
import os
from collections import Counter
 
# add src/ to path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
 
from pdf_loader import load_pdf
from chunker    import chunk_pages
from embeder    import build_index, save, load
from retriver   import search
from llm        import ask
 
 
st.set_page_config(
    page_title="Financial Document Analyzer",
    page_icon="",
    layout="wide"
)
 
st.title("Financial Document Analyzer")
st.caption("Upload a company annual report and ask questions like a financial analyst.")
 
# session state persists values across reruns
# when the user types or clicks, streamlit reruns the whole script
# so we store things here to keep them between reruns
if "index"        not in st.session_state: st.session_state.index        = None
if "chunks"       not in st.session_state: st.session_state.chunks       = None
if "doc_name"     not in st.session_state: st.session_state.doc_name     = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "ready"        not in st.session_state: st.session_state.ready        = False
 
 
def preprocess_query(q: str) -> str:
    # expand the query with financial terms to improve retrieval accuracy
    ql = q.lower()
    if any(w in ql for w in ["revenue", "sales", "turnover"]):
        return q + " revenue fiscal year results"
    if any(w in ql for w in ["profit", "net income", "earnings"]):
        return q + " net income profit results"
    if any(w in ql for w in ["risk"]):
        return q + " risk factors"
    if any(w in ql for w in ["cash", "flow", "liquidity"]):
        return q + " cash flow liquidity"
    return q
 
 
# sidebar — pdf upload and document stats
with st.sidebar:
    st.header("Upload Report")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        help="Upload any company annual report"
    )
 
    if uploaded_file is not None:
        doc_name = os.path.splitext(uploaded_file.name)[0].lower().replace(" ", "_")
 
        # only process if this is a different document than what's already loaded
        if st.session_state.doc_name != doc_name:
 
            os.makedirs("data", exist_ok=True)
            pdf_path = os.path.join("data", uploaded_file.name)
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
 
            st.success(f"Uploaded: {uploaded_file.name}")
 
            index_path = os.path.join("index", f"{doc_name}.faiss")
 
            if os.path.exists(index_path):
                # index already exists — load from disk instead of re-embedding
                with st.spinner("Loading existing index..."):
                    index, chunks = load(doc_name)
                st.session_state.index    = index
                st.session_state.chunks   = chunks
                st.session_state.doc_name = doc_name
                st.session_state.ready    = True
                st.success(f"Loaded {index.ntotal} chunks from disk")
 
            else:
                # new document — run the full pipeline
                with st.spinner("Reading PDF..."):
                    pages = load_pdf(pdf_path)
                st.info(f"{len(pages)} pages extracted")
 
                with st.spinner("Chunking text..."):
                    chunks = chunk_pages(pages)
                st.info(f"{len(chunks)} chunks created")
 
                with st.spinner("Embedding chunks — this takes 3-5 minutes..."):
                    index, chunks = build_index(chunks, doc_name)
                    save(index, chunks, doc_name)
 
                st.session_state.index    = index
                st.session_state.chunks   = chunks
                st.session_state.doc_name = doc_name
                st.session_state.ready    = True
                st.success(f"Ready — {index.ntotal} chunks indexed")
 
    # show document stats once a file is loaded
    if st.session_state.ready:
        st.divider()
        st.subheader("Document Stats")
        chunks = st.session_state.chunks
        st.metric("Total Chunks", len(chunks))
        st.metric("Total Pages",  max(c["page"] for c in chunks))
        st.metric("Avg Tokens",   sum(c["token_count"] for c in chunks) // len(chunks))
 
        sections = Counter(c["section"] for c in chunks)
        st.divider()
        st.caption("Section breakdown:")
        for section, count in sections.most_common(5):
            st.caption(f"  {section}: {count} chunks")
 
        st.divider()
        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
 
 
# main area — show instructions or the chat interface
if not st.session_state.ready:
    st.info("Upload a PDF annual report in the sidebar to get started.")
 
    st.subheader("What you can ask:")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Financial Performance**
        - What is the total revenue?
        - What is the net profit?
        - What is the free cash flow?
        - How did earnings change vs last year?
        """)
    with col2:
        st.markdown("""
        **Risk and Strategy**
        - What are the main risk factors?
        - What is the company strategy?
        - How did each segment perform?
        - What acquisitions were made?
        """)
 
else:
    doc_title = st.session_state.doc_name.replace("_", " ").title()
    st.subheader(f"Ask about: {doc_title}")
 
    # show previous messages in the chat
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("View Sources"):
                    for s in message["sources"]:
                        st.caption(f"Page {s['page']} · {s['section']} · score {s['score']}")
                        st.caption(f"_{s['text'][:150]}..._")
                        st.divider()
 
    question = st.chat_input("Ask a question about this report...")
 
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
 
        with st.chat_message("user"):
            st.markdown(question)
 
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # use the active document's index — not a hardcoded one
                expanded = preprocess_query(question)
                chunks   = search(expanded, doc_name=st.session_state.doc_name, k=5)
                answer   = ask(question, chunks)
 
                st.markdown(answer)
 
                with st.expander("View Sources"):
                    for s in chunks:
                        st.caption(f"Page {s['page']} · {s['section']} · score {s['score']}")
                        st.caption(f"_{s['text'][:150]}..._")
                        st.divider()
 
        st.session_state.chat_history.append({
            "role":    "assistant",
            "content": answer,
            "sources": chunks
        })