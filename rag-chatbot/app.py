"""
app.py
======

Streamlit front end for the RAG chatbot.

This file is only glue and UI. Every RAG step lives in its own module:

    document_loader.py   PDF  -> text -> chunks          (steps 1-2)
    embeddings.py        text -> 384-dim vectors         (step 3)
    vector_store.py      Qdrant: store + search          (steps 4-5)
    qa_engine.py         prompt -> FLAN-T5 -> answer     (steps 6-7)

Run it with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from document_loader import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, load_and_chunk_many
from embeddings import EMBEDDING_MODEL_NAME, Embedder
from qa_engine import DEFAULT_SCORE_THRESHOLD, LLM_MODEL_NAME, QAEngine
from vector_store import (
    COLLECTION_NAME,
    DEFAULT_SERVER_URL,
    VectorStore,
    VectorStoreError,
)

st.set_page_config(page_title="RAG Chatbot", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Model / database loading
#
# `st.cache_resource` is important here. Streamlit re-runs this whole script
# on every interaction, and we do NOT want to reload a 90 MB embedding model
# and a 300 MB LLM each time. The cache keeps one instance alive for the
# lifetime of the server process.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (all-MiniLM-L6-v2)...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource(show_spinner="Loading local LLM (FLAN-T5-small)...")
def get_qa_engine() -> QAEngine:
    return QAEngine()


@st.cache_resource(show_spinner="Connecting to Qdrant...")
def get_store(mode: str, url: str, vector_size: int) -> VectorStore:
    # Cached per (mode, url, vector_size): switching mode in the sidebar
    # creates a new client instead of reusing the old connection.
    return VectorStore(vector_size=vector_size, mode=mode, url=url)


# ---------------------------------------------------------------------------
# Sidebar: configuration, upload, indexing
# ---------------------------------------------------------------------------
def render_sidebar(embedder: Embedder):
    """Draw the sidebar and return the connected VectorStore (or None)."""
    st.sidebar.title("⚙️ Setup")

    # --- Qdrant connection ---
    st.sidebar.subheader("1. Vector database")
    mode_label = st.sidebar.radio(
        "Qdrant mode",
        ["Local (embedded, no Docker)", "Server (Docker / localhost:6333)"],
        help=(
            "Local mode runs Qdrant inside this Python process and stores it "
            "in data/qdrant_storage. Server mode talks to a real Qdrant "
            "instance over HTTP."
        ),
    )
    mode = "local" if mode_label.startswith("Local") else "server"

    url = DEFAULT_SERVER_URL
    if mode == "server":
        url = st.sidebar.text_input("Qdrant URL", value=DEFAULT_SERVER_URL)

    try:
        store = get_store(mode, url, embedder.vector_size)
    except VectorStoreError as exc:
        st.sidebar.error(str(exc))
        if mode == "server":
            st.sidebar.info("Start Qdrant with:\n\n`docker run -p 6333:6333 qdrant/qdrant`")
        return None

    # --- Upload + index ---
    st.sidebar.subheader("2. Upload PDFs")
    uploaded = st.sidebar.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("Process PDFs", type="primary", disabled=not uploaded):
        index_pdfs(uploaded, embedder, store)

    # --- Index status ---
    st.sidebar.subheader("3. Index status")
    chunk_count = store.count()
    st.sidebar.metric("Chunks indexed", chunk_count)

    if chunk_count:
        filenames = store.indexed_filenames()
        if filenames:
            st.sidebar.caption("Documents: " + ", ".join(filenames))

    if st.sidebar.button("🗑️ Reset index", disabled=not chunk_count):
        try:
            store.reset()
            st.session_state.messages = []
            st.sidebar.success("Index cleared.")
            st.rerun()
        except VectorStoreError as exc:
            st.sidebar.error(str(exc))

    # --- Retrieval settings ---
    st.sidebar.subheader("4. Retrieval settings")
    st.session_state.top_k = st.sidebar.slider(
        "Chunks to retrieve (top-k)", min_value=1, max_value=8, value=4
    )
    st.session_state.threshold = st.sidebar.slider(
        "Minimum cosine similarity",
        min_value=0.0,
        max_value=0.8,
        value=DEFAULT_SCORE_THRESHOLD,
        step=0.05,
        help=(
            "If the best matching chunk scores below this, the bot refuses "
            "to answer instead of guessing."
        ),
    )
    st.session_state.show_sources = st.sidebar.checkbox(
        "Show retrieved sources", value=True
    )
    st.session_state.show_prompt = st.sidebar.checkbox(
        "Show the raw prompt sent to FLAN-T5", value=False
    )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Embeddings: `{EMBEDDING_MODEL_NAME}` ({embedder.vector_size}-dim)  \n"
        f"LLM: `{LLM_MODEL_NAME}` (local)  \n"
        f"Collection: `{COLLECTION_NAME}`  \n"
        f"Chunks: {CHUNK_SIZE_WORDS} words / {CHUNK_OVERLAP_WORDS} overlap"
    )

    return store


# ---------------------------------------------------------------------------
# Indexing: the whole write path of RAG, in one function
# ---------------------------------------------------------------------------
def index_pdfs(uploaded_files, embedder: Embedder, store: VectorStore) -> None:
    """PDF bytes -> chunks -> embeddings -> Qdrant, with UI feedback."""
    files = [(file.name, file.getvalue()) for file in uploaded_files]

    # STEP 1 + 2: extract text and split it into overlapping chunks.
    with st.spinner("Extracting text and chunking..."):
        records, errors = load_and_chunk_many(files)

    for error in errors:
        st.sidebar.warning(error)

    if not records:
        st.sidebar.error("No readable text found in the uploaded file(s).")
        return

    # STEP 3: turn every chunk into a 384-dimensional vector.
    progress = st.sidebar.progress(0.0, text="Embedding chunks...")

    def on_progress(done: int, total: int) -> None:
        progress.progress(done / total, text=f"Embedding chunks... {done}/{total}")

    vectors = embedder.embed_documents(
        [record["text"] for record in records], progress_callback=on_progress
    )
    progress.empty()

    # STEP 4: store vectors + text + metadata in Qdrant.
    try:
        with st.spinner("Writing to Qdrant..."):
            written = store.add_chunks(records, vectors)
    except VectorStoreError as exc:
        st.sidebar.error(str(exc))
        return

    pages = len({(record["filename"], record["page"]) for record in records})
    st.sidebar.success(
        f"Indexed {written} chunks from {pages} page(s) "
        f"across {len(files) - len(errors)} file(s)."
    )
    st.rerun()


# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------
def render_sources(sources: list[dict]) -> None:
    """Show the retrieved chunks with filename, page number and score."""
    if not sources:
        return

    with st.expander(f"🔍 Retrieved context ({len(sources)} chunks)"):
        for number, source in enumerate(sources, start=1):
            st.markdown(
                f"**[{number}] {source['filename']} — page {source['page']}**  "
                f"· cosine similarity `{source['score']:.3f}`"
            )
            st.caption(source["text"])
            if number < len(sources):
                st.divider()


def render_chat(embedder: Embedder, store: VectorStore) -> None:
    """The chat transcript plus the input box."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay the conversation so far.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if st.session_state.get("show_sources", True):
                    render_sources(message.get("sources", []))
                if st.session_state.get("show_prompt") and message.get("prompt"):
                    with st.expander("🧩 Prompt sent to FLAN-T5"):
                        st.code(message["prompt"], language="text")

    question = st.chat_input("Ask a question about your PDFs...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # STEPS 3 + 5 + 6 + 7 for the query side: embed -> search -> prompt -> LLM.
    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating an answer..."):
            engine = get_qa_engine()
            try:
                result = engine.answer(
                    question,
                    embedder=embedder,
                    store=store,
                    top_k=st.session_state.get("top_k", 4),
                    score_threshold=st.session_state.get(
                        "threshold", DEFAULT_SCORE_THRESHOLD
                    ),
                )
            except VectorStoreError as exc:
                st.error(str(exc))
                return

        st.markdown(result["answer"])
        if st.session_state.get("show_sources", True):
            render_sources(result["sources"])
        if st.session_state.get("show_prompt") and result["prompt"]:
            with st.expander("🧩 Prompt sent to FLAN-T5"):
                st.code(result["prompt"], language="text")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "prompt": result["prompt"],
        }
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("📄 RAG Chatbot")
    st.caption(
        "Upload PDFs, then ask questions about them. Retrieval with "
        "Sentence Transformers + Qdrant, answers from a local FLAN-T5-small "
        "— no API keys."
    )

    embedder = get_embedder()
    store = render_sidebar(embedder)

    if store is None:
        st.warning("Connect to Qdrant using the sidebar to get started.")
        return

    if store.count() == 0:
        st.info(
            "**No documents indexed yet.** Upload one or more PDFs in the "
            "sidebar and click **Process PDFs**."
        )

    render_chat(embedder, store)


if __name__ == "__main__":
    main()
