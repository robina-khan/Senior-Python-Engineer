"""
PDF RAG Chatbot
---------------
Upload a text-based PDF, then ask questions answered only from its content.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

For Streamlit Community Cloud, add GROQ_API_KEY to App settings > Secrets:
    GROQ_API_KEY = "your-groq-api-key"
"""

from __future__ import annotations

import hashlib
import io
import os
from typing import Any

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. Streamlit page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Chat with your PDF | RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Chat with your PDF")
st.caption(
    "Upload a PDF and ask questions. Answers are grounded in the document "
    "and include page citations."
)


# ---------------------------------------------------------------------------
# 2. Load secrets and collect sidebar settings
# ---------------------------------------------------------------------------

def get_secret_api_key() -> str:
    """Read GROQ_API_KEY from Streamlit secrets, if it is configured."""
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        # st.secrets may not exist or may be empty when running locally.
        return ""


with st.sidebar:
    st.header("⚙️ Settings")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Text-based PDFs are supported. Scanned/image-only PDFs need OCR.",
    )

    secret_key = get_secret_api_key()
    if secret_key:
        st.success("Groq API key loaded securely from Streamlit secrets.")
        manual_key = st.text_input(
            "Override Groq API key (optional)",
            type="password",
            help="Leave blank to use the key stored in Streamlit secrets.",
        )
        groq_api_key = manual_key.strip() or secret_key
    else:
        groq_api_key = st.text_input(
            "Groq API key",
            type="password",
            help="Enter your Groq API key. It is not saved by this app.",
        ).strip()

    st.caption("Model: `llama-3.0-8b-instant` · Temperature: `0.1`")
    st.caption("Retrieval: top 4 chunks · Chunk size: 800 · Overlap: 100")


# ---------------------------------------------------------------------------
# 3. Embedding model and PDF processing
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the sentence embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once per Streamlit server process."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def split_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[str]:
    """
    Split text into overlapping character chunks.

    The step is chunk_size - overlap, so adjacent chunks share 100 characters.
    """
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(cleaned_text), step):
        chunk = cleaned_text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned_text):
            break

    return chunks


def extract_pdf_chunks(pdf_bytes: bytes) -> list[str]:
    """
    Extract text page by page and prefix every chunk with its source page.

    Empty pages (including many scanned pages) are skipped safely. OCR is not
    performed, so image-only/scanned pages will not be searchable.
    """
    reader = PdfReader(io.BytesIO(pdf_bytes))
    all_chunks: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            # A malformed page should not prevent extraction from other pages.
            continue

        if not page_text.strip():
            continue

        for chunk in split_into_chunks(page_text):
            all_chunks.append(f"{{page {page_number}}}\n{chunk}")

    return all_chunks


@st.cache_resource(show_spinner="Reading PDF and building the FAISS index...")
def build_faiss_index(
    pdf_bytes: bytes,
    file_name: str,
) -> tuple[Any, list[str]]:
    """
    Build and cache a FAISS index.

    Streamlit includes both arguments in the cache key. A different file name
    or different file bytes therefore creates a new cached index.
    """
    # file_name is intentionally an argument so it participates in the cache key.
    _ = file_name

    chunks = extract_pdf_chunks(pdf_bytes)
    if not chunks:
        return None, []

    model = load_embedding_model()
    vectors = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    # Cosine similarity can be implemented with inner product on normalized
    # vectors. Normalize both document and query vectors.
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index, chunks


# ---------------------------------------------------------------------------
# 4. Retrieve relevant chunks
# ---------------------------------------------------------------------------

def retrieve_chunks(
    question: str,
    index: Any,
    chunks: list[str],
    top_k: int = 4,
) -> list[str]:
    """Return up to top_k chunks most similar to the user's question."""
    if index is None or not chunks:
        return []

    model = load_embedding_model()
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    faiss.normalize_L2(query_vector)
    number_to_retrieve = min(top_k, len(chunks))
    _scores, positions = index.search(query_vector, number_to_retrieve)

    return [chunks[int(position)] for position in positions[0] if position >= 0]


# ---------------------------------------------------------------------------
# 5. Ask Groq using retrieved context only
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a careful assistant answering questions about an uploaded PDF.

STRICT RULES:
1. Answer using ONLY the retrieved context provided in this conversation.
2. Do not use outside knowledge, assumptions, or facts not stated in the context.
3. Cite the source page(s) in the answer using the exact format {page X}.
4. If the retrieved context does not contain enough information to answer, reply
   exactly: "I could not find this information in the uploaded document."
5. Do not invent page numbers, quotations, facts, or citations.
6. If only part of a question is supported, clearly answer only that part and
   explain that the remaining information is not available in the retrieved context.
"""


def generate_answer(
    question: str,
    retrieved_chunks: list[str],
    api_key: str,
) -> str:
    """Send the question and retrieved PDF passages to the Groq chat API."""
    if not api_key:
        raise ValueError("Enter a Groq API key in the sidebar or configure GROQ_API_KEY in Secrets.")

    context = "\n\n---\n\n".join(retrieved_chunks)
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama-3.0-8b-instant",
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Retrieved context from the uploaded PDF:\n\n"
                    f"{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )

    answer = response.choices[0].message.content
    return answer.strip() if answer else "I could not find this information in the uploaded document."


# ---------------------------------------------------------------------------
# 6. Session state and chat interface
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    # Each assistant message stores the exact retrieved chunks used to answer.
    st.session_state.messages = []

if "active_document_id" not in st.session_state:
    st.session_state.active_document_id = None


if uploaded_file is None:
    st.info("Upload a PDF from the sidebar to get started.")
    st.stop()


pdf_bytes = uploaded_file.getvalue()
document_id = hashlib.sha256(
    uploaded_file.name.encode("utf-8") + pdf_bytes
).hexdigest()

# Start a fresh chat when the user switches to a different document.
if st.session_state.active_document_id != document_id:
    st.session_state.messages = []
    st.session_state.active_document_id = document_id

try:
    faiss_index, document_chunks = build_faiss_index(
        pdf_bytes,
        uploaded_file.name,
    )
except Exception as exc:
    st.error(f"Could not process this PDF: {exc}")
    st.stop()

if not document_chunks:
    st.warning(
        "No selectable text was found in this PDF. It may be scanned or image-only. "
        "Please upload a text-based PDF; OCR is not included in this app."
    )
    st.stop()

st.success(
    f"Ready: **{uploaded_file.name}** · "
    f"{len(document_chunks)} text chunks indexed."
)

# Render previous messages. Retrieval chunks are displayed directly below
# their corresponding assistant answer for classroom/demo transparency.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("retrieved_chunks") is not None:
            with st.expander("🔍 View retrieved RAG chunks"):
                retrieved = message["retrieved_chunks"]
                if retrieved:
                    for chunk_number, chunk in enumerate(retrieved, start=1):
                        st.markdown(f"**Retrieved chunk {chunk_number}**")
                        st.code(chunk, language="text")
                else:
                    st.write("No chunks were retrieved.")

# Accept a new question.
question = st.chat_input("Ask a question about your uploaded PDF...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the PDF and generating an answer..."):
                retrieved_chunks = retrieve_chunks(
                    question,
                    faiss_index,
                    document_chunks,
                    top_k=4,
                )
                answer = generate_answer(
                    question,
                    retrieved_chunks,
                    groq_api_key,
                )

            st.markdown(answer)

            with st.expander("🔍 View retrieved RAG chunks"):
                if retrieved_chunks:
                    for chunk_number, chunk in enumerate(retrieved_chunks, start=1):
                        st.markdown(f"**Retrieved chunk {chunk_number}**")
                        st.code(chunk, language="text")
                else:
                    st.write("No chunks were retrieved.")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "retrieved_chunks": retrieved_chunks,
                }
            )

        except Exception as exc:
            error_message = f"An error occurred: {exc}"
            st.error(error_message)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "retrieved_chunks": [],
                }
            )
