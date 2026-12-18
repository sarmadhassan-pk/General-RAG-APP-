"""
PDF Question-Answering RAG App
==============================
Upload a PDF, then ask questions. Answers come ONLY from the PDF content,
with [Page X] citations.

Pipeline (RAG = Retrieval-Augmented Generation):
1. Read the PDF page by page            (pypdf)
2. Split the text into small chunks     (800 chars, 100 overlap)
3. Turn chunks into embeddings          (sentence-transformers)
4. Store embeddings in a vector index   (FAISS)
5. For each question: find the 4 most similar chunks
6. Send those chunks + the question to an LLM (Groq, llama-3.1-8b-instant)
"""

import io

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Constants (change these to experiment)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
TOP_K = 4                 # number of chunks retrieved per question
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document"

SYSTEM_PROMPT = f"""You are a careful assistant that answers questions about an uploaded PDF.

Rules you must follow strictly:
1. Answer ONLY using the provided context. Do not use outside knowledge.
2. Cite the page for every fact you use, in the format [Page X].
3. If the answer is not in the context, reply exactly with:
   "{NOT_FOUND_MESSAGE}."
4. Do not guess, invent, or add information that is not in the context.
"""

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Step 1: Cached embedding model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it for every run."""
    return SentenceTransformer(EMBED_MODEL_NAME)


# ---------------------------------------------------------------------------
# Step 2: PDF reading and chunking
# ---------------------------------------------------------------------------
def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks of `chunk_size` characters."""
    chunks = []
    step = chunk_size - overlap  # how far we move forward each time
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break  # we have reached the end of the text
    return chunks


def extract_chunks(file_bytes: bytes) -> list[str]:
    """Read the PDF page by page and return chunks prefixed with [Page X]."""
    reader = PdfReader(io.BytesIO(file_bytes))
    all_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""  # a broken page should never crash the app

        text = " ".join(text.split())  # tidy up whitespace and line breaks
        if not text:
            continue  # skip empty or scanned (image-only) pages

        for piece in split_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            all_chunks.append(f"[Page {page_number}] {piece}")

    return all_chunks


# ---------------------------------------------------------------------------
# Step 3: Cached FAISS index (rebuilt only when the file bytes or name change)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_index(file_bytes: bytes, file_name: str):
    """
    Build the FAISS index for one PDF.

    Streamlit builds a cache key from the arguments (file_bytes, file_name),
    so a new PDF triggers a rebuild, while the same PDF reuses the index.
    Returns (faiss_index, chunks). The index is None if no text was found.
    """
    chunks = extract_chunks(file_bytes)
    if not chunks:
        return None, []

    model = load_embedding_model()
    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,   # unit-length vectors -> inner product = cosine similarity
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype="float32")  # FAISS needs float32

    index = faiss.IndexFlatIP(embeddings.shape[1])  # exact inner-product search
    index.add(embeddings)
    return index, chunks


# ---------------------------------------------------------------------------
# Step 4: Retrieval
# ---------------------------------------------------------------------------
def retrieve_chunks(question: str, index, chunks: list[str], k: int = TOP_K) -> list[str]:
    """Return the k chunks most similar to the question."""
    model = load_embedding_model()
    query_vec = model.encode([question], normalize_embeddings=True)
    query_vec = np.asarray(query_vec, dtype="float32")

    k = min(k, len(chunks))  # never ask for more chunks than exist
    _, indices = index.search(query_vec, k)
    return [chunks[i] for i in indices[0] if i != -1]


# ---------------------------------------------------------------------------
# Step 5: Generation with Groq
# ---------------------------------------------------------------------------
def generate_answer(question: str, retrieved: list[str], api_key: str) -> str:
    """Ask the Groq LLM to answer using only the retrieved chunks."""
    context = "\n\n---\n\n".join(retrieved)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,  # low temperature = focused, less creative answers
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def show_chunks_expander(chunks: list[str]) -> None:
    """Teaching feature: show the exact chunks the model received."""
    with st.expander("🔍 View Retrieved RAG Chunks"):
        for number, chunk in enumerate(chunks, start=1):
            st.markdown(f"**Chunk {number}**")
            st.text(chunk)  # st.text prevents markdown from altering the PDF text


# ---------------------------------------------------------------------------
# Helper: find the API key (Streamlit secrets first, then the sidebar box)
# ---------------------------------------------------------------------------
def get_secret_api_key() -> str:
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""  # no secrets file or no such key


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")

uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

secret_key = get_secret_api_key()
if secret_key:
    st.sidebar.success("Using GROQ_API_KEY from Streamlit secrets ✅")
typed_key = st.sidebar.text_input(
    "GROQ_API_KEY",
    type="password",
    placeholder="Optional if stored in secrets" if secret_key else "gsk_...",
    help="Get a free key at console.groq.com",
)
groq_api_key = secret_key or typed_key  # secrets take priority

if st.sidebar.button("🗑️ Clear chat"):
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("📄 Chat with your PDF (RAG)")
st.caption("Answers come strictly from the uploaded document and include page citations.")

# Chat history lives in session_state so it survives Streamlit reruns
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# Nothing can happen without a PDF
if uploaded_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# Start a fresh chat whenever a different PDF is uploaded
file_bytes = uploaded_file.getvalue()
file_id = (uploaded_file.name, len(file_bytes))
if st.session_state.current_file != file_id:
    st.session_state.current_file = file_id
    st.session_state.messages = []

# Build (or fetch from cache) the vector index for this PDF
with st.spinner("Reading PDF and building the search index..."):
    index, chunks = build_index(file_bytes, uploaded_file.name)

if index is None:
    st.error(
        "No readable text found in this PDF. It may be a scanned document "
        "(images only). Please upload a PDF with selectable text."
    )
    st.stop()

st.sidebar.write(f"📚 **{uploaded_file.name}**")
st.sidebar.write(f"Indexed **{len(chunks)}** chunks")

# Show the earlier conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_chunks_expander(message["chunks"])

# Handle a new question
question = st.chat_input("Ask a question about your PDF...")

if question:
    # Show and store the user's question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not groq_api_key:
            st.warning("Please enter your GROQ_API_KEY in the sidebar.")
            st.session_state.messages.pop()  # forget the unanswered question
            st.stop()

        try:
            with st.spinner("Searching the document and thinking..."):
                retrieved = retrieve_chunks(question, index, chunks, k=TOP_K)
                answer = generate_answer(question, retrieved, groq_api_key)
        except Exception as error:
            st.error(f"Something went wrong while contacting Groq: {error}")
            st.session_state.messages.pop()
            st.stop()

        st.markdown(answer)
        show_chunks_expander(retrieved)

    # Save the assistant reply (with its chunks) so it is redrawn on the next rerun
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "chunks": retrieved}
    )
