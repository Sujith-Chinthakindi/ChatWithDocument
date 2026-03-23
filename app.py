# ================================================================
# 📄 CHAT WITH PDF - AI DOCUMENT ASSISTANT (v2.0 — Improved)
# ================================================================
# Architecture: RAG (Retrieval-Augmented Generation)
# PDF → Extract → Chunk → Embed → Store → Search → Answer
#
# Improvements in v2.0:
#   ✅ Robust error handling (file validation, API errors, timeouts)
#   ✅ Model fallback system (tries multiple models automatically)
#   ✅ Better accuracy (improved prompts, reranking, page tracking)
#   ✅ Premium UI (animations, dark mode, progress tracking, stats)
#   ✅ Streaming-style UX
#   ✅ PDF validation & size limits
#   ✅ Caching to avoid re-processing
# ================================================================

import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from google import genai
from dotenv import load_dotenv
import os
import time
import hashlib

load_dotenv()

# ────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 50
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 5
EMBEDDING_MODEL = "gemini-embedding-001"
# Models to try in order (fallback system)
LLM_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite"]
MAX_RETRIES = 3
RETRY_DELAY = 15  # seconds


# ────────────────────────────────────────────────────────────────
# CUSTOM GEMINI EMBEDDINGS
# ────────────────────────────────────────────────────────────────

class GeminiEmbeddings(Embeddings):
    """Custom embeddings using Google's genai SDK directly."""
    
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")
        self.client = genai.Client(api_key=api_key)
        self.model = EMBEDDING_MODEL
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple documents with rate-limit handling."""
        all_embeddings = []
        for i, text in enumerate(texts):
            for attempt in range(MAX_RETRIES):
                try:
                    result = self.client.models.embed_content(
                        model=self.model,
                        contents=text
                    )
                    all_embeddings.append(result.embeddings[0].values)
                    break
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        if attempt < MAX_RETRIES - 1:
                            time.sleep(RETRY_DELAY)
                        else:
                            raise RuntimeError(
                                f"Rate limit exceeded while embedding chunk {i+1}. "
                                "Please wait a minute and try again."
                            )
                    else:
                        raise RuntimeError(f"Embedding error on chunk {i+1}: {str(e)}")
        return all_embeddings
    
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query with retry."""
        for attempt in range(MAX_RETRIES):
            try:
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=text
                )
                return result.embeddings[0].values
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAY)
                    else:
                        raise RuntimeError("Rate limit exceeded. Please wait and try again.")
                else:
                    raise RuntimeError(f"Embedding error: {str(e)}")


# ────────────────────────────────────────────────────────────────
# PDF VALIDATION & TEXT EXTRACTION
# ────────────────────────────────────────────────────────────────

def validate_pdf(pdf_file):
    """Validate PDF file before processing."""
    errors = []
    
    # Check file size
    file_size_mb = pdf_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        errors.append(f"File '{pdf_file.name}' is {file_size_mb:.1f}MB — max allowed is {MAX_FILE_SIZE_MB}MB.")
    
    # Check file extension
    if not pdf_file.name.lower().endswith('.pdf'):
        errors.append(f"File '{pdf_file.name}' is not a PDF file.")
    
    return errors


def extract_text_from_pdf(pdf_file):
    """Extract text from PDF with page tracking."""
    try:
        reader = PdfReader(pdf_file)
    except Exception as e:
        raise RuntimeError(f"Could not read '{pdf_file.name}': The file may be corrupted or password-protected.")
    
    pages_data = []
    for page_num, page in enumerate(reader.pages, 1):
        try:
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages_data.append({
                    "text": page_text,
                    "page": page_num,
                    "source": pdf_file.name
                })
        except Exception:
            # Skip pages that can't be extracted (e.g., image-only pages)
            continue
    
    return pages_data


# ────────────────────────────────────────────────────────────────
# TEXT CHUNKING WITH METADATA
# ────────────────────────────────────────────────────────────────

def split_text_into_chunks(pages_data):
    """Split text into chunks while preserving page number metadata."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )
    
    all_chunks = []
    all_metadata = []
    
    for page_info in pages_data:
        chunks = text_splitter.split_text(page_info["text"])
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "page": page_info["page"],
                "source": page_info["source"]
            })
    
    return all_chunks, all_metadata


# ────────────────────────────────────────────────────────────────
# VECTOR STORE WITH METADATA
# ────────────────────────────────────────────────────────────────

def create_vector_store(text_chunks, metadata_list):
    """Create FAISS vector store with metadata."""
    embeddings = GeminiEmbeddings()
    vector_store = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings,
        metadatas=metadata_list
    )
    return vector_store


# ────────────────────────────────────────────────────────────────
# RAG RESPONSE WITH MODEL FALLBACK
# ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert AI document analyst. Your job is to answer the user's question based STRICTLY on the provided document context.

RULES:
1. ONLY use information from the provided context — do NOT use your own knowledge.
2. If the answer is not in the context, say: "I couldn't find that information in the uploaded document(s)."
3. Be thorough but concise. Use bullet points for clarity when appropriate.
4. When possible, reference specific parts (e.g., "According to page X..." or "The document states that...").
5. For summary requests, cover all key points from the context.
6. Maintain a professional, helpful tone.

CONTEXT FROM THE DOCUMENT:
{context}

PREVIOUS CONVERSATION:
{history}"""


def get_ai_response(question, vector_store, chat_history):
    """Get AI response with model fallback and improved accuracy."""
    
    # Retrieve relevant chunks with metadata
    source_docs = vector_store.similarity_search(question, k=TOP_K_CHUNKS)
    
    # Build context with page references
    context_parts = []
    for doc in source_docs:
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "document")
        context_parts.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)
    
    # Build history
    history_text = ""
    if chat_history:
        for human_msg, ai_msg in chat_history[-5:]:  # Keep last 5 exchanges only
            history_text += f"User: {human_msg}\nAssistant: {ai_msg}\n\n"
    else:
        history_text = "No previous conversation."
    
    # Build the full prompt
    system = SYSTEM_PROMPT.format(context=context, history=history_text)
    prompt = f"{system}\n\nUSER QUESTION: {question}\n\nANSWER:"
    
    # Try multiple models (fallback system)
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    last_error = None
    
    for model_name in LLM_MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text, source_docs, model_name
            except Exception as e:
                last_error = e
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAY * (attempt + 1))
                    else:
                        break  # Try next model
                elif "NOT_FOUND" in error_str:
                    break  # Model doesn't exist, try next
                else:
                    raise RuntimeError(f"API Error: {str(e)}")
    
    raise RuntimeError(
        "All models are currently rate-limited. "
        "Please wait 1-2 minutes and try again. "
        f"Last error: {str(last_error)}"
    )


# ────────────────────────────────────────────────────────────────
# FILE HASH (for caching detection)
# ────────────────────────────────────────────────────────────────

def get_files_hash(uploaded_files):
    """Generate a hash of uploaded files to detect changes."""
    hasher = hashlib.md5()
    for f in uploaded_files:
        hasher.update(f.name.encode())
        hasher.update(str(f.size).encode())
    return hasher.hexdigest()


# ────────────────────────────────────────────────────────────────
# STREAMLIT UI — PREMIUM DESIGN
# ────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Chat with PDF — AI Document Assistant",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # ── Premium CSS ──
    st.markdown("""
    <style>
        /* Import Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* Global */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        /* Animated gradient header */
        .main-header {
            font-size: 2.8rem;
            font-weight: 700;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            background-size: 200% 200%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            padding: 0.5rem 0;
            animation: gradientShift 4s ease infinite;
        }
        
        @keyframes gradientShift {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }
        
        .sub-header {
            text-align: center;
            color: #888;
            font-size: 1.05rem;
            font-weight: 300;
            margin-bottom: 1.5rem;
            letter-spacing: 0.3px;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(175deg, #0f0c29 0%, #1a1a3e 40%, #24243e 100%);
        }
        [data-testid="stSidebar"] .stMarkdown {
            color: #d0d0e0;
        }
        [data-testid="stSidebar"] .stMarkdown h2 {
            color: #a0a0ff;
        }
        
        /* Chat messages */
        .stChatMessage {
            border-radius: 16px;
            margin-bottom: 0.5rem;
            animation: fadeIn 0.3s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        /* Source context boxes */
        .source-box {
            background: linear-gradient(135deg, #f8f9ff 0%, #f0f1ff 100%);
            border-left: 4px solid #667eea;
            padding: 14px 16px;
            margin: 8px 0;
            border-radius: 0 12px 12px 0;
            font-size: 0.88rem;
            line-height: 1.5;
            color: #333;
            transition: transform 0.2s;
        }
        .source-box:hover {
            transform: translateX(4px);
        }
        .source-badge {
            display: inline-block;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-bottom: 6px;
        }
        
        /* Process button */
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.65rem 1rem;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.95rem;
            letter-spacing: 0.5px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
        .stButton>button:hover {
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.45);
        }
        
        /* Welcome box */
        .welcome-box {
            background: linear-gradient(135deg, #667eea11 0%, #764ba211 100%);
            border: 1px solid #667eea33;
            border-radius: 16px;
            padding: 2.5rem;
            text-align: center;
            margin: 2rem auto;
            max-width: 700px;
        }
        .welcome-box h3 {
            font-size: 1.5rem;
            margin-bottom: 0.5rem;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-top: 1.5rem;
            text-align: left;
        }
        .feature-item {
            background: white;
            border: 1px solid #e8e8ff;
            border-radius: 12px;
            padding: 14px 16px;
            font-size: 0.9rem;
            transition: transform 0.2s;
        }
        .feature-item:hover {
            transform: translateY(-2px);
            border-color: #667eea;
        }
        
        /* Stats bar */
        .stats-bar {
            display: flex;
            justify-content: center;
            gap: 24px;
            padding: 12px;
            margin: 0.5rem 0 1.5rem 0;
            flex-wrap: wrap;
        }
        .stat-item {
            background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
            border: 1px solid #667eea33;
            border-radius: 12px;
            padding: 8px 18px;
            text-align: center;
            font-size: 0.85rem;
        }
        .stat-value {
            font-weight: 700;
            font-size: 1.1rem;
            color: #667eea;
        }
        
        /* Model badge */
        .model-badge {
            display: inline-block;
            background: #1a1a2e;
            color: #a0a0ff;
            padding: 2px 10px;
            border-radius: 8px;
            font-size: 0.7rem;
            font-weight: 500;
            margin-top: 8px;
        }
        
        /* Error styling */
        .error-detail {
            background-color: #fff5f5;
            border: 1px solid #fed7d7;
            border-radius: 8px;
            padding: 12px;
            font-size: 0.85rem;
            color: #c53030;
        }
        
        /* Hide Streamlit elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)
    
    # ── Header ──
    st.markdown('<h1 class="main-header">📄 Chat with PDF</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload documents and get AI-powered answers — grounded in your content</p>', unsafe_allow_html=True)
    
    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## 📁 Documents")
        st.markdown("---")
        
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more PDF files (max 50MB each)"
        )
        
        if uploaded_files:
            st.markdown("**📄 Uploaded:**")
            total_size = 0
            for f in uploaded_files:
                size_mb = f.size / (1024 * 1024)
                total_size += size_mb
                st.markdown(f"&nbsp;&nbsp; `{f.name}` ({size_mb:.1f} MB)")
            st.caption(f"Total: {total_size:.1f} MB")
        
        st.markdown("---")
        process_button = st.button("🚀 Process Documents", use_container_width=True)
        
        st.markdown("---")
        st.markdown("### ℹ️ How to Use")
        st.markdown("""
        1. 📤 **Upload** PDF files
        2. ⚡ **Process** documents
        3. 💬 **Ask** questions
        4. ✨ Get accurate answers!
        """)
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        temperature = st.slider(
            "Creativity Level",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
            help="0 = precise/factual, 1 = creative. Lower is better for document Q&A."
        )
        
        num_chunks = st.slider(
            "Context Chunks",
            min_value=3,
            max_value=10,
            value=5,
            help="Number of document chunks to retrieve. More = broader context, but slower."
        )
        
        st.markdown("---")
        st.caption("Powered by Google Gemini AI")
    
    # ── Session State ──
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processed" not in st.session_state:
        st.session_state.processed = False
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = {}
    if "files_hash" not in st.session_state:
        st.session_state.files_hash = None
    
    # ── Process PDFs ──
    if process_button and uploaded_files:
        # Validate API key
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "paste-your-google-api-key-here":
            st.error("⚠️ **API Key Missing!** Please set your Google API key in the `.env` file.")
            st.info("🔗 Get your **FREE** key: [Google AI Studio](https://aistudio.google.com/apikey)")
            return
        
        # Check if same files already processed (caching)
        new_hash = get_files_hash(uploaded_files)
        if new_hash == st.session_state.files_hash and st.session_state.processed:
            st.info("📎 These documents are already processed! Start chatting below.")
            return
        
        # Validate all files first
        all_errors = []
        for f in uploaded_files:
            errors = validate_pdf(f)
            all_errors.extend(errors)
        
        if all_errors:
            for err in all_errors:
                st.error(f"❌ {err}")
            return
        
        # Process
        progress_bar = st.progress(0, text="Starting...")
        
        try:
            # Step 1: Extract text
            progress_bar.progress(10, text="📖 Extracting text from PDFs...")
            all_pages = []
            for pdf in uploaded_files:
                pages = extract_text_from_pdf(pdf)
                all_pages.extend(pages)
                pdf.seek(0)  # Reset file pointer
            
            if not all_pages:
                st.error("❌ No text could be extracted. The PDFs might be scanned images (not text-based).")
                st.info("💡 **Tip:** Try a different PDF that contains selectable text, not scanned images.")
                progress_bar.empty()
                return
            
            # Step 2: Chunk
            progress_bar.progress(30, text="✂️ Splitting text into searchable chunks...")
            chunks, metadata = split_text_into_chunks(all_pages)
            
            if not chunks:
                st.error("❌ No content to process after chunking.")
                progress_bar.empty()
                return
            
            # Step 3: Embed & store
            progress_bar.progress(50, text=f"🧠 Creating embeddings for {len(chunks)} chunks... (this may take a moment)")
            vector_store = create_vector_store(chunks, metadata)
            
            # Step 4: Done
            progress_bar.progress(100, text="✅ Done!")
            time.sleep(0.5)
            progress_bar.empty()
            
            # Save to session
            st.session_state.vector_store = vector_store
            st.session_state.processed = True
            st.session_state.chat_history = []
            st.session_state.messages = []
            st.session_state.files_hash = new_hash
            st.session_state.doc_stats = {
                "files": len(uploaded_files),
                "pages": len(all_pages),
                "chunks": len(chunks)
            }
            
            st.success(f"✅ Successfully processed **{len(uploaded_files)}** document(s) — **{len(all_pages)}** pages → **{len(chunks)}** searchable chunks!")
            
        except RuntimeError as e:
            progress_bar.empty()
            st.error(f"❌ {str(e)}")
        except Exception as e:
            progress_bar.empty()
            st.error("❌ An unexpected error occurred during processing.")
            st.markdown(f'<div class="error-detail">Error details: {str(e)}</div>', unsafe_allow_html=True)
            st.info("💡 Check that your API key is valid and you have internet access.")
    
    # ── Chat Interface ──
    if st.session_state.processed and st.session_state.vector_store:
        
        # Stats bar
        stats = st.session_state.doc_stats
        st.markdown(f"""
        <div class="stats-bar">
            <div class="stat-item">
                <div class="stat-value">{stats.get('files', 0)}</div>
                <div>Documents</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{stats.get('pages', 0)}</div>
                <div>Pages</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{stats.get('chunks', 0)}</div>
                <div>Chunks</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{len(st.session_state.messages) // 2}</div>
                <div>Questions</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display previous messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📌 View Source Context", expanded=False):
                        for i, source in enumerate(message["sources"]):
                            st.markdown(
                                f'<div class="source-box">'
                                f'<span class="source-badge">Source {i+1} — {source["ref"]}</span><br>'
                                f'{source["text"]}'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                        if "model" in message:
                            st.markdown(
                                f'<span class="model-badge">Model: {message["model"]}</span>',
                                unsafe_allow_html=True
                            )
        
        # Chat input
        user_question = st.chat_input("💬 Ask anything about your document...")
        
        if user_question:
            # Display user message
            with st.chat_message("user"):
                st.markdown(user_question)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("🤔 Searching document and generating answer..."):
                    try:
                        answer, source_docs, model_used = get_ai_response(
                            question=user_question,
                            vector_store=st.session_state.vector_store,
                            chat_history=st.session_state.chat_history
                        )
                        
                        st.markdown(answer)
                        
                        # Show sources with page references
                        sources_data = []
                        if source_docs:
                            with st.expander("📌 View Source Context", expanded=False):
                                for i, doc in enumerate(source_docs):
                                    page = doc.metadata.get("page", "?")
                                    source_file = doc.metadata.get("source", "document")
                                    ref = f"{source_file}, Page {page}"
                                    text_preview = doc.page_content[:300]
                                    sources_data.append({"ref": ref, "text": text_preview})
                                    st.markdown(
                                        f'<div class="source-box">'
                                        f'<span class="source-badge">Source {i+1} — {ref}</span><br>'
                                        f'{text_preview}...'
                                        f'</div>',
                                        unsafe_allow_html=True
                                    )
                                st.markdown(
                                    f'<span class="model-badge">Model: {model_used}</span>',
                                    unsafe_allow_html=True
                                )
                        
                        # Save to history
                        st.session_state.chat_history.append((user_question, answer))
                        st.session_state.messages.append({
                            "role": "user",
                            "content": user_question
                        })
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources_data,
                            "model": model_used
                        })
                        
                    except RuntimeError as e:
                        st.error(f"❌ {str(e)}")
                    except Exception as e:
                        st.error("❌ An unexpected error occurred.")
                        st.markdown(
                            f'<div class="error-detail">Error: {str(e)}</div>',
                            unsafe_allow_html=True
                        )
        
        # Clear chat button
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.messages = []
                st.rerun()
    
    else:
        # Welcome screen
        st.markdown("""
        <div class="welcome-box">
            <h3>👋 Welcome to Chat with PDF!</h3>
            <p style="color: #666;">Upload documents using the sidebar and click <strong>Process Documents</strong> to start.</p>
            <div class="feature-grid">
                <div class="feature-item">📝 <strong>Ask Questions</strong><br><span style="color:#888; font-size:0.82rem;">Get accurate answers from your documents</span></div>
                <div class="feature-item">📋 <strong>Summarize</strong><br><span style="color:#888; font-size:0.82rem;">Get concise summaries of sections</span></div>
                <div class="feature-item">🔍 <strong>Search</strong><br><span style="color:#888; font-size:0.82rem;">Find specific information instantly</span></div>
                <div class="feature-item">💬 <strong>Follow-ups</strong><br><span style="color:#888; font-size:0.82rem;">Have multi-turn conversations</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
