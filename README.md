# Document Intelligence Assistant — Gemini 3.5 Hybrid RAG

A production-ready, 100% free-tier compatible **Retrieval-Augmented Generation (RAG)** web application powered by **Google Gemini 3.5** (`gemini-3.5-flash` & `gemini-3.5-flash-lite`), **FAISS** semantic search, and **BM25** lexical keyword fusion.

---

## Features

- **Multi-Format Document Ingestion**: Upload and index **PDF** (PyMuPDF + `pypdf` fallback), **DOCX**, **TXT**, **MD**, and **CSV** files directly from the chat bar (`➕` button).
- **Hybrid RAG Architecture**:
  - **Dense Semantic Search** via FAISS (`gemini-embedding-001` with `text-embedding-004` fallback)
  - **Sparse Lexical Search** via `BM25Okapi` (`rank-bm25`)
  - **Reciprocal Rank Fusion (RRF)** combining semantic and keyword rankings
  - **Query Rewriting & Multi-Query Expansion** using `gemini-3.5-flash-lite`
- **Grounded Streaming & Citations**: Real-time streaming responses from `gemini-3.5-flash` with expandable source citation cards and strict anti-hallucination grounding.
- **Session-Isolated & Persistent**: Each user session gets an isolated workspace (`data/workspaces/<session_id>/`) with persistent **Chat History** (`chat_history.json`) and Markdown export.
- **Modern Red, Black & Ash 3D UI**: Glassmorphic command bar, right-side SVG `➕` upload popover and `■` stop button, 3D rotating cube hero, and smooth animations.

---

## Quick Start (Local)

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/Thumula99/RAG-Based-PDF-Question-Answering-System.git
cd RAG-Based-PDF-Question-Answering-System
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Configure Your Free Gemini API Key
Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey), then create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the App
```powershell
.\venv\Scripts\streamlit.exe run app.py
```

---

## Deployment

### Streamlit Community Cloud
1. Push this repository to GitHub.
2. Connect the repo in [Streamlit Community Cloud](https://share.streamlit.io/).
3. Add `GEMINI_API_KEY = "your_key_here"` under **App Settings → Secrets**.

### Docker
```bash
docker build -t gemini-rag-app .
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key_here gemini-rag-app
```

---

## Project Structure

```text
├── app.py                      # Streamlit entry point & chat UI
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Production container image
├── .env.example                # Environment variable template
├── .streamlit/config.toml      # Red, Black & Ash theme config
└── src/
    ├── config.py               # Model presets, secrets & paths
    ├── document_processor.py   # Multi-format parsing & chunking
    ├── vector_store.py         # Persistent FAISS + BM25 Hybrid KB
    ├── rag_engine.py           # Query rewriting, RRF & Gemini streaming
    └── ui_styles.py            # Custom 3D CSS & hero components
```
