"""Production entry point for Document Intelligence Assistant (Gemini 3.5 Hybrid RAG)."""

from __future__ import annotations

import html
import json
from pathlib import Path
import uuid
import streamlit as st

from src.config import SUPPORTED_EXTENSIONS, WORKSPACES_DIR, get_env_api_key
from src.document_processor import process_uploaded_file
from src.rag_engine import (
    PipelineTrace,
    generate_starter_questions,
    retrieve_context,
    stream_rag_answer,
)
from src.ui_styles import CUSTOM_CSS, render_ambient_background, render_hero
from src.vector_store import HybridKnowledgeBase

st.set_page_config(
    page_title="Document Intelligence Assistant",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.markdown(render_ambient_background(), unsafe_allow_html=True)

# Hide sidebar completely for a pure, focused chat-window experience
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { display: none; }
    [data-testid="collapsedControl"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRODUCTION_MODEL = "gemini-3.5-flash"


def _history_path() -> Path:
    return WORKSPACES_DIR / st.session_state["session_id"] / "chat_history.json"


def _save_chat_history(history: list[dict]) -> None:
    serializable = [
        {"role": m["role"], "content": m["content"]}
        for m in history
    ]
    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def _load_chat_history() -> list[dict]:
    path = _history_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def _init_session_state() -> None:
    defaults = {
        "session_id": f"session_{uuid.uuid4().hex[:12]}",
        "starter_questions": [],
        "pending_question": None,
        "is_processing": False,
        "stop_requested": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = _load_chat_history()


_init_session_state()

api_key = get_env_api_key()
kb = HybridKnowledgeBase(st.session_state["session_id"])
kb_stats = kb.stats()


def _render_citations(retrieved_chunks: list) -> None:
    if not retrieved_chunks:
        return
    with st.expander(f"Sources & Citations ({len(retrieved_chunks)})", expanded=False):
        for idx, item in enumerate(retrieved_chunks, start=1):
            c = item.chunk
            safe_source = html.escape(str(c.source))
            safe_page = html.escape(str(c.page))
            safe_content = html.escape(
                c.content[:650] + ("..." if len(c.content) > 650 else "")
            )
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-header">
                        <span class="citation-title">[{idx}] {safe_source}</span>
                        <span class="citation-page">Page / Section {safe_page}</span>
                    </div>
                    <div class="citation-body">{safe_content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _export_chat_markdown(history: list[dict]) -> str:
    lines = ["# Document Intelligence Chat Export\n"]
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}\n\n{msg['content']}\n")
    return "\n---\n\n".join(lines)


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    render_hero(
        doc_count=kb_stats["doc_count"],
        chunk_count=kb_stats["chunk_count"],
    ),
    unsafe_allow_html=True,
)

if not api_key:
    st.error(
        "Server configuration required: `GEMINI_API_KEY` is not set in environment variables or Streamlit secrets."
    )

chat_history = st.session_state["chat_history"]

# ---------------------------------------------------------------------------
# Active Documents Bar (compact, inside chat window)
# ---------------------------------------------------------------------------
if kb.documents:
    with st.expander(f"Active Documents ({len(kb.documents)})", expanded=False):
        for fhash, meta in list(kb.documents.items()):
            col_name, col_del = st.columns([6, 1])
            with col_name:
                st.markdown(
                    f"**{meta['filename']}** · `{meta['file_type'].upper()}` · {meta['chunk_count']} sections"
                )
            with col_del:
                if st.button("✕", key=f"del_{fhash[:8]}", help="Remove document"):
                    kb.remove_document(
                        file_hash=fhash,
                        embedding_mode="gemini",
                        api_key=api_key,
                    )
                    st.session_state["starter_questions"] = []
                    st.rerun()

        col_clr_docs, col_exp, col_clr_chat = st.columns(3)
        with col_clr_docs:
            if st.button("Clear All Documents", use_container_width=True):
                kb.clear()
                st.session_state["chat_history"] = []
                st.session_state["starter_questions"] = []
                st.rerun()
        with col_exp:
            if chat_history:
                st.download_button(
                    "Export Chat (.md)",
                    data=_export_chat_markdown(chat_history),
                    file_name="document_chat.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
        with col_clr_chat:
            if chat_history and st.button("Clear Chat", use_container_width=True):
                st.session_state["chat_history"] = []
                st.rerun()

# Starter questions when chat is empty and docs are ready
if not chat_history and kb_stats["chunk_count"] > 0 and api_key:
    starters = st.session_state["starter_questions"]
    if not starters:
        if st.button("✨ Suggest Questions from Your Documents"):
            with st.spinner("Analyzing documents..."):
                starters = generate_starter_questions(api_key, kb)
                st.session_state["starter_questions"] = starters
                st.rerun()
    if starters:
        st.markdown("**Suggested questions:**")
        q_cols = st.columns(len(starters))
        for idx, q_text in enumerate(starters):
            with q_cols[idx]:
                if st.button(q_text, key=f"starter_{idx}", use_container_width=True):
                    st.session_state["pending_question"] = q_text
                    st.rerun()

# Render chat history
for msg in chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            _render_citations(msg["citations"])

# ---------------------------------------------------------------------------
# Chat Input Row: Modern Glassmorphic Command Bar + Right-side SVG Controls
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Modern Glassmorphic Search / Chat Input Bar */
    [data-testid="stChatInput"] {
        background: rgba(24, 24, 27, 0.9) !important;
        border: 1px solid rgba(113, 113, 122, 0.35) !important;
        border-radius: 16px !important;
        padding: 4px 8px !important;
        backdrop-filter: blur(12px) !important;
        box-shadow: 0 10px 26px -10px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease, transform 0.25s ease !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(239, 68, 68, 0.7) !important;
        box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.16), 0 14px 30px -10px rgba(220, 38, 38, 0.22) !important;
        transform: translateY(-1px);
    }
    [data-testid="stChatInput"] textarea {
        color: #f4f4f5 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #71717a !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%) !important;
        color: #fafafa !important;
        border-radius: 11px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 14px -4px rgba(220, 38, 38, 0.55) !important;
    }

    /* Right-side '+' popover button with crisp SVG plus icon */
    [data-testid="stPopover"] > button {
        width: 46px !important;
        height: 46px !important;
        min-height: 46px !important;
        padding: 0 !important;
        background: rgba(24, 24, 27, 0.92) !important;
        border: 1px solid rgba(113, 113, 122, 0.38) !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 20px -8px rgba(0, 0, 0, 0.7) !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 20px 20px !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23f4f4f5' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='12' y1='5' x2='12' y2='19'/%3E%3Cline x1='5' y1='12' x2='19' y2='12'/%3E%3C/svg%3E") !important;
    }
    [data-testid="stPopover"] > button svg,
    [data-testid="stPopover"] > button p {
        display: none !important;
    }
    [data-testid="stPopover"] > button:hover {
        border-color: rgba(239, 68, 68, 0.75) !important;
        transform: translateY(-2px);
    }

    /* Right-side Stop button with crisp SVG square icon */
    div.st-key-stop_btn button {
        width: 46px !important;
        height: 46px !important;
        min-height: 46px !important;
        padding: 0 !important;
        background: rgba(24, 24, 27, 0.92) !important;
        border: 1px solid rgba(220, 38, 38, 0.5) !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 20px -8px rgba(0, 0, 0, 0.7) !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 16px 16px !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23ef4444'%3E%3Crect x='4' y='4' width='16' height='16' rx='3'/%3E%3C/svg%3E") !important;
    }
    div.st-key-stop_btn button p {
        display: none !important;
    }
    div.st-key-stop_btn button:hover {
        border-color: #ef4444 !important;
        background-color: rgba(220, 38, 38, 0.18) !important;
        transform: translateY(-2px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

col_input, col_plus, col_stop = st.columns([9.8, 0.85, 0.85], vertical_alignment="center")

with col_input:
    user_input = st.chat_input(
        "Ask a question about your uploaded documents...",
        disabled=not (api_key and kb_stats["chunk_count"] > 0),
    )

with col_plus:
    with st.popover("\u200b", help="Browse & upload PDF, DOCX, TXT, MD, CSV"):
        st.markdown("**Upload Documents**")
        uploaded_files = st.file_uploader(
            "PDF, DOCX, TXT, MD, CSV",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("Process & Index", type="primary", use_container_width=True):
            if not api_key:
                st.error("Gemini API key is not configured on the server.")
            else:
                progress = st.progress(0)
                for idx, up_file in enumerate(uploaded_files):
                    try:
                        raw_bytes = up_file.read()
                        chunks, doc_meta = process_uploaded_file(
                            file_bytes=raw_bytes,
                            filename=up_file.name,
                            chunk_size=900,
                            chunk_overlap=180,
                        )
                        status_res = kb.add_document(
                            chunks=chunks,
                            doc_meta=doc_meta,
                            embedding_mode="gemini",
                            api_key=api_key,
                        )
                        if status_res == "duplicate":
                            st.info(f"Already indexed: {up_file.name}")
                        else:
                            st.success(f"Ready: {up_file.name}")
                    except Exception as exc:
                        st.error(f"Could not process {up_file.name}: {exc}")
                    progress.progress((idx + 1) / len(uploaded_files))
                st.session_state["starter_questions"] = []
                st.rerun()

with col_stop:
    if st.button("\u200b", key="stop_btn", help="Stop processing"):
        st.session_state["stop_requested"] = True
        st.session_state["is_processing"] = False
        st.rerun()

if st.session_state.get("pending_question"):
    user_input = st.session_state.pop("pending_question")

if user_input:
    st.session_state["stop_requested"] = False
    st.session_state["is_processing"] = True
    chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            with st.status("Searching documents...", expanded=False) as status:
                trace: PipelineTrace = retrieve_context(
                    kb=kb,
                    query=user_input,
                    api_key=api_key,
                    chat_history=chat_history[:-1],
                    top_k=5,
                    retrieval_mode="hybrid",
                    alpha=0.6,
                    use_query_rewrite=True,
                )
                status.update(
                    label=f"Found {len(trace.retrieved_chunks)} relevant sections",
                    state="complete",
                )

            def _cancellable_stream():
                for chunk in stream_rag_answer(
                    api_key=api_key,
                    model=PRODUCTION_MODEL,
                    query=user_input,
                    trace=trace,
                    chat_history=chat_history[:-1],
                    response_style="Balanced & Cited",
                    strict_grounding=True,
                    temperature=0.2,
                ):
                    if st.session_state.get("stop_requested"):
                        break
                    yield chunk

            answer_text = st.write_stream(_cancellable_stream())
            _render_citations(trace.retrieved_chunks)
            chat_history.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "citations": trace.retrieved_chunks,
                }
            )
            _save_chat_history(chat_history)
        except Exception as exc:
            st.error(f"Unable to generate response: {exc}")
        finally:
            st.session_state["is_processing"] = False
