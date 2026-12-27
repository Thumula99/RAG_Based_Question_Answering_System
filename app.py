"""Production entry point for Document Intelligence Assistant.

UI-only redesign:
- Keeps the existing Gemini Hybrid RAG backend and public function contracts.
- Adds a futuristic, responsive workspace with dark/light themes.
- Persists chat messages and lightweight citation snapshots in the session workspace.
"""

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
from src.vector_store import HybridKnowledgeBase


# ---------------------------------------------------------------------------
# Page and session configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="NEXUS · Document Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRODUCTION_MODEL = "gemini-3.5-flash"


def _init_session_state() -> None:
    defaults = {
        "session_id": f"session_{uuid.uuid4().hex[:12]}",
        "starter_questions": [],
        "pending_question": None,
        "is_processing": False,
        "stop_requested": False,
        "ui_theme": "dark",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = _load_chat_history()


def _history_path() -> Path:
    return WORKSPACES_DIR / st.session_state["session_id"] / "chat_history.json"


def _chunk_field(chunk, field: str, default=""):
    if isinstance(chunk, dict):
        return chunk.get(field, default)
    return getattr(chunk, field, default)


def _citation_snapshot(item) -> dict:
    """Convert a retrieved result into JSON-safe citation metadata."""
    chunk = item.get("chunk", item) if isinstance(item, dict) else getattr(item, "chunk", item)
    return {
        "source": str(_chunk_field(chunk, "source", "Unknown source")),
        "page": str(_chunk_field(chunk, "page", "—")),
        "content": str(_chunk_field(chunk, "content", "")),
    }


def _save_chat_history(history: list[dict]) -> None:
    serializable = []
    for message in history:
        record = {
            "role": message.get("role", "assistant"),
            "content": str(message.get("content", "")),
        }
        if message.get("citations"):
            record["citations"] = [
                _citation_snapshot(item) for item in message["citations"]
            ]
        serializable.append(record)

    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_chat_history() -> list[dict]:
    path = _history_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []
    return []


_init_session_state()

api_key = get_env_api_key()
kb = HybridKnowledgeBase(st.session_state["session_id"])
kb_stats = kb.stats()
chat_history = st.session_state["chat_history"]


# ---------------------------------------------------------------------------
# Theme system
# ---------------------------------------------------------------------------

def _inject_styles(theme: str) -> None:
    dark = theme == "dark"
    tokens = {
        "bg": "#070914" if dark else "#F4F6FC",
        "bg_glow": "rgba(92, 65, 255, .18)" if dark else "rgba(92, 65, 255, .10)",
        "panel": "rgba(17, 21, 42, .82)" if dark else "rgba(255, 255, 255, .88)",
        "panel_solid": "#11152A" if dark else "#FFFFFF",
        "panel_soft": "rgba(30, 36, 66, .62)" if dark else "rgba(235, 239, 251, .92)",
        "border": "rgba(151, 163, 220, .17)" if dark else "rgba(104, 117, 165, .19)",
        "text": "#F2F4FF" if dark else "#171A2B",
        "muted": "#929AB9" if dark else "#68708B",
        "input": "rgba(9, 12, 28, .92)" if dark else "rgba(255, 255, 255, .96)",
        "shadow": "rgba(0, 0, 0, .28)" if dark else "rgba(40, 52, 100, .10)",
        "grid": "rgba(141, 153, 220, .055)" if dark else "rgba(95, 111, 170, .055)",
    }

    css = """
    <style>
    :root {
      --nexus-bg: __BG__;
      --nexus-glow: __GLOW__;
      --nexus-panel: __PANEL__;
      --nexus-panel-solid: __PANEL_SOLID__;
      --nexus-panel-soft: __PANEL_SOFT__;
      --nexus-border: __BORDER__;
      --nexus-text: __TEXT__;
      --nexus-muted: __MUTED__;
      --nexus-input: __INPUT__;
      --nexus-shadow: __SHADOW__;
      --nexus-grid: __GRID__;
      --nexus-violet: #8B7CFF;
      --nexus-cyan: #42D9F5;
      --nexus-pink: #F278C8;
    }

    html, body, [data-testid="stAppViewContainer"] {
      background:
        radial-gradient(ellipse at 12% 0%, var(--nexus-glow), transparent 36%),
        radial-gradient(ellipse at 92% 18%, rgba(37, 194, 226, .075), transparent 30%),
        var(--nexus-bg) !important;
      color: var(--nexus-text) !important;
    }
    [data-testid="stHeader"] { background: transparent !important; }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stMainBlockContainer"] {
      max-width: 1600px;
      padding-top: 1.25rem;
      padding-bottom: 2.5rem;
    }
    [data-testid="stSidebar"] { background: var(--nexus-panel-solid); }
    [data-testid="stMarkdownContainer"], [data-testid="stText"],
    p, label, span, h1, h2, h3, h4 { color: var(--nexus-text); }
    .stCaption, [data-testid="stCaptionContainer"] p { color: var(--nexus-muted) !important; }

    /* Subtle technical grid */
    [data-testid="stAppViewContainer"]::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 0;
      opacity: .7;
      background-image:
        linear-gradient(var(--nexus-grid) 1px, transparent 1px),
        linear-gradient(90deg, var(--nexus-grid) 1px, transparent 1px);
      background-size: 42px 42px;
      mask-image: linear-gradient(to bottom, black, transparent 82%);
    }
    [data-testid="stMain"] { position: relative; z-index: 1; }

    /* Brand and top-level panels */
    .nexus-brand {
      display:flex; align-items:center; gap:12px;
      padding: 7px 0 18px;
    }
    .nexus-mark {
      width:42px; height:42px; border-radius:14px;
      display:grid; place-items:center; color:white; font-size:21px;
      background:linear-gradient(135deg,#7767FF,#35CBEA 72%,#F278C8);
      box-shadow:0 0 28px rgba(115,103,255,.34);
    }
    .nexus-brand-name { font-size:16px; font-weight:800; letter-spacing:.13em; }
    .nexus-brand-sub { color:var(--nexus-muted); font-size:10px; letter-spacing:.19em; margin-top:2px; }
    .nexus-eyebrow {
      color:var(--nexus-cyan); font-size:10px; font-weight:800;
      letter-spacing:.2em; text-transform:uppercase;
    }
    .nexus-title {
      font-size: clamp(27px, 3.4vw, 43px); line-height:1.08;
      font-weight:800; letter-spacing:-.045em; margin:7px 0 9px;
      background:linear-gradient(95deg,var(--nexus-text) 12%,#A99FFF 58%,#56DDF0 100%);
      -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .nexus-subtitle { color:var(--nexus-muted); font-size:13px; line-height:1.65; }
    .nexus-panel {
      background:var(--nexus-panel);
      border:1px solid var(--nexus-border);
      border-radius:20px;
      padding:17px;
      box-shadow:0 18px 55px var(--nexus-shadow);
      backdrop-filter: blur(18px);
    }
    .nexus-panel-heading {
      display:flex; align-items:center; justify-content:space-between;
      gap:8px; margin-bottom:13px; font-size:12px; font-weight:800;
      letter-spacing:.11em; text-transform:uppercase;
    }
    .nexus-kicker { color:var(--nexus-muted); font-size:10px; letter-spacing:.14em; text-transform:uppercase; }
    .nexus-stat {
      background:var(--nexus-panel-soft); border:1px solid var(--nexus-border);
      border-radius:15px; padding:13px 14px; min-height:82px;
    }
    .nexus-stat-value { font-size:25px; line-height:1.15; font-weight:800; letter-spacing:-.04em; }
    .nexus-stat-label { color:var(--nexus-muted); font-size:10px; margin-top:5px; letter-spacing:.09em; text-transform:uppercase; }
    .nexus-status {
      display:inline-flex; align-items:center; gap:7px;
      border:1px solid rgba(69,220,170,.25); color:#55DDB2;
      background:rgba(69,220,170,.08); padding:6px 10px;
      border-radius:999px; font-size:10px; font-weight:700; letter-spacing:.08em;
    }
    .nexus-dot { width:6px; height:6px; border-radius:50%; background:#55DDB2; box-shadow:0 0 10px #55DDB2; }
    .nexus-divider { height:1px; background:var(--nexus-border); margin:15px 0; }
    .nexus-doc {
      display:flex; align-items:center; gap:10px;
      padding:10px; border-radius:13px; margin:7px 0;
      border:1px solid var(--nexus-border); background:var(--nexus-panel-soft);
    }
    .nexus-file-icon {
      width:34px; height:38px; border-radius:9px; display:grid; place-items:center;
      color:#B9B0FF; background:rgba(139,124,255,.13); font-size:15px;
    }
    .nexus-doc-name { font-size:11px; font-weight:700; overflow-wrap:anywhere; }
    .nexus-doc-meta { color:var(--nexus-muted); font-size:10px; margin-top:3px; }
    .nexus-chat-empty {
      text-align:center; padding:38px 15px 30px;
      border:1px dashed var(--nexus-border); border-radius:20px;
      background:linear-gradient(145deg,var(--nexus-panel),transparent);
    }
    .nexus-orb {
      width:68px; height:68px; border-radius:23px; margin:0 auto 17px;
      display:grid; place-items:center; font-size:29px; color:white;
      background:linear-gradient(140deg,#7767FF,#28CBEA);
      box-shadow:0 0 42px rgba(108,106,255,.28);
    }
    .nexus-empty-title { font-size:20px; font-weight:800; letter-spacing:-.03em; }
    .nexus-empty-copy { color:var(--nexus-muted); font-size:12px; margin-top:7px; }
    .nexus-citation {
      border:1px solid var(--nexus-border); background:var(--nexus-panel-soft);
      border-radius:12px; padding:12px 14px; margin:8px 0;
    }
    .nexus-citation-head { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; }
    .nexus-citation-title { font-size:11px; font-weight:800; }
    .nexus-citation-page { color:var(--nexus-muted); font-size:10px; }
    .nexus-citation-body { color:var(--nexus-muted); font-size:11px; line-height:1.6; margin-top:8px; }
    .nexus-footer { color:var(--nexus-muted); font-size:10px; text-align:center; padding:16px 0 3px; letter-spacing:.08em; }

    /* Streamlit controls */
    .stButton > button, .stDownloadButton > button {
      border:1px solid var(--nexus-border) !important;
      border-radius:12px !important;
      background:var(--nexus-panel-soft) !important;
      color:var(--nexus-text) !important;
      font-size:11px !important; font-weight:700 !important;
      min-height:38px; transition:all .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
      border-color:rgba(139,124,255,.7) !important;
      box-shadow:0 0 0 3px rgba(139,124,255,.10),0 8px 24px var(--nexus-shadow) !important;
      transform:translateY(-1px);
    }
    .stButton > button[kind="primary"] {
      background:linear-gradient(105deg,#7667F8,#4A9EEB) !important;
      color:white !important; border:0 !important;
    }
    [data-testid="stChatInput"] {
      background:var(--nexus-input) !important;
      border:1px solid var(--nexus-border) !important;
      border-radius:18px !important; padding:5px 8px !important;
      box-shadow:0 12px 36px var(--nexus-shadow),0 0 0 1px rgba(139,124,255,.035) !important;
      backdrop-filter:blur(16px);
    }
    [data-testid="stChatInput"]:focus-within {
      border-color:rgba(139,124,255,.8) !important;
      box-shadow:0 0 0 3px rgba(139,124,255,.13),0 14px 38px var(--nexus-shadow) !important;
    }
    [data-testid="stChatInput"] textarea { color:var(--nexus-text) !important; font-size:13px !important; }
    [data-testid="stChatInput"] textarea::placeholder { color:var(--nexus-muted) !important; }
    [data-testid="stChatInputSubmitButton"] {
      background:linear-gradient(135deg,#7969FF,#399DDF) !important;
      color:white !important; border-radius:12px !important;
    }
    [data-testid="stFileUploader"] {
      border:1px dashed var(--nexus-border); border-radius:14px;
      background:var(--nexus-panel-soft); padding:8px;
    }
    [data-testid="stExpander"] {
      border:1px solid var(--nexus-border) !important;
      border-radius:14px !important; background:var(--nexus-panel-soft) !important;
    }
    [data-testid="stChatMessage"] {
      background:var(--nexus-panel) !important;
      border:1px solid var(--nexus-border) !important;
      border-radius:17px !important; padding:12px 15px !important;
      margin:10px 0 !important;
    }
    [data-testid="stStatus"] {
      border:1px solid var(--nexus-border) !important;
      background:var(--nexus-panel-soft) !important;
      border-radius:13px !important;
    }
    div[data-baseweb="select"] > div, div[data-baseweb="popover"] {
      background:var(--nexus-panel-solid) !important;
      border-color:var(--nexus-border) !important;
    }
    [data-testid="stMarkdownContainer"] code {
      color:#B9B0FF; background:var(--nexus-panel-soft);
    }
    @media (max-width: 900px) {
      [data-testid="stMainBlockContainer"] { padding-left:1rem; padding-right:1rem; }
      .nexus-panel { padding:13px; }
    }
    </style>
    """

    replacements = {
        "__BG__": tokens["bg"],
        "__GLOW__": tokens["bg_glow"],
        "__PANEL__": tokens["panel"],
        "__PANEL_SOLID__": tokens["panel_solid"],
        "__PANEL_SOFT__": tokens["panel_soft"],
        "__BORDER__": tokens["border"],
        "__TEXT__": tokens["text"],
        "__MUTED__": tokens["muted"],
        "__INPUT__": tokens["input"],
        "__SHADOW__": tokens["shadow"],
        "__GRID__": tokens["grid"],
    }
    for key, value in replacements.items():
        css = css.replace(key, value)
    st.markdown(css, unsafe_allow_html=True)


_inject_styles(st.session_state["ui_theme"])


# ---------------------------------------------------------------------------
# Reusable rendering helpers
# ---------------------------------------------------------------------------

def _render_citations(retrieved_chunks: list) -> None:
    if not retrieved_chunks:
        return

    with st.expander(f"✦  SOURCE INTELLIGENCE · {len(retrieved_chunks)} REFERENCES", expanded=False):
        for index, item in enumerate(retrieved_chunks, start=1):
            snapshot = _citation_snapshot(item)
            source = html.escape(snapshot["source"])
            page = html.escape(snapshot["page"])
            content = html.escape(
                snapshot["content"][:700] + ("…" if len(snapshot["content"]) > 700 else "")
            )
            st.markdown(
                f"""
                <div class="nexus-citation">
                  <div class="nexus-citation-head">
                    <span class="nexus-citation-title">[{index}] {source}</span>
                    <span class="nexus-citation-page">PAGE / SECTION {page}</span>
                  </div>
                  <div class="nexus-citation-body">{content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _export_chat_markdown(history: list[dict]) -> str:
    lines = ["# NEXUS · Document Intelligence Chat Export\n"]
    for message in history:
        role = "You" if message.get("role") == "user" else "NEXUS AI"
        lines.append(f"## {role}\n\n{message.get('content', '')}\n")
        citations = message.get("citations", [])
        if citations:
            lines.append("### Sources\n")
            for index, citation in enumerate(citations, start=1):
                snap = _citation_snapshot(citation)
                lines.append(
                    f"{index}. **{snap['source']}** · Page / Section {snap['page']}\n"
                )
    return "\n---\n\n".join(lines)


def _render_document_list() -> None:
    if not kb.documents:
        st.markdown(
            '<div class="nexus-kicker" style="padding:8px 2px 12px;">No indexed documents yet</div>',
            unsafe_allow_html=True,
        )
        return

    for file_hash, metadata in list(kb.documents.items()):
        filename = str(metadata.get("filename", "Untitled document"))
        file_type = str(metadata.get("file_type", "file")).upper()
        count = metadata.get("chunk_count", 0)
        st.markdown(
            f"""
            <div class="nexus-doc">
              <div class="nexus-file-icon">▤</div>
              <div style="min-width:0;flex:1;">
                <div class="nexus-doc-name">{html.escape(filename)}</div>
                <div class="nexus-doc-meta">{html.escape(file_type)} · {count} indexed sections</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Remove", key=f"remove_{file_hash[:12]}", use_container_width=True):
            kb.remove_document(
                file_hash=file_hash,
                embedding_mode="gemini",
                api_key=api_key,
            )
            st.session_state["starter_questions"] = []
            st.rerun()


# ---------------------------------------------------------------------------
# Top bar and workspace shell
# ---------------------------------------------------------------------------

top_left, top_right = st.columns([7, 2], vertical_alignment="center")
with top_left:
    st.markdown(
        """
        <div class="nexus-brand">
          <div class="nexus-mark">✦</div>
          <div>
            <div class="nexus-brand-name">NEXUS</div>
            <div class="nexus-brand-sub">DOCUMENT INTELLIGENCE SYSTEM</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_right:
    theme_choice = st.selectbox(
        "Interface theme",
        options=["Dark", "Light"],
        index=0 if st.session_state["ui_theme"] == "dark" else 1,
        label_visibility="collapsed",
        key="theme_selector",
    )
    selected_theme = theme_choice.lower()
    if selected_theme != st.session_state["ui_theme"]:
        st.session_state["ui_theme"] = selected_theme
        st.rerun()


# Main workspace: compact control rail + conversational canvas.
left_rail, main_canvas = st.columns([1.05, 2.95], gap="large")


# ---------------------------------------------------------------------------
# Left rail: knowledge base and document operations
# ---------------------------------------------------------------------------

with left_rail:
    st.markdown(
        """
        <div class="nexus-panel">
          <div class="nexus-panel-heading">
            <span>Knowledge core</span>
            <span style="color:#42D9F5;font-size:15px;">◈</span>
          </div>
          <div class="nexus-kicker">Your private retrieval workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    stat_a, stat_b = st.columns(2, gap="small")
    with stat_a:
        st.markdown(
            f'<div class="nexus-stat"><div class="nexus-stat-value">{kb_stats["doc_count"]}</div><div class="nexus-stat-label">Documents</div></div>',
            unsafe_allow_html=True,
        )
    with stat_b:
        st.markdown(
            f'<div class="nexus-stat"><div class="nexus-stat-value">{kb_stats["chunk_count"]}</div><div class="nexus-stat-label">Sections</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="nexus-panel-heading">＋ &nbsp; Add knowledge</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop files or browse",
        type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, MD and CSV (depending on your configuration).",
        label_visibility="visible",
    )
    if uploaded_files and st.button(
        "✦  Process & index documents",
        type="primary",
        use_container_width=True,
        disabled=not bool(api_key),
    ):
        progress = st.progress(0, text="Preparing document pipeline…")
        succeeded = 0
        for index, uploaded_file in enumerate(uploaded_files):
            try:
                raw_bytes = uploaded_file.getvalue()
                chunks, document_metadata = process_uploaded_file(
                    file_bytes=raw_bytes,
                    filename=uploaded_file.name,
                    chunk_size=900,
                    chunk_overlap=180,
                )
                result = kb.add_document(
                    chunks=chunks,
                    doc_meta=document_metadata,
                    embedding_mode="gemini",
                    api_key=api_key,
                )
                if result == "duplicate":
                    st.info(f"Already indexed: {uploaded_file.name}")
                else:
                    succeeded += 1
                    st.success(f"Indexed: {uploaded_file.name}")
            except Exception as exc:
                st.error(f"Could not process {uploaded_file.name}: {exc}")
            progress.progress((index + 1) / len(uploaded_files), text=f"Processed {index + 1} of {len(uploaded_files)}")
        st.session_state["starter_questions"] = []
        st.toast(f"Knowledge base updated · {succeeded} new document(s)", icon="✦")
        st.rerun()

    st.markdown('<div class="nexus-divider"></div>', unsafe_allow_html=True)
    doc_header_left, doc_header_right = st.columns([3, 1])
    with doc_header_left:
        st.markdown('<div class="nexus-panel-heading">Indexed library</div>', unsafe_allow_html=True)
    with doc_header_right:
        st.caption(str(len(kb.documents)))
    _render_document_list()

    st.markdown('<div class="nexus-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="nexus-panel-heading">Workspace controls</div>', unsafe_allow_html=True)

    if chat_history:
        st.download_button(
            "↓  Export conversation",
            data=_export_chat_markdown(chat_history),
            file_name="nexus_document_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button("Clear conversation", use_container_width=True, disabled=not bool(chat_history)):
        st.session_state["chat_history"] = []
        _save_chat_history([])
        st.session_state["starter_questions"] = []
        st.rerun()

    if st.button("Clear entire knowledge base", use_container_width=True, disabled=not bool(kb.documents)):
        kb.clear()
        st.session_state["chat_history"] = []
        _save_chat_history([])
        st.session_state["starter_questions"] = []
        st.rerun()

    st.markdown(
        """
        <div style="margin-top:18px;">
          <span class="nexus-status"><span class="nexus-dot"></span> SYSTEM READY</span>
        </div>
        <div class="nexus-footer">NEXUS AI · PRIVATE WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main canvas: hero, suggestions, conversation, input
# ---------------------------------------------------------------------------

with main_canvas:
    st.markdown(
        """
        <div style="padding:5px 0 20px;">
          <div class="nexus-eyebrow">✦ &nbsp; Gemini-powered intelligence</div>
          <div class="nexus-title">Your knowledge.<br/>Amplified.</div>
          <div class="nexus-subtitle">
            Ask complex questions across your documents. Retrieve relevant evidence,
            synthesize insights, and trace every answer back to its source.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    status_col, model_col = st.columns([1, 1], vertical_alignment="center")
    with status_col:
        if api_key:
            st.markdown(
                '<span class="nexus-status"><span class="nexus-dot"></span> GEMINI CONNECTION CONFIGURED</span>',
                unsafe_allow_html=True,
            )
        else:
            st.error("GEMINI_API_KEY is missing. Configure it in your environment or Streamlit secrets.")
    with model_col:
        st.markdown(
            f'<div style="text-align:right;color:var(--nexus-muted);font-size:10px;letter-spacing:.1em;">MODEL &nbsp; <b style="color:var(--nexus-text);">{html.escape(PRODUCTION_MODEL)}</b> &nbsp; · &nbsp; HYBRID RAG</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="nexus-divider"></div>', unsafe_allow_html=True)

    # Suggested questions appear only when the conversation is empty and
    # documents are available.
    if not chat_history and kb_stats["chunk_count"] > 0 and api_key:
        starters = st.session_state["starter_questions"]
        if not starters:
            st.markdown("**Explore your knowledge base**")
            st.caption("Generate contextual prompts from your indexed documents.")
            if st.button("✧  Generate suggested questions", type="primary"):
                with st.spinner("Analyzing your documents…"):
                    try:
                        starters = generate_starter_questions(api_key, kb)
                        st.session_state["starter_questions"] = starters or []
                    except Exception as exc:
                        st.error(f"Could not generate suggested questions: {exc}")
                st.rerun()
        if starters:
            st.markdown("**Suggested explorations**")
            question_columns = st.columns(2, gap="small")
            for index, question in enumerate(starters):
                with question_columns[index % 2]:
                    if st.button(
                        f"✦  {question}",
                        key=f"starter_question_{index}",
                        use_container_width=True,
                    ):
                        st.session_state["pending_question"] = question
                        st.rerun()

    if not chat_history:
        if kb_stats["chunk_count"] > 0:
            empty_title = "Your knowledge base is online"
            empty_copy = "Start a conversation to uncover patterns, compare information, and extract grounded answers."
        else:
            empty_title = "Initialize your knowledge space"
            empty_copy = "Upload your first documents from the left panel. NEXUS will index them for grounded AI conversations."

        st.markdown(
            f"""
            <div class="nexus-chat-empty">
              <div class="nexus-orb">✦</div>
              <div class="nexus-empty-title">{empty_title}</div>
              <div class="nexus-empty-copy">{empty_copy}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Restore existing conversation, including saved citation snapshots.
    for message in chat_history:
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(message.get("content", ""))
            if message.get("role") == "assistant" and message.get("citations"):
                _render_citations(message["citations"])

    # The chat input is disabled until both the API key and indexed context exist.
    user_input = st.chat_input(
        "Ask anything about your documents…",
        disabled=not (api_key and kb_stats["chunk_count"] > 0),
    )

    if st.session_state.get("pending_question"):
        user_input = st.session_state.pop("pending_question")

    if user_input:
        st.session_state["stop_requested"] = False
        st.session_state["is_processing"] = True
        chat_history.append({"role": "user", "content": user_input})
        _save_chat_history(chat_history)

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            try:
                with st.status("Searching your knowledge base…", expanded=False) as status:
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
                        label=f"Retrieved {len(trace.retrieved_chunks)} relevant sections",
                        state="complete",
                    )

                def _cancellable_stream():
                    for token in stream_rag_answer(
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
                        yield token

                answer_text = st.write_stream(_cancellable_stream())
                _render_citations(trace.retrieved_chunks)

                chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "citations": [
                            _citation_snapshot(item) for item in trace.retrieved_chunks
                        ],
                    }
                )
                _save_chat_history(chat_history)

            except Exception as exc:
                st.error(f"Unable to generate a response: {exc}")
            finally:
                st.session_state["is_processing"] = False

    st.markdown(
        '<div class="nexus-footer">GROUNDED GENERATION &nbsp;·&nbsp; HYBRID RETRIEVAL &nbsp;·&nbsp; SOURCE-AWARE ANSWERS</div>',
        unsafe_allow_html=True,
    )
