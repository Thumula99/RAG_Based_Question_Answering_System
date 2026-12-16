"""Application configuration, model presets, and storage paths."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WORKSPACES_DIR = DATA_DIR / "workspaces"
WORKSPACES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_WORKSPACE = "default"

SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md", ".csv"]

# Free-tier friendly Gemini models (Google AI Studio) - Gemini 3.5 default
GEMINI_MODELS = [
    {
        "id": "gemini-3.5-flash",
        "label": "Gemini 3.5 Flash (Recommended · Fast & Free Tier)",
        "description": "Latest Gemini 3.5 Flash — high speed, strong reasoning, free-tier friendly.",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite (Ultra Fast · High Quota)",
        "description": "Lightweight Gemini 3.5 model for ultra-low latency Q&A.",
    },
    {
        "id": "gemini-2.5-pro",
        "label": "Gemini 2.5 Pro (Deep Reasoning)",
        "description": "Best for complex synthesis and multi-document analysis.",
    },
    {
        "id": "gemini-2.5-flash",
        "label": "Gemini 2.5 Flash (Stable Fallback)",
        "description": "Reliable general-purpose Gemini 2.5 model.",
    },
]

DEFAULT_REWRITE_MODEL = "gemini-3.5-flash-lite"

GEMINI_EMBEDDING_MODELS = [
    "gemini-embedding-001",
    "text-embedding-004",
]

EMBEDDING_MODES = {
    "gemini": "Gemini Embeddings (Free Tier API)",
    "local": "Local Free Embeddings (Offline · Zero API Cost)",
}

RETRIEVAL_MODES = {
    "hybrid": "Hybrid (FAISS Semantic + BM25 Keyword · RRF)",
    "dense": "Semantic Only (FAISS Vector Search)",
    "sparse": "Keyword Only (BM25 Lexical Search)",
}

RESPONSE_STYLES = {
    "Balanced & Cited": (
        "Provide clear, well-structured answers with inline citations like [1], [2]. "
        "Be accurate, helpful, and concise."
    ),
    "Strict Researcher": (
        "Act as a rigorous academic researcher. Cite exact sources [1], [2] for every claim, "
        "highlight any gaps or ambiguities in the context, and avoid speculation."
    ),
    "Concise Executive": (
        "Provide crisp bullet-point summaries and direct answers first, followed by brief "
        "supporting citations [1], [2]. Minimize filler."
    ),
    "Tutor & Explainer": (
        "Explain concepts clearly step-by-step as an expert tutor, using analogies when helpful, "
        "while grounding all facts in the cited sources [1], [2]."
    ),
}


def get_env_api_key() -> str:
    """Return Gemini API key from Streamlit secrets or environment variables."""
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )

