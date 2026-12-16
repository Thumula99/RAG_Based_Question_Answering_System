"""Gemini-powered RAG orchestration: query rewriting, hybrid retrieval, and streaming."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Generator

from google import genai
from google.genai import types

from src.config import DEFAULT_REWRITE_MODEL, RESPONSE_STYLES
from src.vector_store import HybridKnowledgeBase, RetrievedChunk


@dataclass
class PipelineTrace:
    """Telemetry and transparency data for the RAG Inspector."""

    original_query: str
    search_queries: list[str]
    retrieval_ms: float
    generation_ms: float = 0.0
    model_used: str = ""
    retrieval_mode: str = "hybrid"
    embedding_mode: str = "gemini"
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    context_prompt: str = ""


def verify_gemini_key(api_key: str) -> tuple[bool, str]:
    """Verify a Gemini API key by listing available models."""
    if not api_key or not api_key.strip():
        return False, "Please enter a Gemini API key."
    try:
        client = genai.Client(api_key=api_key.strip())
        models = list(client.models.list())
        return True, f"Connected ({len(models)} models accessible)"
    except Exception as exc:
        return False, f"Invalid or unreachable key: {exc}"


def _format_history(chat_history: list[dict[str, str]], max_turns: int = 4) -> str:
    """Format recent conversation turns for query rewriting and chat context."""
    recent = chat_history[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"][:500]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def expand_and_rewrite_query(
    client: genai.Client,
    query: str,
    chat_history: list[dict[str, str]],
    model: str = DEFAULT_REWRITE_MODEL,
) -> list[str]:
    """Rewrite a follow-up query into standalone search queries for higher recall."""
    history_text = _format_history(chat_history, max_turns=3)
    prompt = (
        "You are a search query optimizer for a document retrieval system.\n"
        "Given the user's question and optional recent conversation, produce 2 concise, "
        "self-contained search queries that capture the core intent and key terms.\n"
        "Return ONLY a JSON array of 2 strings, nothing else.\n\n"
        f"Recent conversation:\n{history_text or 'None'}\n\n"
        f"User question: {query}"
    )
    try:
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        raw = (resp.text or "").strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            queries = [str(q).strip() for q in parsed if str(q).strip()]
            if queries:
                if query not in queries:
                    queries.insert(0, query)
                return queries[:3]
    except Exception:
        pass
    return [query]


def build_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered citation headers."""
    blocks = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"[{idx}] Source: {c.source} | Page/Section: {c.page}\n"
            f"{c.content}"
        )
    return "\n\n---\n\n".join(blocks)


def retrieve_context(
    kb: HybridKnowledgeBase,
    query: str,
    api_key: str,
    chat_history: list[dict[str, str]],
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    alpha: float = 0.6,
    use_query_rewrite: bool = True,
    rewrite_model: str = DEFAULT_REWRITE_MODEL,
) -> PipelineTrace:
    """Execute query rewriting (optional) + hybrid retrieval + deduplication."""
    t0 = time.perf_counter()
    search_queries = [query]

    if use_query_rewrite and api_key:
        client = genai.Client(api_key=api_key)
        search_queries = expand_and_rewrite_query(
            client=client,
            query=query,
            chat_history=chat_history,
            model=rewrite_model,
        )

    merged: dict[str, RetrievedChunk] = {}
    for sq in search_queries:
        hits = kb.search(
            query=sq,
            top_k=top_k,
            mode=retrieval_mode,
            alpha=alpha,
            api_key=api_key,
        )
        for hit in hits:
            cid = hit.chunk.chunk_id
            if cid not in merged or hit.rrf_score > merged[cid].rrf_score:
                merged[cid] = hit

    ranked = sorted(merged.values(), key=lambda x: x.rrf_score, reverse=True)[:top_k]
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
    context_block = build_context_block(ranked)

    return PipelineTrace(
        original_query=query,
        search_queries=search_queries,
        retrieval_ms=retrieval_ms,
        retrieval_mode=retrieval_mode,
        embedding_mode=kb.embedding_mode,
        retrieved_chunks=ranked,
        context_prompt=context_block,
    )


def stream_rag_answer(
    api_key: str,
    model: str,
    query: str,
    trace: PipelineTrace,
    chat_history: list[dict[str, str]],
    response_style: str = "Balanced & Cited",
    strict_grounding: bool = True,
    temperature: float = 0.2,
) -> Generator[str, None, None]:
    """Stream a grounded answer from Gemini based on retrieved context."""
    client = genai.Client(api_key=api_key)
    style_instruction = RESPONSE_STYLES.get(
        response_style, RESPONSE_STYLES["Balanced & Cited"]
    )
    grounding_rule = (
        "STRICT GROUNDING: Answer ONLY using the provided Context Sources. "
        "If the context does not contain enough information to answer, clearly state "
        "what is missing and do NOT invent facts."
        if strict_grounding
        else "Use the provided Context Sources as your primary authority and cite them as [1], [2]. "
        "If you add general background knowledge, clearly distinguish it from the document facts."
    )

    system_instruction = (
        f"You are an expert AI document assistant.\n"
        f"{style_instruction}\n"
        f"{grounding_rule}\n"
        "Always reference sources using bracketed numbers like [1], [2] matching the Context Sources."
    )

    history_text = _format_history(chat_history, max_turns=4)
    user_prompt = (
        f"Conversation History:\n{history_text or 'None'}\n\n"
        f"Context Sources:\n{trace.context_prompt or 'No matching context found.'}\n\n"
        f"Question:\n{query}"
    )

    t0 = time.perf_counter()
    trace.model_used = model
    stream = client.models.generate_content_stream(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text

    trace.generation_ms = round((time.perf_counter() - t0) * 1000, 1)


def generate_starter_questions(
    api_key: str,
    kb: HybridKnowledgeBase,
    model: str = DEFAULT_REWRITE_MODEL,
) -> list[str]:
    """Generate 3 insightful starter questions from the indexed knowledge base."""
    if not kb.chunks or not api_key:
        return []
    sample_text = "\n\n".join(c.content[:400] for c in kb.chunks[:4])
    prompt = (
        "Based on the following document excerpts, suggest 3 concise, interesting questions "
        "a user could ask. Return ONLY a JSON array of 3 strings.\n\n"
        f"{sample_text}"
    )
    try:
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.4),
        )
        raw = (resp.text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(q).strip() for q in parsed[:3] if str(q).strip()]
    except Exception:
        pass
    return []

