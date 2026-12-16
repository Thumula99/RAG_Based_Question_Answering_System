"""Persistent Hybrid Knowledge Base (FAISS Dense + BM25 Sparse + RRF Fusion)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from google import genai
from rank_bm25 import BM25Okapi

from src.config import GEMINI_EMBEDDING_MODELS, WORKSPACES_DIR
from src.document_processor import DocumentChunk


def _tokenize(text: str) -> list[str]:
    """Simple, fast alphanumeric tokenizer for BM25 and local hashing."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array for cosine similarity via inner product."""
    if vectors.size == 0:
        return vectors.astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype("float32")


class LocalFreeEmbedder:
    """100% free, offline deterministic feature-hashing embedder (zero API cost)."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.mode_id = f"local:{dim}"

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokenize(text)
        if not tokens:
            return vec

        # Word unigrams + bigrams + character 4-grams for semantic-lexical robustness
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    features.append((f"c:{tok[i:i+4]}", 0.35))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 0.7))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._embed_one(t) for t in texts])
        return _normalize_rows(mat)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


class GeminiEmbedder:
    """Google Gemini free-tier embeddings via google-genai SDK."""

    def __init__(self, api_key: str, model: str = GEMINI_EMBEDDING_MODELS[0]) -> None:
        if not api_key:
            raise ValueError("A Gemini API key is required for Gemini Embeddings.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.mode_id = f"gemini:{model}"

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for candidate_model in [self.model] + [
            m for m in GEMINI_EMBEDDING_MODELS if m != self.model
        ]:
            try:
                resp = self.client.models.embed_content(
                    model=candidate_model,
                    contents=batch,
                )
                self.model = candidate_model
                return [emb.values for emb in resp.embeddings]
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Gemini embedding failed: {last_err}")

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            all_vecs.extend(self._embed_batch(batch))
        return _normalize_rows(np.array(all_vecs, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], batch_size=1)


@dataclass
class RetrievedChunk:
    """Search result with per-retriever scores and Reciprocal Rank Fusion score."""

    chunk: DocumentChunk
    rrf_score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None


class HybridKnowledgeBase:
    """Manages persistent FAISS + BM25 indexes for a named workspace."""

    def __init__(self, workspace_name: str = "default") -> None:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", workspace_name.strip()) or "default"
        self.workspace_name = safe_name
        self.dir = WORKSPACES_DIR / safe_name
        self.dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.dir / "manifest.json"
        self.chunks_path = self.dir / "chunks.json"
        self.faiss_path = self.dir / "faiss.index"

        self.chunks: list[DocumentChunk] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self.embedding_mode: str = "gemini"
        self.embedding_dim: int = 0
        self.faiss_index: faiss.IndexFlatIP | None = None
        self.bm25: BM25Okapi | None = None

        self._load()

    def _rebuild_bm25(self) -> None:
        if not self.chunks:
            self.bm25 = None
            return
        corpus = [_tokenize(c.content) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)

    def _save(self) -> None:
        manifest = {
            "workspace": self.workspace_name,
            "embedding_mode": self.embedding_mode,
            "embedding_dim": self.embedding_dim,
            "documents": self.documents,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.chunks_path.write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8"
        )
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(self.faiss_path))
        elif self.faiss_path.exists():
            self.faiss_path.unlink()

    def _load(self) -> None:
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.documents = manifest.get("documents", {})
            self.embedding_mode = manifest.get("embedding_mode", "gemini")
            self.embedding_dim = manifest.get("embedding_dim", 0)

        if self.chunks_path.exists():
            raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self.chunks = [DocumentChunk.from_dict(c) for c in raw_chunks]

        if self.faiss_path.exists() and self.chunks:
            self.faiss_index = faiss.read_index(str(self.faiss_path))

        self._rebuild_bm25()

    def _get_embedder(
        self, embedding_mode: str, api_key: str = ""
    ) -> GeminiEmbedder | LocalFreeEmbedder:
        if embedding_mode == "gemini":
            return GeminiEmbedder(api_key=api_key)
        return LocalFreeEmbedder()

    def has_document(self, file_hash: str) -> bool:
        return file_hash in self.documents

    def add_document(
        self,
        chunks: list[DocumentChunk],
        doc_meta: dict[str, Any],
        embedding_mode: str,
        api_key: str = "",
    ) -> str:
        """Add chunks to the workspace, re-indexing if embedding mode changed."""
        file_hash = doc_meta["file_hash"]
        if file_hash in self.documents:
            return "duplicate"

        embedder = self._get_embedder(embedding_mode, api_key=api_key)
        new_vectors = embedder.embed_texts([c.content for c in chunks])
        new_dim = int(new_vectors.shape[1])

        # If embedding mode or vector dimension changed, re-embed existing chunks cleanly
        mode_changed = (
            self.chunks
            and (self.embedding_mode != embedding_mode or self.embedding_dim != new_dim)
        )
        if mode_changed:
            existing_vectors = embedder.embed_texts([c.content for c in self.chunks])
            self.faiss_index = faiss.IndexFlatIP(new_dim)
            self.faiss_index.add(existing_vectors)

        if self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatIP(new_dim)

        self.faiss_index.add(new_vectors)
        self.chunks.extend(chunks)
        self.documents[file_hash] = doc_meta
        self.embedding_mode = embedding_mode
        self.embedding_dim = new_dim
        self._rebuild_bm25()
        self._save()
        return "added"

    def remove_document(
        self, file_hash: str, embedding_mode: str, api_key: str = ""
    ) -> None:
        """Remove a document and rebuild indexes for the remaining chunks."""
        if file_hash not in self.documents:
            return
        self.documents.pop(file_hash, None)
        self.chunks = [c for c in self.chunks if c.file_hash != file_hash]
        self.faiss_index = None
        if self.chunks:
            embedder = self._get_embedder(embedding_mode, api_key=api_key)
            vecs = embedder.embed_texts([c.content for c in self.chunks])
            self.embedding_dim = int(vecs.shape[1])
            self.embedding_mode = embedding_mode
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
            self.faiss_index.add(vecs)
        else:
            self.embedding_dim = 0
        self._rebuild_bm25()
        self._save()

    def clear(self) -> None:
        self.chunks = []
        self.documents = {}
        self.faiss_index = None
        self.bm25 = None
        self.embedding_dim = 0
        self._save()

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        api_key: str = "",
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Run Dense, Sparse BM25, or Hybrid RRF retrieval."""
        if not self.chunks:
            return []

        candidate_k = min(len(self.chunks), max(top_k * 3, 12))
        dense_ranks: dict[int, tuple[int, float]] = {}
        sparse_ranks: dict[int, tuple[int, float]] = {}

        # 1. Dense Semantic Search (FAISS)
        if mode in {"hybrid", "dense"} and self.faiss_index is not None:
            active_mode = self.embedding_mode
            if active_mode == "gemini" and not api_key:
                # Graceful fallback to sparse if key is missing during retrieval
                if mode == "dense":
                    raise ValueError(
                        "Gemini API key is required for semantic search on a Gemini-indexed workspace."
                    )
            else:
                embedder = self._get_embedder(active_mode, api_key=api_key)
                q_vec = embedder.embed_query(query)
                if q_vec.shape[1] == self.faiss_index.d:
                    scores, indices = self.faiss_index.search(q_vec, candidate_k)
                    for rank, (idx, score) in enumerate(
                        zip(indices[0], scores[0]), start=1
                    ):
                        if idx >= 0:
                            dense_ranks[int(idx)] = (rank, float(score))

        # 2. Sparse Lexical Search (BM25)
        if mode in {"hybrid", "sparse"} and self.bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                bm25_scores = self.bm25.get_scores(q_tokens)
                top_indices = np.argsort(bm25_scores)[::-1][:candidate_k]
                for rank, idx in enumerate(top_indices, start=1):
                    score = float(bm25_scores[idx])
                    if score > 0 or mode == "sparse":
                        sparse_ranks[int(idx)] = (rank, score)

        # 3. Reciprocal Rank Fusion (RRF)
        all_indices = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        if not all_indices:
            return []

        results: list[RetrievedChunk] = []
        for idx in all_indices:
            d_rank, d_score = dense_ranks.get(idx, (None, 0.0))
            s_rank, s_score = sparse_ranks.get(idx, (None, 0.0))

            if mode == "dense":
                rrf = d_score
            elif mode == "sparse":
                rrf = s_score
            else:
                dense_part = alpha * (1.0 / (rrf_k + d_rank)) if d_rank else 0.0
                sparse_part = (1.0 - alpha) * (1.0 / (rrf_k + s_rank)) if s_rank else 0.0
                rrf = dense_part + sparse_part

            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rrf_score=rrf,
                    dense_score=d_score,
                    sparse_score=s_score,
                    dense_rank=d_rank,
                    sparse_rank=s_rank,
                )
            )

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]

    def stats(self) -> dict[str, Any]:
        total_chars = sum(c.char_count for c in self.chunks)
        total_tokens = sum(c.token_est for c in self.chunks)
        return {
            "workspace": self.workspace_name,
            "doc_count": len(self.documents),
            "chunk_count": len(self.chunks),
            "total_chars": total_chars,
            "total_tokens_est": total_tokens,
            "avg_chunk_chars": round(total_chars / len(self.chunks), 1)
            if self.chunks
            else 0,
            "embedding_mode": self.embedding_mode,
            "embedding_dim": self.embedding_dim,
        }


def list_workspaces() -> list[str]:
    """Return sorted list of existing workspace names."""
    WORKSPACES_DIR.mkdir(parents=True, exist_ok=True)
    names = [p.name for p in WORKSPACES_DIR.iterdir() if p.is_dir()]
    if "default" not in names:
        names.insert(0, "default")
    return sorted(set(names))


def delete_workspace(workspace_name: str) -> None:
    """Delete a workspace directory from disk."""
    import shutil

    target = WORKSPACES_DIR / workspace_name
    if target.exists() and target.is_dir():
        shutil.rmtree(target)

