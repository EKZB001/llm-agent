"""Local RAG indexing and retrieval module using FastEmbed.

Splits project Markdown/text documents into section-aware fragments preserving
source filenames, computes L2-normalized embeddings locally with FastEmbed
(cached in `.cache/fastembed`), persists a reproducible index under
`data/rag_index/`, and exposes deterministic semantic search.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "docs"
INDEX_DIR = PROJECT_ROOT / "data" / "rag_index"
CACHE_DIR = PROJECT_ROOT / ".cache" / "fastembed"

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

# Keep chunks compact (~60-100 tokens) to fit cleanly within 128-token MiniLM limits
DEFAULT_MAX_CHARS = 420
DEFAULT_OVERLAP_CHARS = 80


@dataclass(frozen=True)
class DocumentChunk:
    """Single searchable fragment with strict source provenance."""

    chunk_id: str
    source: str
    section: str
    chunk_index: int
    text: str


_EMBEDDER_CACHE: Dict[str, TextEmbedding] = {}


def get_embedder(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_dir: Path = CACHE_DIR,
    local_files_only: bool = False,
) -> TextEmbedding:
    """Return a cached TextEmbedding instance using project-local cache directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = f"{model_name}::{cache_dir}::{local_files_only}"
    if cache_key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[cache_key] = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir),
            local_files_only=local_files_only,
        )
    return _EMBEDDER_CACHE[cache_key]


def _split_long_block(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Split a long section into overlapping line/sentence fragments."""
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    fragments: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunk_str = "\n".join(current).strip()
            if chunk_str:
                fragments.append(chunk_str)
            # Keep trailing overlap line(s) if short enough
            overlap: List[str] = []
            overlap_len = 0
            for prev_line in reversed(current):
                if overlap_len + len(prev_line) <= overlap_chars:
                    overlap.insert(0, prev_line)
                    overlap_len += len(prev_line) + 1
                else:
                    break
            current = overlap + [line]
            current_len = sum(len(x) + 1 for x in current)
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunk_str = "\n".join(current).strip()
        if chunk_str:
            fragments.append(chunk_str)

    return fragments


def split_markdown_document(
    source_name: str,
    content: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> List[DocumentChunk]:
    """Split a Markdown document into section-aware fragments preserving source name."""
    doc_title = source_name
    sections: List[tuple[str, str]] = []
    current_heading = "Wprowadzenie"
    buffer: List[str] = []

    for line in content.splitlines():
        h1 = re.match(r"^#\s+(.+)$", line)
        h23 = re.match(r"^#{2,3}\s+(.+)$", line)
        if h1:
            doc_title = h1.group(1).strip()
            continue
        if h23:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_heading, body))
                buffer = []
            current_heading = h23.group(1).strip()
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))

    chunks: List[DocumentChunk] = []
    idx = 0
    for sec_title, sec_body in sections:
        header_prefix = f"[{doc_title} | {sec_title}]\n"
        budget = max(160, max_chars - len(header_prefix))
        for part in _split_long_block(sec_body, max_chars=budget, overlap_chars=overlap_chars):
            full_text = f"{header_prefix}{part}".strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_name}#chunk-{idx}",
                    source=source_name,
                    section=sec_title,
                    chunk_index=idx,
                    text=full_text,
                )
            )
            idx += 1

    return chunks


def load_and_chunk_documents(
    docs_dir: Path = DOCS_DIR,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> List[DocumentChunk]:
    """Read all `.md` and `.txt` files from docs_dir deterministically and chunk them."""
    if not docs_dir.exists():
        return []

    files = sorted(
        [p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}],
        key=lambda p: p.name,
    )
    all_chunks: List[DocumentChunk] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        all_chunks.extend(
            split_markdown_document(
                source_name=file_path.name,
                content=content,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return all_chunks


def _compute_docs_fingerprint(docs_dir: Path, model_name: str, max_chars: int, overlap_chars: int) -> str:
    """Compute a deterministic SHA-256 fingerprint over all source documents and chunking config."""
    hasher = hashlib.sha256()
    hasher.update(f"{model_name}|{max_chars}|{overlap_chars}\n".encode("utf-8"))
    if docs_dir.exists():
        files = sorted(
            [p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}],
            key=lambda p: p.name,
        )
        for p in files:
            hasher.update(p.name.encode("utf-8"))
            hasher.update(p.read_bytes())
    return hasher.hexdigest()


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize embedding vectors row-wise for cosine similarity via dot product."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


def _polish_token_stems(text: str) -> set[str]:
    """Extract normalized stems (>=4 chars -> 5-char prefix) for lightweight lexical matching."""
    words = re.findall(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+", text.lower())
    stems: set[str] = set()
    for w in words:
        if len(w) >= 5:
            stems.add(w[:5])
        elif len(w) >= 3:
            stems.add(w)
    return stems


class LocalRAGIndex:
    """In-memory and disk-persisted vector index backed by FastEmbed."""

    def __init__(
        self,
        chunks: List[DocumentChunk],
        embeddings: np.ndarray,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path = CACHE_DIR,
        fingerprint: str = "",
        embedder: Optional[Any] = None,
    ) -> None:
        self.chunks = chunks
        self.embeddings = _normalize_rows(embeddings) if len(chunks) > 0 else np.zeros((0, 0), dtype=np.float32)
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint
        self._embedder = embedder

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = get_embedder(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._embedder

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        """Persist chunks, normalized embeddings, and manifest for reproducible reloads."""
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = index_dir / "chunks.json"
        emb_path = index_dir / "embeddings.npy"
        manifest_path = index_dir / "manifest.json"

        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False, indent=2)

        np.save(emb_path, self.embeddings)

        manifest = {
            "model_name": self.model_name,
            "chunk_count": len(self.chunks),
            "embedding_dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 and len(self.chunks) > 0 else 0,
            "sources": sorted({c.source for c in self.chunks}),
            "fingerprint": self.fingerprint,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        index_dir: Path = INDEX_DIR,
        cache_dir: Path = CACHE_DIR,
        embedder: Optional[Any] = None,
    ) -> "LocalRAGIndex":
        """Load a previously saved index from disk."""
        chunks_path = index_dir / "chunks.json"
        emb_path = index_dir / "embeddings.npy"
        manifest_path = index_dir / "manifest.json"

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        with open(chunks_path, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)

        chunks = [DocumentChunk(**item) for item in raw_chunks]
        embeddings = np.load(emb_path)
        return cls(
            chunks=chunks,
            embeddings=embeddings,
            model_name=manifest.get("model_name", DEFAULT_EMBEDDING_MODEL),
            cache_dir=cache_dir,
            fingerprint=manifest.get("fingerprint", ""),
            embedder=embedder,
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        exclude_chunk_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Embed query and return top-k fragments sorted by cosine similarity."""
        if not self.chunks or not query.strip():
            return []

        embedder = self._get_embedder()
        if hasattr(embedder, "query_embed"):
            q_vecs = list(embedder.query_embed([query]))
        else:
            q_vecs = list(embedder.embed([query]))

        q_vec = np.asarray(q_vecs[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        dense_scores = self.embeddings @ q_vec
        q_stems = _polish_token_stems(query)
        excluded = set(exclude_chunk_ids or [])

        scored: List[tuple[float, float, int]] = []
        for idx in range(len(self.chunks)):
            chunk = self.chunks[idx]
            if chunk.chunk_id in excluded:
                continue
            dense = float(dense_scores[idx])
            lexical_bonus = 0.0
            if q_stems:
                chunk_stems = _polish_token_stems(chunk.text)
                overlap = len(q_stems & chunk_stems) / len(q_stems)
                lexical_bonus = 0.25 * overlap
            combined = round(dense + lexical_bonus, 4)
            if combined < min_score:
                continue
            scored.append((combined, round(dense, 4), idx))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: List[Dict[str, Any]] = []
        for combined, dense, idx in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "section": chunk.section,
                    "chunk_index": chunk.chunk_index,
                    "score": combined,
                    "dense_score": dense,
                    "text": chunk.text,
                }
            )

        return results


def build_or_load_index(
    docs_dir: Path = DOCS_DIR,
    index_dir: Path = INDEX_DIR,
    cache_dir: Path = CACHE_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    force_rebuild: bool = False,
    embedder: Optional[Any] = None,
) -> LocalRAGIndex:
    """Load persisted RAG index if docs fingerprint matches; otherwise rebuild and save."""
    expected_fp = _compute_docs_fingerprint(docs_dir, model_name, max_chars, overlap_chars)
    manifest_path = index_dir / "manifest.json"
    chunks_path = index_dir / "chunks.json"
    emb_path = index_dir / "embeddings.npy"

    if not force_rebuild and manifest_path.exists() and chunks_path.exists() and emb_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("fingerprint") == expected_fp:
                return LocalRAGIndex.load(index_dir=index_dir, cache_dir=cache_dir, embedder=embedder)
        except Exception:
            pass

    chunks = load_and_chunk_documents(
        docs_dir=docs_dir,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise ValueError(f"Brak dokumentów do zaindeksowania w katalogu: {docs_dir}")

    emb_model = embedder or get_embedder(model_name=model_name, cache_dir=cache_dir)
    vectors = list(emb_model.embed([c.text for c in chunks]))
    emb_matrix = np.asarray(vectors, dtype=np.float32)

    index = LocalRAGIndex(
        chunks=chunks,
        embeddings=emb_matrix,
        model_name=model_name,
        cache_dir=cache_dir,
        fingerprint=expected_fp,
        embedder=emb_model,
    )
    index.save(index_dir=index_dir)
    return index


if __name__ == "__main__":
    idx = build_or_load_index(force_rebuild=True)
    print(f"Zbudowano indeks RAG: {len(idx.chunks)} fragmentów z {len({c.source for c in idx.chunks})} plików.")
    sample = idx.search("Ile białka potrzebuje osoba trenująca siłowo?", top_k=3)
    for hit in sample:
        print(f"  - [{hit['chunk_id']}] score={hit['score']}: {hit['text'][:90].replace(chr(10), ' ')}...")
