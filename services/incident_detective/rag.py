"""Knowledge base for search_knowledge (SPEC section 9).

- Sources: runbooks/*.md (one chunk per "## " section) and past incident
  reports (past_incidents/*.md, plus reports this service writes).
  Benchmark cases and their reports are never indexed.
- Embeddings: sentence-transformers all-MiniLM-L6-v2, 384 dimensions,
  normalised, so cosine similarity is a dot product.
- Search returns nothing below MIN_SIMILARITY (tuned on
  benchmark/retrieval_queries.yaml -- see benchmark/README.md).

Two stores with the same maths: InMemoryIndex (tests, offline benchmark)
and the pgvector `documents` table (the running service, see main.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
MIN_SIMILARITY = 0.40  # tuned: benchmark/score.py --retrieval (31/31 hit@3, 5/5 off-topic empty)
HERE = Path(__file__).resolve().parent
RUNBOOK_DIR = HERE / "runbooks"
PAST_INCIDENT_DIR = HERE / "past_incidents"


@dataclass
class Chunk:
    id: str
    source_type: str  # runbook | past_incident
    title: str
    chunk: str


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_markdown(text: str, doc_id: str, source_type: str) -> list[Chunk]:
    """One chunk per '## ' section, titled '<doc title> / <section>'. Text
    before the first section (besides the '# ' title) is its own chunk."""
    lines = text.strip().splitlines()
    doc_title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("# ") else doc_id
    body = lines[1:] if lines and lines[0].startswith("# ") else lines
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in body:
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)
    chunks = []
    for name, content in sections:
        txt = "\n".join(content).strip()
        if not txt:
            continue
        title = f"{doc_title} / {name}" if name else doc_title
        cid = f"kb-{doc_id}" + (f"-{_slug(name)}" if name else "")
        chunks.append(Chunk(cid, source_type, title, f"{title}\n{txt}"))
    return chunks


def load_corpus(runbook_dir: Path = RUNBOOK_DIR, past_dir: Path = PAST_INCIDENT_DIR) -> list[Chunk]:
    out = []
    for path in sorted(runbook_dir.glob("*.md")):
        out += chunk_markdown(path.read_text(encoding="utf-8"), path.stem, "runbook")
    for path in sorted(past_dir.glob("*.md")):
        out += chunk_markdown(path.read_text(encoding="utf-8"), path.stem, "past_incident")
    return out


def incident_report_chunk(incident_id: str, agent_ids: list[str], report: dict) -> Chunk:
    """A finished report, indexed as a past incident for future searches."""
    text = (f"Past incident {incident_id} ({report['root_cause']}) on {', '.join(agent_ids)}: "
            f"{report['summary']}")
    return Chunk(f"kb-{incident_id}", "past_incident", f"Past incident {incident_id}: {report['root_cause']}", text)


class Embedder:
    """Lazy wrapper so importing rag.py never loads the model."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]


class InMemoryIndex:
    def __init__(self, embedder, min_similarity: float = MIN_SIMILARITY):
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.vectors += self.embedder.encode([c.chunk for c in chunks])
        self.chunks += chunks

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self.chunks:
            return []
        q = self.embedder.encode([query])[0]
        scored = sorted(
            ((sum(a * b for a, b in zip(q, v)), c) for v, c in zip(self.vectors, self.chunks)),
            key=lambda x: -x[0],
        )
        return [
            {"id": c.id, "title": c.title, "chunk": c.chunk, "source_type": c.source_type, "score": s}
            for s, c in scored[: max(1, min(int(k), 5))]
            if s >= self.min_similarity
        ]
