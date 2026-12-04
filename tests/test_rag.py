"""RAG: chunking, corpus rules, thresholded search. A bag-of-words stand-in
replaces the real embedding model so these run offline in milliseconds."""
import math
from pathlib import Path

import rag

VOCAB = ["memory", "leak", "dependency", "latency", "timeout", "config", "change", "flood", "messages",
         "crash", "silent", "collusion"]


class BagOfWords:
    def encode(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            v = [float(low.count(w)) for w in VOCAB]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def test_one_chunk_per_section_with_stable_ids():
    md = "# Memory leak\n\nintro text\n\n## Symptoms\nmemory climbs\n\n## Response\nrestart\n"
    chunks = rag.chunk_markdown(md, "02_memory_leak", "runbook")
    assert [c.id for c in chunks] == ["kb-02_memory_leak", "kb-02_memory_leak-symptoms", "kb-02_memory_leak-response"]
    assert chunks[1].title == "Memory leak / Symptoms" and "memory climbs" in chunks[1].chunk


def test_corpus_has_10_to_15_runbooks_plus_past_incidents():
    runbooks = list(rag.RUNBOOK_DIR.glob("*.md"))
    assert 10 <= len(runbooks) <= 15
    kinds = {c.source_type for c in rag.load_corpus()}
    assert kinds == {"runbook", "past_incident"}


def test_benchmark_material_is_never_in_the_corpus():
    bench = Path(rag.HERE).parents[1] / "benchmark"
    corpus = " ".join(c.chunk for c in rag.load_corpus())
    assert "scenarios.yaml" not in corpus
    assert not any(p.suffix == ".yaml" for p in rag.RUNBOOK_DIR.iterdir())
    assert bench.name not in {p.parent.name for p in rag.RUNBOOK_DIR.iterdir()}


def test_search_ranks_by_similarity_and_respects_threshold():
    idx = rag.InMemoryIndex(BagOfWords(), min_similarity=0.5)
    idx.add([rag.Chunk("kb-a", "runbook", "Leak", "memory leak memory"),
             rag.Chunk("kb-b", "runbook", "Dep", "dependency latency timeout")])
    hits = idx.search("memory leak", 3)
    assert [h["id"] for h in hits] == ["kb-a"]
    assert idx.search("nothing relevant at all", 3) == []


def test_k_is_clamped():
    idx = rag.InMemoryIndex(BagOfWords(), min_similarity=0.0)
    idx.add([rag.Chunk(f"kb-{i}", "runbook", "t", "memory") for i in range(10)])
    assert len(idx.search("memory", 50)) == 5


def test_finished_reports_become_past_incidents():
    c = rag.incident_report_chunk("inc-1", ["agent-worker-0"], {"root_cause": "memory_leak", "summary": "s"})
    assert c.id == "kb-inc-1" and c.source_type == "past_incident" and "memory_leak" in c.chunk
