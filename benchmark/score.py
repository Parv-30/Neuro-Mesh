"""Score benchmark results (SPEC section 11).

    python benchmark/score.py              # incident report table, floor tuned on the tune split
    python benchmark/score.py --retrieval  # retrieval hit rate in the top 3, tunes the similarity floor

Confidence floor: the floor that maximises (accuracy - confident-wrong
rate) on the TUNE split of the llm_rag results is applied to every mode on
the TEST split. Test cases never influence the floor.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "services/incident_detective"))

FLOORS = [round(0.05 * i, 2) for i in range(0, 20)]
# Gemini free tier: no charge. Set PRICE_IN / PRICE_OUT (USD per 1M tokens) to see paid-tier cost.
import os  # noqa: E402

PRICE_IN = float(os.environ.get("PRICE_IN", "0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0"))


def load(mode: str) -> list[dict]:
    p = HERE / "results" / f"{mode}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def apply_floor(row: dict, floor: float) -> str:
    if row["root_cause"] != "unknown" and row["confidence"] < floor:
        return "unknown"
    return row["root_cause"]


def metrics(rows: list[dict], floor: float) -> dict:
    n = len(rows)
    final = [apply_floor(r, floor) for r in rows]
    right = sum(f == r["expected"] for f, r in zip(final, rows))
    confident_wrong = sum(f != r["expected"] and f != "unknown" for f, r in zip(final, rows))
    unknown = sum(f == "unknown" for f in final)
    tokens_in = sum(r.get("prompt_tokens", 0) for r in rows)
    tokens_out = sum(r.get("completion_tokens", 0) for r in rows)
    return {
        "n": n,
        "accuracy": right / n if n else 0,
        "confident_wrong": confident_wrong / n if n else 0,
        "unknown_rate": unknown / n if n else 0,
        "errors": sum(bool(r.get("error")) for r in rows),
        "median_s": statistics.median(r["seconds"] for r in rows) if rows else 0,
        "tokens_per_case": (tokens_in + tokens_out) / n if n else 0,
        "cost_usd": (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6,
    }


def tune_floor(rows: list[dict]) -> float:
    if not rows:
        from report import CONFIDENCE_FLOOR

        return CONFIDENCE_FLOOR
    best = max(FLOORS, key=lambda f: (round(metrics(rows, f)["accuracy"] - metrics(rows, f)["confident_wrong"], 6), f))
    return best


def report_table() -> None:
    tune_rows = [r for r in load("llm_rag") if r["split"] == "tune"]
    floor = tune_floor(tune_rows)
    print(f"confidence floor {floor} (tuned on {len(tune_rows)} tune-split llm_rag cases)\n")
    print(f"{'mode':<9} {'n':>3} {'accuracy':>9} {'conf.wrong':>11} {'unknown':>8} {'errors':>7} "
          f"{'median s':>9} {'tokens/case':>12} {'cost $':>7}")
    per_case = {}
    for mode in ("rules", "llm", "llm_rag"):
        rows = [r for r in load(mode) if r["split"] == "test"]
        if not rows:
            continue
        m = metrics(rows, floor)
        print(f"{mode:<9} {m['n']:>3} {m['accuracy']:>9.0%} {m['confident_wrong']:>11.0%} {m['unknown_rate']:>8.0%} "
              f"{m['errors']:>7} {m['median_s']:>9.1f} {m['tokens_per_case']:>12.0f} {m['cost_usd']:>7.2f}")
        for r in rows:
            per_case.setdefault(r["id"], {"expected": r["expected"]})[mode] = apply_floor(r, floor)
    print("\nper case (test split):")
    for cid, d in per_case.items():
        marks = "  ".join(f"{m}={d.get(m, '-'):<15}" + ("" if d.get(m) == d["expected"] else "*")
                          for m in ("rules", "llm", "llm_rag") if m in d)
        print(f"  {cid:<42} expected {d['expected']:<15} {marks}")


def retrieval() -> None:
    import rag

    queries = yaml.safe_load((HERE / "retrieval_queries.yaml").read_text())["queries"]
    idx = rag.InMemoryIndex(rag.Embedder(), min_similarity=-1.0)
    idx.add(rag.load_corpus())
    raw = [(q, idx.search(q["q"], 5)) for q in queries]
    pos = [(q, h) for q, h in raw if q["relevant"]]
    neg = [(q, h) for q, h in raw if not q["relevant"]]
    print(f"{'floor':>6} {'hit@3':>7} {'empty on off-topic':>19}")
    rows = []
    for floor in [round(0.05 * i, 2) for i in range(0, 14)]:
        hits = sum(any(any(h["id"].startswith(p) for p in q["relevant"]) for h in hs[:3] if h["score"] >= floor)
                   for q, hs in pos)
        empty = sum(not [h for h in hs[:3] if h["score"] >= floor] for q, hs in neg)
        rows.append((floor, hits / len(pos), empty / len(neg)))
        print(f"{floor:>6} {hits / len(pos):>7.0%} {empty / len(neg):>19.0%}")
    best_hit = max(r[1] for r in rows)
    # highest floor that keeps hit@3 at its best and silences every off-topic query
    ok = [r for r in rows if r[1] >= best_hit and r[2] == 1.0]
    print(f"\nrecommended floor: {ok[-1][0] if ok else 'none meets both'} (hit@3 {best_hit:.0%}); "
          f"current rag.MIN_SIMILARITY = {rag.MIN_SIMILARITY}")
    misses = [q["q"] for q, hs in pos if not any(any(h["id"].startswith(p) for p in q["relevant"]) for h in hs[:3])]
    if misses:
        print("misses:", *misses, sep="\n  ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    args = ap.parse_args()
    retrieval() if args.retrieval else report_table()
