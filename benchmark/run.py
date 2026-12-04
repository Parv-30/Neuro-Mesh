"""Incident Detective benchmark runner (SPEC section 11).

For every case in scenarios.yaml it runs the real simulator, builds the
frozen incident snapshot in the same shape the live services produce
(digital-twin windows, Bayesian trust, security-rule hits, changes), and
hands ONLY that snapshot to the investigator. The detective never sees
scenarios.yaml or simulator internals; each case starts from scratch.

Detection is out of scope here: every case opens with the mesh flagging
the given agent(s); the benchmark scores the explanation.

    python benchmark/run.py --mode rules|llm|llm_rag [--split test|tune|all] [--only ID] [--retry-errors]

Results go to benchmark/results/<mode>.jsonl, one line per case; reruns
skip cases already done, so a free-tier rate limit only costs a restart.
Reports are validated with a confidence floor of 0 here; score.py applies
(and tunes) the floor afterwards.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ["simulation/mesa_sim", "services/incident_detective", "services/trust_prediction", "libs/neurotrust_common"]:
    sys.path.insert(0, str(ROOT / p))

import bayesian  # noqa: E402
import incidents as inc  # noqa: E402
import rag  # noqa: E402
import rules_baseline  # noqa: E402
from report import validate  # noqa: E402
from tools import Toolset  # noqa: E402

_spec = importlib.util.spec_from_file_location("mesa_sim_model", ROOT / "simulation/mesa_sim/model.py")
_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sim)
_spec = importlib.util.spec_from_file_location("security_rules", ROOT / "services/security_monitoring/rules.py")
sec_rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sec_rules)

TICK_S = 5
WINDOW = 50  # cdt_service SHORT_TERM_WINDOW_SIZE
MISSED_BEATS_THRESHOLD = 3  # agent_registry
DEPENDENCY = ("agent-worker-1", "agent-worker-4")
T0 = datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp()
RESULTS = Path(__file__).resolve().parent / "results"


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def build_snapshot(case: dict, fault_tick: int, snap_after: int) -> tuple[dict, str]:
    random.seed(case["seed"])
    ft = case["fault_type"]
    agents = case["agents"]
    faulty = set(agents) if ft not in ("collusion", "generic_none") else set()
    model = _sim.NeuroTrustSimModel(
        faulty_agent_ids=faulty,
        fault_injection_delay_ticks=fault_tick,
        fault_type=ft if ft not in ("collusion", "generic_none") else "generic",
        fault_severity=case["severity"],
        colluding_agent_ids=set(agents) if ft == "collusion" else set(),
        collusion_delay_ticks=fault_tick,
        dependency_edges=[DEPENDENCY],
        scheduled_changes=[{**c, "tick": fault_tick + c["offset_ticks"]} for c in case["decoy_changes"]],
    )
    ids = [a.unique_id for a in model.schedule.agents]
    window = {a: [] for a in ids}
    mirror = {a.unique_id: {"role": a.role} for a in model.schedule.agents}
    ab = {a: [bayesian.ALPHA0, bayesian.BETA0] for a in ids}
    silent = {a: 0 for a in ids}
    sec_events = {a: [] for a in ids}
    comms_hist = {a: [] for a in ids}
    changes, missed_signals = [], []
    snap_tick = fault_tick + snap_after
    for tick in range(1, snap_tick + 1):
        model.step()
        now = T0 + tick * TICK_S
        now_dt = datetime.fromtimestamp(now, timezone.utc)
        for c in model.pending_changes:
            changes.append({**c, "ts": now})
        for a in model.schedule.agents:
            aid = a.unique_id
            ab[aid] = list(bayesian.decay(*ab[aid]))
            if not a.pending_send_heartbeat:
                silent[aid] += 1
                if silent[aid] > MISSED_BEATS_THRESHOLD:
                    ab[aid] = list(bayesian.apply_evidence(*ab[aid], "missed_heartbeat"))
                    sec_events[aid].append({"rule_type": "silent_agent", "ts": now_dt})
                    missed_signals.append(inc.Signal("missed_heartbeat", [aid], now, f"missed {silent[aid]} heartbeats",
                                                     {"missed_beats": silent[aid]}))
                continue
            silent[aid] = 0
            m = a.pending_metrics
            window[aid] += [
                {"type": "task_outcome", "outcome": a.pending_outcome, "task_id": a.pending_task_id,
                 "error_code": a.pending_error_code, "ts": _iso(now)},
                {"type": "metrics_sample", "response_latency_ms": m["response_latency_ms"],
                 "resource_utilization_pct": m["resource_utilization_pct"], "comms_count": m["comms_count"],
                 "memory_usage_pct": m["memory_usage_pct"], "dependency_latency_ms": m["dependency_latency_ms"],
                 "ts": _iso(now)},
            ]
            window[aid] = window[aid][-WINDOW:]
            mirror[aid]["last_heartbeat"] = _iso(now)
            ab[aid] = list(bayesian.apply_evidence(*ab[aid], a.pending_outcome))
            if a.pending_outcome == "security_flagged":
                sec_events[aid].append({"rule_type": "security_flagged_outcome", "ts": now_dt})
            comms_hist[aid] = (comms_hist[aid] + [(now_dt, m["comms_count"])])[-10:]
            if sec_rules.check_message_flooding(comms_hist[aid], a.role, now_dt):
                sec_events[aid].append({"rule_type": "message_flooding", "ts": now_dt})

    taken = T0 + snap_tick * TICK_S
    taken_dt = datetime.fromtimestamp(taken, timezone.utc)
    twins = [{"agent_id": a, "state_mirror": mirror[a], "short_term_window": window[a],
              "long_term_summary": {}, "updated_at": _iso(taken)} for a in ids]
    trust, security = {}, {}
    for a in ids:
        alpha, beta = ab[a]
        s = bayesian.score(alpha, beta)
        trust[a] = {"agent_id": a, "role": mirror[a]["role"], "alpha": alpha, "beta": beta,
                    "trust_score": s.trust_score, "confidence": s.confidence,
                    "explanation": f"weighted successes {alpha:.1f} vs failures {beta:.1f}"}
        score = sec_rules.security_score(sec_events[a], taken_dt)
        anomaly_risk = 0.8 if a in agents else 0.1  # the flag that opened the incident
        security[a] = {"agent_id": a, "role": mirror[a]["role"], "security_score": score,
                       "anomaly_risk": anomaly_risk,
                       "combined_risk": sec_rules.combined_security_risk(score, anomaly_risk),
                       "recent_events": [{"rule": e["rule_type"], "ts": e["ts"].isoformat()} for e in sec_events[a][-10:]]}

    # What the live mesh would have flagged: the opening flag, plus
    # missed heartbeats and a collusion flag where they occurred.
    opened = taken - inc.COLLECT_WINDOW_S
    signals = [inc.Signal("anomaly", [a], opened, "behaviour anomaly, risk 0.80", {"combined_anomaly_risk": 0.8})
               for a in agents]
    signals += [s for s in missed_signals if s.agent_ids[0] in agents and s.ts >= opened - 60]
    if ft == "collusion":
        signals.append(inc.Signal("collusion", sorted(agents), opened + 10,
                                  f"collusion suspected between {', '.join(sorted(agents))} (severity 0.66, 3 windows)",
                                  {"group_severity": 0.66, "windows_persisted": 3}))
    for a in agents:
        if security[a]["security_score"] / sec_rules.SECURITY_SCORE_CAP > inc.SECURITY_OPEN_THRESHOLD:
            rules = sorted({e["rule"] for e in security[a]["recent_events"]})
            signals.append(inc.Signal("security", [a], taken - 5, f"security risk ({', '.join(rules)})",
                                      {"rules": rules}))
    sigs = [s.to_dict() for s in sorted(signals, key=lambda s: s.ts)]
    snapshot = inc.build_snapshot(sorted(agents), sigs, twins, trust, security, changes, taken)
    return snapshot, f"inc-bench-{case['id']}"


_INDEX = None


def _search(query: str, k: int = 3) -> list[dict]:
    global _INDEX
    if _INDEX is None:
        _INDEX = rag.InMemoryIndex(rag.Embedder(),
                                   min_similarity=float(os.environ.get("RAG_MIN_SIMILARITY", rag.MIN_SIMILARITY)))
        _INDEX.add(rag.load_corpus())  # runbooks + seed past incidents only; never benchmark cases
    return _INDEX.search(query, k)


def run_case(case: dict, mode: str, doc: dict, llm=None) -> dict:
    snapshot, iid = build_snapshot(case, doc["fault_tick"], doc["snapshot_after_ticks"])
    tools = Toolset(iid, snapshot, search=_search if mode == "llm_rag" else None)
    started = time.monotonic()
    row = {"id": case["id"], "split": case["split"], "expected": case["expected"], "mode": mode}
    if mode == "rules":
        rep = rules_baseline.investigate(tools)
        v = validate(rep, set(tools.seen), set(), confidence_floor=0.0)
        row.update(seconds=round(time.monotonic() - started, 3), tool_calls=len(tools.seen), llm_calls=0,
                   prompt_tokens=0, completion_tokens=0, error=None)
    else:
        import graph

        out = graph.investigate(tools, llm, confidence_floor=0.0)
        v = out.validated
        row.update(seconds=round(out.seconds, 2), tool_calls=out.tool_calls, llm_calls=out.usage.calls,
                   prompt_tokens=out.usage.prompt_tokens, completion_tokens=out.usage.completion_tokens,
                   error=out.error, trace=out.trace)
    r = v.report
    row.update(root_cause=r.root_cause, proposed_cause=v.proposed_cause, confidence=r.confidence, valid=v.valid,
               problems=v.problems, summary=r.summary, evidence_ids=r.evidence_ids,
               rejected_hypotheses=r.rejected_hypotheses, knowledge_refs=r.knowledge_refs)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm", "llm_rag"], required=True)
    ap.add_argument("--split", choices=["test", "tune", "all"], default="all")
    ap.add_argument("--only", default=None)
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--pause", type=float, default=float(os.environ.get("BENCH_PAUSE_S", "4")))
    args = ap.parse_args()

    doc = yaml.safe_load((Path(__file__).resolve().parent / "scenarios.yaml").read_text())
    cases = [c for c in doc["cases"] if args.split in ("all", c["split"]) and (args.only in (None, c["id"]))]
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{args.mode}.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    llm = None
    if args.mode != "rules":
        import graph

        llm = graph.LLM()
    todo = [c for c in cases if c["id"] not in done or (args.retry_errors and done[c["id"]].get("error"))]
    print(f"{args.mode}: {len(todo)} to run, {len(cases) - len(todo)} already done", flush=True)
    for i, case in enumerate(todo):
        row = run_case(case, args.mode, doc, llm)
        done[case["id"]] = row
        out_path.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
        ok = "ok " if row["root_cause"] == case["expected"] else "XX "
        print(f"[{i + 1}/{len(todo)}] {ok}{case['id']:<44} -> {row['root_cause']:<16} conf {row['confidence']:.2f} "
              f"{row['seconds']:.1f}s{' ERROR ' + row['error'] if row.get('error') else ''}", flush=True)
        if args.mode != "rules" and i < len(todo) - 1:
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
