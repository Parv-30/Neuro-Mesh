"""Rules-only investigator: the benchmark's baseline mode, and the fallback
when no LLM is configured. Fixed thresholds over the same read-only tools
the LLM uses, no reasoning. Deliberately simple -- e.g. it blames any
recent config change -- so the benchmark shows what the LLM adds.
"""
from __future__ import annotations

from report import Report
from tools import Toolset, summarize_twin

DEP_LATENCY_MS = 250  # healthy ~40ms
MEMORY_SLOPE_PCT_PER_MIN = 4.0
MEMORY_HIGH_PCT = 85
COMMS_PER_TICK = 12  # healthy ~1.5-3
FAILURE_RATE = 0.3


def investigate(tools: Toolset) -> Report:
    snap = tools.snapshot
    agents = snap.get("agent_ids", [])
    signals = {s["evidence_id"]: s for s in tools.get_signals()}
    kinds = {sid.removeprefix("sig-") for sid in signals}

    if "collusion" in kinds and len(agents) >= 2:
        ev = ["sig-collusion"] + [e["evidence_id"] for a in agents for e in tools.get_metrics(a)
                                  if e["evidence_id"].endswith("-comms")]
        return Report(root_cause="collusion", summary=f"collusion flag for {', '.join(agents)}",
                      confidence=0.7, evidence_ids=ev)

    agent = agents[0] if agents else None
    if agent is None:
        return Report(root_cause="unknown", summary="incident has no agent", confidence=0.0)
    metrics = {e["evidence_id"]: e for e in tools.get_metrics(agent)}
    changes = tools.get_changes(agent, 15)
    s = summarize_twin(snap.get("twins", {}).get(agent))

    hits: list[tuple[str, list[str], str]] = []
    if s["last_outcome_code"] == "PROCESS_EXIT" or (
        "missed_heartbeat" in kinds and (s["samples"] or 0) > 0 and s["last_outcome_code"] is not None
    ):
        hits.append(("silent_crash", [f"met-{agent}-liveness", "sig-missed_heartbeat"], "agent stopped reporting"))
    if (s["memory_slope_pct_per_min"] or 0) >= MEMORY_SLOPE_PCT_PER_MIN or (s["memory_pct_max"] or 0) >= MEMORY_HIGH_PCT:
        hits.append(("memory_leak", [f"met-{agent}-memory", f"met-{agent}-outcomes"], "memory climbing"))
    if (s["dependency_latency_ms_mean"] or 0) >= DEP_LATENCY_MS:
        hits.append(("slow_dependency", [f"met-{agent}-dependency", f"met-{agent}-latency"], "dependency slow"))
    if (s["comms_mean"] or 0) >= COMMS_PER_TICK:
        hits.append(("message_flood", [f"met-{agent}-comms", f"met-{agent}-outcomes"], "message volume high"))
    real_changes = [c for c in changes if not c["evidence_id"].startswith("chg-none")]
    if real_changes and (s["failure_rate"] or 0) >= FAILURE_RATE:
        hits.append(("bad_config", [real_changes[0]["evidence_id"], f"met-{agent}-outcomes"],
                     "failures after a recent change"))

    known = set(tools.seen)
    if not hits:
        quiet = (s["failure_rate"] or 0) < FAILURE_RATE
        return Report(
            root_cause="no_fault" if quiet else "unknown",
            summary="no fault signature in the metrics" if quiet else "failures without a recognised signature",
            confidence=0.65 if quiet else 0.0,
            evidence_ids=[e for e in (f"met-{agent}-outcomes", f"met-{agent}-latency") if e in known],
        )
    cause, ev, why = hits[0]
    return Report(
        root_cause=cause,
        summary=f"{agent}: {why} (rules baseline)",
        confidence=0.7 if len(hits) == 1 else 0.6,
        evidence_ids=[e for e in ev if e in known],
        rejected_hypotheses=[h[0] for h in hits[1:]],
    )
