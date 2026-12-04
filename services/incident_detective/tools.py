"""Read-only investigation tools (SPEC section 6).

Every tool reads the incident's frozen snapshot (plus the knowledge base
for search_knowledge) and returns evidence items. Each item has a stable
`evidence_id`; the Toolset records every item it hands out, so the report
validator can check that each id a report cites was actually seen.

Nothing here writes anywhere or calls a service that changes state.
"""
from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

# Below these, a metric is "normal" for the simulated mesh; used only to
# phrase evidence text plainly. The raw numbers are always included.
PEER_RATIO_NOTABLE = 1.5
# Memory moves in a narrow band (healthy agents end within ~1.18x of the
# peer median; leaking agents at 1.2x or more), so it gets a tighter bar.
PEER_RATIO_NOTABLE_BY_KEY = {"memory_pct_last": 1.2}


@dataclass
class Evidence:
    evidence_id: str
    tool: str
    agent_id: str | None
    text: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"evidence_id": self.evidence_id, "tool": self.tool, "agent_id": self.agent_id,
                "text": self.text, "data": self.data}


# ------------------------------------------------------- window summary ---
def _metrics(twin: dict | None) -> list[dict]:
    return [e for e in (twin or {}).get("short_term_window", []) if e.get("type") == "metrics_sample"]


def _outcomes(twin: dict | None) -> list[dict]:
    return [e for e in (twin or {}).get("short_term_window", []) if e.get("type") == "task_outcome"]


def _vals(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) is not None]


def _slope_per_min(values: list[float], tick_s: float = 5.0) -> float:
    """Least-squares slope, assuming evenly spaced samples (one per tick)."""
    n = len(values)
    if n < 3:
        return 0.0
    xs = range(n)
    mx, my = (n - 1) / 2, statistics.fmean(values)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / den * (60.0 / tick_s)


def summarize_twin(twin: dict | None, taken_at: float | None = None) -> dict:
    """Numbers an investigator (or the rules baseline) reasons over."""
    m, o = _metrics(twin), _outcomes(twin)
    lat, dep, mem = _vals(m, "response_latency_ms"), _vals(m, "dependency_latency_ms"), _vals(m, "memory_usage_pct")
    comms, res = _vals(m, "comms_count"), _vals(m, "resource_utilization_pct")
    outcomes = Counter(e["outcome"] for e in o)
    codes = Counter(e["error_code"] for e in o if e.get("error_code"))
    recent = o[-10:]
    last_ts = None
    window = (twin or {}).get("short_term_window", [])
    if window:
        last_ts = window[-1].get("ts")
    mirror = (twin or {}).get("state_mirror", {})
    mean = lambda v: round(statistics.fmean(v), 1) if v else None  # noqa: E731
    return {
        "samples": len(m),
        "latency_ms_mean": mean(lat),
        "latency_ms_max": round(max(lat), 1) if lat else None,
        "dependency_latency_ms_mean": mean(dep),
        "memory_pct_mean": mean(mem),
        "memory_pct_last": round(mem[-1], 1) if mem else None,
        "memory_pct_max": round(max(mem), 1) if mem else None,
        "memory_slope_pct_per_min": round(_slope_per_min(mem), 2) if mem else None,
        "comms_mean": mean(comms),
        "comms_max": max(comms) if comms else None,
        "resource_pct_mean": mean(res),
        "outcomes": dict(outcomes),
        "failure_rate": round(1 - outcomes.get("success", 0) / len(o), 2) if o else None,
        "error_codes": dict(codes.most_common()),
        "last_outcome_code": recent[-1].get("error_code") if recent else None,
        "last_event_ts": last_ts,
        "last_heartbeat": mirror.get("last_heartbeat"),
    }


LOCKSTEP_CORR = 0.6  # message-count correlation that reads as lock-step
PAIR_TICK_S = 5.0    # events are matched across agents on 5s ticks


def _tick(ts: str | None) -> int | None:
    if not ts:
        return None
    from datetime import datetime

    try:
        return round(datetime.fromisoformat(ts).timestamp() / PAIR_TICK_S)
    except ValueError:
        return None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 5:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _pair_stats(ta: dict, tb: dict) -> dict:
    """Same-tick comparison of two twins' windows."""
    ca = {_tick(e.get("ts")): e["comms_count"] for e in _metrics(ta) if e.get("comms_count") is not None}
    cb = {_tick(e.get("ts")): e["comms_count"] for e in _metrics(tb) if e.get("comms_count") is not None}
    shared = sorted(k for k in ca.keys() & cb.keys() if k is not None)
    xs, ys = [float(ca[k]) for k in shared], [float(cb[k]) for k in shared]
    corr = _pearson(xs, ys)
    oa = {_tick(e.get("ts")): e["outcome"] for e in _outcomes(ta)}
    ob = {_tick(e.get("ts")): e["outcome"] for e in _outcomes(tb)}
    oshared = [k for k in oa.keys() & ob.keys() if k is not None]
    return {
        "ticks": len(shared),
        "comms_corr": round(corr, 2) if corr is not None else None,
        "comms_identical": round(sum(x == y for x, y in zip(xs, ys)) / len(xs), 2) if xs else None,
        "outcome_agreement": round(sum(oa[k] == ob[k] for k in oshared) / len(oshared), 2) if oshared else None,
    }


# -------------------------------------------------------------- toolset ---
class Toolset:
    """Tools bound to one incident. `search` is the knowledge-base search
    function (query, k) -> list of {id, title, chunk, score}; None disables
    search_knowledge (the "LLM without RAG" mode)."""

    def __init__(self, incident_id: str, snapshot: dict, search: Callable[[str, int], list[dict]] | None = None):
        self.incident_id = incident_id
        self.snapshot = snapshot
        self.search = search
        self.seen: dict[str, Evidence] = {}
        self.knowledge_seen: dict[str, dict] = {}

    # every tool funnels through here so nothing is returned unrecorded
    def _emit(self, items: list[Evidence]) -> list[dict]:
        for item in items:
            self.seen[item.evidence_id] = item
        return [i.to_dict() for i in items]

    def _twin(self, agent_id: str) -> dict | None:
        return self.snapshot.get("twins", {}).get(agent_id) or self.snapshot.get("peers", {}).get(agent_id)

    # ------------------------------------------------------------ tools ---
    def get_signals(self, incident_id: str | None = None) -> list[dict]:
        """What the mesh flagged, grouped by kind."""
        by_kind: dict[str, list[dict]] = {}
        for s in self.snapshot.get("signals", []):
            by_kind.setdefault(s["kind"], []).append(s)
        items = []
        for kind, sigs in sorted(by_kind.items()):
            agents = sorted({a for s in sigs for a in s["agent_ids"]})
            first, last = min(s["ts"] for s in sigs), max(s["ts"] for s in sigs)
            examples = list(dict.fromkeys(s["summary"] for s in sigs))[:3]
            data = {"count": len(sigs), "agents": agents, "first_ts": first, "last_ts": last, "examples": examples}
            if kind == "security":
                data["rules"] = sorted({r for s in sigs for r in s["data"].get("rules", [])})
            items.append(Evidence(
                f"sig-{kind}", "get_signals", None,
                f"{len(sigs)} {kind} signal(s) for {', '.join(agents)} over {last - first:.0f}s; e.g. {examples[0]}",
                data,
            ))
        return self._emit(items)

    def get_metrics(self, agent_id: str) -> list[dict]:
        """The agent's recent metrics and task outcomes (digital twin)."""
        twin = self._twin(agent_id)
        if twin is None:
            return self._emit([Evidence(f"met-{agent_id}-none", "get_metrics", agent_id,
                                        f"no digital twin recorded for {agent_id}")])
        s = summarize_twin(twin)
        a = agent_id
        items = [
            Evidence(f"met-{a}-latency", "get_metrics", a,
                     f"{a} response latency mean {s['latency_ms_mean']} ms (max {s['latency_ms_max']})",
                     {k: s[k] for k in ("latency_ms_mean", "latency_ms_max", "samples")}),
            Evidence(f"met-{a}-dependency", "get_metrics", a,
                     f"{a} dependency latency mean {s['dependency_latency_ms_mean']} ms",
                     {"dependency_latency_ms_mean": s["dependency_latency_ms_mean"]}),
            Evidence(f"met-{a}-memory", "get_metrics", a,
                     f"{a} memory {s['memory_pct_last']}% now (max {s['memory_pct_max']}%), "
                     f"trend {s['memory_slope_pct_per_min']:+} %/min" if s["memory_pct_last"] is not None
                     else f"{a} reports no memory metric",
                     {k: s[k] for k in ("memory_pct_mean", "memory_pct_last", "memory_pct_max",
                                        "memory_slope_pct_per_min")}),
            Evidence(f"met-{a}-comms", "get_metrics", a,
                     f"{a} messages per tick mean {s['comms_mean']} (max {s['comms_max']}); "
                     f"resource use mean {s['resource_pct_mean']}%",
                     {k: s[k] for k in ("comms_mean", "comms_max", "resource_pct_mean")}),
            Evidence(f"met-{a}-outcomes", "get_metrics", a,
                     f"{a} task outcomes {s['outcomes']} (failure rate {s['failure_rate']}); "
                     f"error codes {s['error_codes'] or 'none'}",
                     {k: s[k] for k in ("outcomes", "failure_rate", "error_codes")}),
            Evidence(f"met-{a}-liveness", "get_metrics", a,
                     f"{a} last heartbeat {s['last_heartbeat']}, last event {s['last_event_ts']}, "
                     f"last error code {s['last_outcome_code']}",
                     {k: s[k] for k in ("last_heartbeat", "last_event_ts", "last_outcome_code")}),
        ]
        return self._emit(items)

    def get_trust(self, agent_id: str) -> list[dict]:
        t = self.snapshot.get("trust", {}).get(agent_id)
        if t is None:
            return self._emit([Evidence(f"trust-{agent_id}", "get_trust", agent_id, f"no trust record for {agent_id}")])
        return self._emit([Evidence(
            f"trust-{agent_id}", "get_trust", agent_id,
            f"{agent_id} trust {t['trust_score']:.2f} ({t.get('role')}): {t.get('explanation', '')}",
            {k: t.get(k) for k in ("trust_score", "alpha", "beta", "role")},
        )])

    def get_security(self, agent_id: str) -> list[dict]:
        sec = self.snapshot.get("security", {}).get(agent_id)
        if sec is None:
            return self._emit([Evidence(f"sec-{agent_id}", "get_security", agent_id,
                                        f"no security record for {agent_id}")])
        rules = Counter(e.get("rule") for e in sec.get("recent_events", []) if e.get("rule"))
        return self._emit([Evidence(
            f"sec-{agent_id}", "get_security", agent_id,
            f"{agent_id} security score {sec['security_score']:.2f}, anomaly risk {sec['anomaly_risk']:.2f}, "
            f"combined {sec['combined_risk']:.2f}; recent rules {dict(rules) or 'none'}",
            {"security_score": sec["security_score"], "anomaly_risk": sec["anomaly_risk"],
             "combined_risk": sec["combined_risk"], "rules": dict(rules)},
        )])

    def get_changes(self, agent_id: str, minutes: float = 15) -> list[dict]:
        """Config changes and deployments touching this agent (or the whole
        mesh) in the last `minutes` before the snapshot."""
        from incidents import CHANGE_LOOKBACK_S

        # the snapshot only holds CHANGE_LOOKBACK_S of history; never claim more
        minutes = max(0.0, min(float(minutes), CHANGE_LOOKBACK_S / 60))
        taken = self.snapshot.get("taken_at", 0)
        hits = [
            c for c in self.snapshot.get("changes", [])
            if c.get("agent_id") in (agent_id, None) and taken - c["ts"] <= minutes * 60
        ]
        if not hits:
            return self._emit([Evidence(f"chg-none-{agent_id}", "get_changes", agent_id,
                                        f"no config changes or deployments for {agent_id} in the last {minutes:g} min")])
        return self._emit([
            Evidence(f"chg-{c['change_id']}", "get_changes", c.get("agent_id"),
                     f"{c['kind']} {c['change_id']} ({'mesh-wide' if c.get('agent_id') is None else c['agent_id']}), "
                     f"{taken - c['ts']:.0f}s before the snapshot: {c['summary']}",
                     {"kind": c["kind"], "agent_id": c.get("agent_id"), "seconds_before": round(taken - c["ts"])})
            for c in hits
        ])

    def compare_peers(self, agent_id: str) -> list[dict]:
        """The agent's numbers next to the median of every other agent."""
        mine = summarize_twin(self._twin(agent_id))
        peers = [summarize_twin(t) for a, t in {**self.snapshot.get("peers", {}),
                                                 **self.snapshot.get("twins", {})}.items() if a != agent_id]
        items = []
        for key, label in (("latency_ms_mean", "latency"), ("dependency_latency_ms_mean", "dependency latency"),
                           ("memory_pct_last", "memory"), ("comms_mean", "messages per tick"),
                           ("failure_rate", "failure rate")):
            pv = [p[key] for p in peers if p.get(key) is not None]
            if mine.get(key) is None or not pv:
                continue
            med = statistics.median(pv)
            ratio = mine[key] / med if med else None
            bar = PEER_RATIO_NOTABLE_BY_KEY.get(key, PEER_RATIO_NOTABLE)
            notable = ratio is not None and (ratio >= bar or ratio <= 1 / bar)
            items.append(Evidence(
                f"peer-{agent_id}-{key}", "compare_peers", agent_id,
                f"{agent_id} {label} {mine[key]} vs peer median {round(med, 2)}"
                + (f" ({ratio:.1f}x)" if ratio is not None else "") + (" — notable" if notable else " — in line with peers"),
                {"value": mine[key], "peer_median": med, "ratio": ratio, "notable": notable, "peers": len(pv)},
            ))
        if not items:
            items.append(Evidence(f"peer-{agent_id}-none", "compare_peers", agent_id,
                                  f"not enough data to compare {agent_id} with peers"))
        return self._emit(items)

    def compare_agents(self, agent_a: str, agent_b: str) -> list[dict]:
        """Do two agents move in lock-step? Message-count correlation and
        same-tick outcome agreement for the pair, next to the same numbers
        for agent_a paired with every other agent (the baseline)."""
        ta, tb = self._twin(agent_a), self._twin(agent_b)
        if ta is None or tb is None:
            return self._emit([Evidence(f"pair-{agent_a}-{agent_b}-none", "compare_agents", agent_a,
                                        f"no digital twin for {agent_a if ta is None else agent_b}")])
        pair = _pair_stats(ta, tb)
        others = [_pair_stats(ta, t) for a, t in {**self.snapshot.get("peers", {}),
                                                   **self.snapshot.get("twins", {})}.items()
                  if a not in (agent_a, agent_b)]
        base_corr = [o["comms_corr"] for o in others if o["comms_corr"] is not None]
        base_agree = [o["outcome_agreement"] for o in others if o["outcome_agreement"] is not None]
        b_corr = round(statistics.median(base_corr), 2) if base_corr else None
        b_agree = round(statistics.median(base_agree), 2) if base_agree else None
        lockstep = (pair["comms_corr"] is not None and pair["comms_corr"] >= LOCKSTEP_CORR
                    and (b_corr is None or pair["comms_corr"] - b_corr >= LOCKSTEP_CORR / 2))
        text = (f"{agent_a} vs {agent_b} over {pair['ticks']} shared ticks: message-count correlation "
                f"{pair['comms_corr']} (baseline with other agents {b_corr}), identical message counts "
                f"{pair['comms_identical']} of ticks, same-tick outcome agreement {pair['outcome_agreement']} "
                f"(baseline {b_agree}) — " + ("lock-step behaviour" if lockstep else "no lock-step pattern"))
        return self._emit([Evidence(f"pair-{agent_a}-{agent_b}", "compare_agents", agent_a, text,
                                    {**pair, "baseline_comms_corr": b_corr, "baseline_outcome_agreement": b_agree,
                                     "lockstep": lockstep})])

    def search_knowledge(self, query: str, k: int = 3) -> list[dict]:
        if self.search is None:
            return []
        hits = self.search(query, k)
        out = []
        for h in hits:
            self.knowledge_seen[h["id"]] = h
            out.append({"knowledge_id": h["id"], "title": h["title"], "text": h["chunk"],
                        "similarity": round(h["score"], 3)})
        return out

    # --------------------------------------------------------- helpers ---
    def catalog(self) -> dict[str, Callable]:
        tools = {
            "get_signals": self.get_signals,
            "get_metrics": self.get_metrics,
            "get_trust": self.get_trust,
            "get_security": self.get_security,
            "get_changes": self.get_changes,
            "compare_peers": self.compare_peers,
            "compare_agents": self.compare_agents,
        }
        if self.search is not None:
            tools["search_knowledge"] = self.search_knowledge
        return tools
