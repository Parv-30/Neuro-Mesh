"""Incident grouping and the evidence snapshot. Pure functions, no I/O, so
the lifecycle rules are cheap to test.

Lifecycle: collecting -> investigating -> reported | failed

- A signal opens an incident only if it clears the bar in SPEC section 3.
- One open incident per agent: later signals for that agent attach to it.
  A collusion flag opens one incident for the whole group.
- The incident collects for COLLECT_WINDOW_S, then its snapshot is frozen
  and it is investigated.
- After a report, an agent gets no new incident for REPORT_COOLDOWN_S.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime

COLLECT_WINDOW_S = 30.0
REPORT_COOLDOWN_S = 120.0
SECURITY_OPEN_THRESHOLD = 0.4  # security.risk_update opens above this (watch band)
MAX_SIGNALS = 200  # per incident; a faulty agent emits several per tick
CHANGE_LOOKBACK_S = 15 * 60  # changes this recent go into the snapshot

OPEN_STATUSES = ("collecting", "investigating")


@dataclass
class Signal:
    kind: str  # anomaly | security | collusion | decision | missed_heartbeat
    agent_ids: list[str]
    ts: float  # epoch seconds
    summary: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Signal":
        return Signal(d["kind"], list(d["agent_ids"]), d["ts"], d["summary"], dict(d.get("data", {})))


def _epoch(ts: datetime) -> float:
    return ts.timestamp()


# ------------------------------------------------------ event -> signal ---
def signal_from_anomaly(e) -> Signal | None:
    if not e.is_anomalous:
        return None
    return Signal(
        "anomaly",
        [e.agent_id],
        _epoch(e.ts),
        f"behaviour anomaly, risk {e.combined_anomaly_risk:.2f}",
        {"combined_anomaly_risk": e.combined_anomaly_risk, "reconstruction_error": e.reconstruction_error,
         "threshold": e.threshold},
    )


def signal_from_security(e) -> Signal | None:
    if e.combined_risk <= SECURITY_OPEN_THRESHOLD:
        return None
    rules = sorted({hit.rule for hit in e.contributing_rules})
    return Signal(
        "security",
        [e.agent_id],
        _epoch(e.ts),
        f"security risk {e.combined_risk:.2f}" + (f" ({', '.join(rules)})" if rules else ""),
        {"combined_risk": e.combined_risk, "security_score": e.security_score, "rules": rules},
    )


def signal_from_collusion(e) -> Signal:
    group = sorted(e.group)
    return Signal(
        "collusion",
        group,
        _epoch(e.ts),
        f"collusion suspected between {', '.join(group)} (severity {e.group_severity:.2f}, "
        f"{e.windows_persisted} windows)",
        {"group_severity": e.group_severity, "windows_persisted": e.windows_persisted,
         "pair_scores": {k: v.model_dump() for k, v in e.pair_scores.items()}},
    )


def signal_from_decision(e) -> Signal | None:
    if e.action == "none":
        return None
    group = e.inputs.get("group") if isinstance(e.inputs, dict) else None
    agents = sorted(group) if group else [e.agent_id]
    return Signal("decision", agents, _epoch(e.ts), f"decision {e.action}: {e.rule}",
                  {"action": e.action, "rule": e.rule})


def signal_from_missed_heartbeat(e) -> Signal:
    return Signal("missed_heartbeat", [e.agent_id], _epoch(e.ts), f"missed {e.missed_beats} heartbeats",
                  {"missed_beats": e.missed_beats})


# ------------------------------------------------------------- routing ---
@dataclass
class OpenIncident:
    id: str
    agent_ids: set[str]
    opened_at: float
    status: str


@dataclass
class Route:
    action: str  # attach | open | suppress
    incident_id: str | None = None
    agent_ids: list[str] = field(default_factory=list)
    reason: str = ""


def route(signal: Signal, open_incidents: list[OpenIncident], last_reported: dict[str, float]) -> Route:
    """Where a signal goes. Attaching wins over opening: an agent never has
    two open incidents. Agents still in their post-report cooldown are left
    out of a new incident (and if that leaves nobody, it is suppressed)."""
    wanted = set(signal.agent_ids)
    matches = [i for i in open_incidents if i.status in OPEN_STATUSES and i.agent_ids & wanted]
    # Only a collecting incident may widen: once investigating, its snapshot
    # is frozen, so a signal that brings in new agents (e.g. a collusion
    # flag naming a second agent) would be "covered" by a report that never
    # looked at them. Such a signal opens its own incident for the group.
    collecting = [i for i in matches if i.status == "collecting"]
    covering = [i for i in matches if i.status == "investigating" and wanted <= i.agent_ids]
    if collecting or covering:
        target = min(collecting or covering, key=lambda i: i.opened_at)
        return Route("attach", incident_id=target.id, agent_ids=sorted(wanted | target.agent_ids))
    fresh = sorted(a for a in wanted if signal.ts - last_reported.get(a, float("-inf")) >= REPORT_COOLDOWN_S)
    if not fresh:
        return Route("suppress", reason="every agent is within its post-report cooldown")
    return Route("open", agent_ids=fresh)


def append_signal(signals: list[dict], signal: Signal) -> list[dict]:
    """Keep the first signals (they show how it started) and the latest
    ones; drop the middle once the cap is hit."""
    out = signals + [signal.to_dict()]
    if len(out) > MAX_SIGNALS:
        keep_head = MAX_SIGNALS // 4
        out = out[:keep_head] + out[-(MAX_SIGNALS - keep_head):]
    return out


def ready_to_investigate(status: str, opened_at: float, now: float) -> bool:
    return status == "collecting" and now - opened_at >= COLLECT_WINDOW_S


def new_incident_id(opened_at: float, seq: int) -> str:
    return f"inc-{int(opened_at)}-{seq:03d}"


# ------------------------------------------------------------ snapshot ---
def build_snapshot(
    agent_ids: list[str],
    signals: list[dict],
    twins: list[dict],
    trust: dict[str, dict],
    security: dict[str, dict],
    changes: list[dict],
    now: float,
) -> dict:
    """Freeze everything an investigation may look at, so evidence is fixed
    and every evidence id can be checked after the fact. Peers are every
    other agent's twin, for comparison."""
    by_id = {t["agent_id"]: t for t in twins}
    return {
        "taken_at": now,
        "agent_ids": list(agent_ids),
        "signals": list(signals),
        "twins": {a: by_id[a] for a in agent_ids if a in by_id},
        "peers": {a: t for a, t in by_id.items() if a not in agent_ids},
        "trust": {a: trust[a] for a in agent_ids if a in trust},
        "security": {a: security[a] for a in agent_ids if a in security},
        "changes": [c for c in changes if now - c["ts"] <= CHANGE_LOOKBACK_S],
    }
