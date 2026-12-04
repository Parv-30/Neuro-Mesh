"""incident_detective: grouping, lifecycle, snapshot, tools, rules baseline."""
from datetime import datetime, timezone

from incidents import (
    COLLECT_WINDOW_S,
    REPORT_COOLDOWN_S,
    MAX_SIGNALS,
    OpenIncident,
    Signal,
    append_signal,
    build_snapshot,
    ready_to_investigate,
    route,
    signal_from_anomaly,
    signal_from_collusion,
    signal_from_decision,
    signal_from_security,
)
from neurotrust_common.schemas import (
    AnomalyScore,
    CollusionFlag,
    CollusionSignalScores,
    DecisionAction,
    SecurityRiskUpdate,
)
import rules_baseline
from tools import Toolset, summarize_twin

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def sig(agent="a", ts=1000.0, kind="anomaly"):
    return Signal(kind, [agent] if isinstance(agent, str) else agent, ts, "x")


# ------------------------------------------------------------ opening ---
def test_only_anomalous_scores_open():
    base = dict(agent_id="a", role="worker", reconstruction_error=1, threshold=1, combined_anomaly_risk=0.5,
                trained=True, ts=T0)
    assert signal_from_anomaly(AnomalyScore(is_anomalous=False, **base)) is None
    assert signal_from_anomaly(AnomalyScore(is_anomalous=True, **base)).agent_ids == ["a"]


def test_security_opens_only_above_watch_band():
    mk = lambda r: SecurityRiskUpdate(agent_id="a", role="worker", security_score=r, combined_risk=r, ts=T0)  # noqa: E731
    assert signal_from_security(mk(0.4)) is None
    assert signal_from_security(mk(0.41)) is not None


def test_decision_none_does_not_open_and_group_decisions_cover_the_group():
    mk = lambda action, inputs: DecisionAction(agent_id="a", role="worker", action=action, rule="r",  # noqa: E731
                                               inputs=inputs, ts=T0)
    assert signal_from_decision(mk("none", {})) is None
    assert signal_from_decision(mk("flag_for_review", {"group": ["b", "a"]})).agent_ids == ["a", "b"]


def test_collusion_is_one_signal_for_the_group():
    scores = CollusionSignalScores(timing_correlation=0.5, behavior_similarity=0.5, comms_anomaly=0.5,
                                   outcome_corroboration=0.5)
    e = CollusionFlag(group=["c", "b"], roles={"b": "worker", "c": "worker"}, group_severity=0.7,
                      pair_scores={"b|c": scores}, windows_persisted=3, ts=T0)
    assert signal_from_collusion(e).agent_ids == ["b", "c"]


# ------------------------------------------------------------ routing ---
def test_first_signal_opens_then_later_ones_attach():
    assert route(sig(), [], {}).action == "open"
    inc = OpenIncident("inc-1", {"a"}, 1000.0, "collecting")
    r = route(sig(ts=1010), [inc], {})
    assert (r.action, r.incident_id) == ("attach", "inc-1")


def test_signals_still_attach_while_investigating():
    inc = OpenIncident("inc-1", {"a"}, 1000.0, "investigating")
    assert route(sig(ts=1100), [inc], {}).action == "attach"


def test_collusion_joins_an_open_incident_and_widens_it():
    inc = OpenIncident("inc-1", {"b"}, 1000.0, "collecting")
    r = route(sig(["b", "c"], kind="collusion"), [inc], {})
    assert r.action == "attach" and r.agent_ids == ["b", "c"]


def test_cooldown_after_report_suppresses_then_expires():
    reported = {"a": 1000.0}
    assert route(sig(ts=1000 + REPORT_COOLDOWN_S - 1), [], reported).action == "suppress"
    assert route(sig(ts=1000 + REPORT_COOLDOWN_S), [], reported).action == "open"


def test_cooldown_only_drops_the_cooling_agents_from_a_group():
    r = route(sig(["a", "b"], ts=1010), [], {"a": 1000.0})
    assert r.action == "open" and r.agent_ids == ["b"]


def test_reported_incident_no_longer_collects():
    inc = OpenIncident("inc-1", {"a"}, 1000.0, "reported")
    assert route(sig(ts=1000 + REPORT_COOLDOWN_S + 5), [inc], {}).action == "open"


def test_collect_window():
    assert not ready_to_investigate("collecting", 1000, 1000 + COLLECT_WINDOW_S - 1)
    assert ready_to_investigate("collecting", 1000, 1000 + COLLECT_WINDOW_S)
    assert not ready_to_investigate("investigating", 1000, 5000)


def test_signal_cap_keeps_head_and_tail():
    sigs = []
    for i in range(MAX_SIGNALS + 50):
        sigs = append_signal(sigs, sig(ts=float(i)))
    assert len(sigs) == MAX_SIGNALS
    assert sigs[0]["ts"] == 0.0 and sigs[-1]["ts"] == float(MAX_SIGNALS + 49)


# ----------------------------------------------------------- snapshot ---
def twin(agent, lat=120, dep=40, mem=45, comms=2, codes=(), n=20, mem_step=0.0):
    window = []
    for i in range(n):
        window.append({"type": "metrics_sample", "response_latency_ms": lat, "dependency_latency_ms": dep,
                       "memory_usage_pct": mem + mem_step * i, "comms_count": comms,
                       "resource_utilization_pct": 40, "ts": f"t{i}"})
        code = codes[i % len(codes)] if codes else None
        window.append({"type": "task_outcome", "outcome": "failed_critical" if code else "success",
                       "error_code": code, "ts": f"t{i}"})
    return {"agent_id": agent, "short_term_window": window, "state_mirror": {"last_heartbeat": "t"}}


def snapshot(target, changes=(), signals=None, agents=("x",)):
    peers = [twin(f"p{i}") for i in range(4)]
    return build_snapshot(
        list(agents), signals or [sig(agents[0]).to_dict()], [target, *peers],
        {agents[0]: {"trust_score": 0.3, "alpha": 3, "beta": 7, "role": "worker", "explanation": "e"}},
        {}, list(changes), now=10_000.0,
    )


def test_snapshot_separates_subject_from_peers_and_drops_old_changes():
    snap = snapshot(twin("x"), changes=[{"change_id": "c1", "agent_id": "x", "kind": "config", "summary": "s",
                                         "ts": 10_000 - 60}, {"change_id": "c0", "agent_id": "x",
                                                              "kind": "config", "summary": "s", "ts": 0}])
    assert list(snap["twins"]) == ["x"] and "x" not in snap["peers"]
    assert [c["change_id"] for c in snap["changes"]] == ["c1"]


# -------------------------------------------------------------- tools ---
def test_every_tool_item_is_recorded_with_an_evidence_id():
    tools = Toolset("inc", snapshot(twin("x")))
    out = tools.get_signals() + tools.get_metrics("x") + tools.get_trust("x") + tools.get_security("x") \
        + tools.get_changes("x") + tools.compare_peers("x")
    assert out and all(item["evidence_id"] in tools.seen for item in out)


def test_memory_slope_is_per_minute():
    s = summarize_twin(twin("x", mem_step=1.0))  # +1% per tick = +12%/min
    assert abs(s["memory_slope_pct_per_min"] - 12.0) < 0.01


def test_compare_peers_marks_outliers():
    tools = Toolset("inc", snapshot(twin("x", dep=900)))
    dep = next(i for i in tools.compare_peers("x") if i["evidence_id"].endswith("dependency_latency_ms_mean"))
    assert dep["data"]["notable"] and dep["data"]["ratio"] > 10


def test_search_knowledge_is_absent_without_rag():
    assert "search_knowledge" not in Toolset("inc", snapshot(twin("x"))).catalog()


# ------------------------------------------------------ rules baseline ---
def test_rules_baseline_names_each_signature():
    cases = {
        "slow_dependency": twin("x", dep=900, codes=("UPSTREAM_TIMEOUT", None, None)),
        "memory_leak": twin("x", mem=50, mem_step=1.5),
        "message_flood": twin("x", comms=30),
        "no_fault": twin("x"),
    }
    for expected, t in cases.items():
        assert rules_baseline.investigate(Toolset("inc", snapshot(t))).root_cause == expected, expected


def test_rules_baseline_blames_any_recent_change_when_failing():
    # the naive behaviour the LLM is meant to improve on
    change = {"change_id": "c1", "agent_id": None, "kind": "deployment", "summary": "mesh v2", "ts": 10_000 - 60}
    t = twin("x", codes=("TRANSIENT_ERROR", None))
    assert rules_baseline.investigate(Toolset("inc", snapshot(t, changes=[change]))).root_cause == "bad_config"


def test_get_changes_never_claims_more_history_than_the_snapshot_holds():
    out = Toolset("inc", snapshot(twin("x"))).get_changes("x", minutes=600)
    assert "last 15 min" in out[0]["text"]


def _pair_twin(comms, outcomes):
    from datetime import datetime, timezone

    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp()
    win = []
    for i, (c, o) in enumerate(zip(comms, outcomes)):
        ts = datetime.fromtimestamp(t0 + 5 * i, timezone.utc).isoformat()
        win += [{"type": "task_outcome", "outcome": o, "ts": ts},
                {"type": "metrics_sample", "comms_count": c, "ts": ts}]
    return {"short_term_window": win, "state_mirror": {}}


def test_compare_agents_flags_lockstep_only():
    import random

    rng = random.Random(1)
    burst = [rng.choice([0, 1, 2, 15, 18]) for _ in range(30)]
    noise = lambda: [rng.randint(0, 6) for _ in range(30)]  # noqa: E731
    ok = ["success"] * 30
    twins = {"a": _pair_twin(burst, ok), "b": _pair_twin(burst, ok),
             "c": _pair_twin(noise(), ok), "d": _pair_twin(noise(), ok)}
    t = Toolset("inc", {"twins": twins, "peers": {}})
    hit = t.compare_agents("a", "b")[0]
    assert hit["evidence_id"] == "pair-a-b" and hit["data"]["lockstep"] and hit["data"]["comms_corr"] > 0.9
    assert not t.compare_agents("c", "d")[0]["data"]["lockstep"]
    assert "pair-a-b" in t.seen


def test_investigating_incident_never_widens():
    """Its snapshot is frozen: a collusion flag naming a new agent opens
    its own incident for the whole group instead of being swallowed."""
    inc = OpenIncident("inc-1", {"b"}, 1000.0, "investigating")
    r = route(sig(["b", "c"], kind="collusion", ts=1100), [inc], {})
    assert r.action == "open" and r.agent_ids == ["b", "c"]
    # a later signal for b goes to the new collecting incident, not the frozen one
    new = OpenIncident("inc-2", {"b", "c"}, 1100.0, "collecting")
    r = route(sig(["b"], ts=1110), [inc, new], {})
    assert (r.action, r.incident_id) == ("attach", "inc-2")
