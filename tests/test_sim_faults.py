"""Distinct fault types in mesa_sim (SPEC step 1). The simulator's model.py
clashes by name with federated_learning/model.py, so it is loaded by path."""
import importlib.util
import random
import statistics
import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parent.parent / "simulation" / "mesa_sim"
sys.path.insert(0, str(SIM))
_spec = importlib.util.spec_from_file_location("mesa_sim_model", SIM / "model.py")
_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sim)
import agents  # noqa: E402

FAULTY = "agent-worker-0"


def _run(fault_type, ticks=60, delay=10, seed=1, **kw):
    random.seed(seed)
    model = _sim.NeuroTrustSimModel(
        faulty_agent_ids={FAULTY}, fault_injection_delay_ticks=delay, fault_type=fault_type, **kw
    )
    rows, changes = [], []
    for _ in range(ticks):
        model.step()
        changes += model.pending_changes
        a = next(x for x in model.schedule.agents if x.unique_id == FAULTY)
        rows.append(
            dict(
                faulty=a.faulty,
                sent=a.pending_send_heartbeat,
                outcome=a.pending_outcome,
                code=a.pending_error_code,
                state=a.pending_task_state,
                **a.pending_metrics,
            )
        )
    return rows, changes


def _after(rows):
    return [r for r in rows if r["faulty"] and r["sent"]]


def test_unknown_fault_type_is_rejected():
    with pytest.raises(ValueError):
        _sim.NeuroTrustSimModel(faulty_agent_ids={FAULTY}, fault_type="gremlins")


def test_every_tick_has_the_new_metrics_and_consistent_codes():
    rows, _ = _run("generic")
    for r in rows:
        assert 0 <= r["memory_usage_pct"] <= 100
        assert r["dependency_latency_ms"] > 0
        assert (r["code"] is None) == (r["outcome"] == "success")
        assert r["state"] == ("complete" if r["outcome"] == "success" else "failed")


def test_slow_dependency_signature():
    after = _after(_run("slow_dependency")[0])
    assert statistics.fmean(r["dependency_latency_ms"] for r in after) > 500
    assert any(r["code"] == "UPSTREAM_TIMEOUT" for r in after)


def test_memory_leak_climbs_then_restarts():
    rows, _ = _run("memory_leak", ticks=80)
    after = _after(rows)
    assert max(r["memory_usage_pct"] for r in after) > 90
    assert any(r["code"] == "PROCESS_RESTART" for r in after)


def test_bad_config_announces_its_change():
    rows, changes = _run("bad_config")
    assert [c["agent_id"] for c in changes] == [FAULTY]
    assert changes[0]["kind"] == "config"
    assert sum(r["code"] == "CONFIG_INVALID" for r in _after(rows)) >= 10


def test_message_flood_signature():
    after = _after(_run("message_flood")[0])
    assert statistics.fmean(r["comms_count"] for r in after) > 20


def test_silent_crash_goes_permanently_silent():
    rows, _ = _run("silent_crash")
    faulty = [r for r in rows if r["faulty"]]
    assert faulty[0]["code"] == "PROCESS_EXIT" and faulty[0]["sent"]
    assert not any(r["sent"] for r in faulty[1:])


def test_scheduled_decoy_changes_are_emitted():
    _, changes = _run(
        "generic", scheduled_changes=[{"tick": 5, "agent_id": None, "kind": "deployment", "summary": "mesh v1.8.2"}]
    )
    assert changes == [{"change_id": "chg-0001", "agent_id": None, "kind": "deployment", "summary": "mesh v1.8.2"}]


def test_fault_types_constant_lists_all_supported_types():
    assert set(agents.FAULT_TYPES) == {
        "generic", "slow_dependency", "memory_leak", "bad_config", "message_flood", "silent_crash"
    }
