"""Offline scorecard for every ML model in NeuroTrust Mesh.

Drives the REAL simulator (simulation/mesa_sim) and the REAL feature,
trust and model code from each service, one feature vector per 5s tick,
and scores each model against a simple baseline:

  A  Bayesian trust        detection delay / false alarms vs. role threshold
  B  GRU forecaster        MAE vs. naive "trust stays the same", 2-sigma coverage
  C  Anomaly ensemble      would-isolate rate on healthy agents vs. detection of
                           the faulty one (AE alone, IF alone, gated ensemble)
  D  Collusion signals     colluding pair flagged vs. innocent pairs flagged
  E  FedAvg                merged autoencoder error vs. mean local error

Usage:  python benchmark/ml_eval.py [--seeds 5]
No Docker, RabbitMQ or Postgres needed.
"""
from __future__ import annotations

import argparse
import itertools
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in [
    "simulation/mesa_sim",
    "services/trust_prediction",
    "services/behavior_analysis",
    "services/anomaly_detection",
    "services/trust_forecast",
    "services/collusion_detection",
    "services/federated_learning",
    "libs/neurotrust_common",
]:
    sys.path.insert(0, str(ROOT / p))

import torch  # noqa: E402

import autoencoder  # noqa: E402
import bayesian  # noqa: E402
import fedavg  # noqa: E402
import features  # noqa: E402
import gru  # noqa: E402
import isolation_forest  # noqa: E402
import signals  # noqa: E402
import importlib.util  # noqa: E402

# simulation/mesa_sim/model.py clashes by name with federated_learning/model.py
_spec = importlib.util.spec_from_file_location("mesa_sim_model", ROOT / "simulation/mesa_sim/model.py")
_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sim)
NeuroTrustSimModel = _sim.NeuroTrustSimModel

# decision_engine/rules.py clashes by name with security_monitoring/rules.py
_spec = importlib.util.spec_from_file_location("decision_rules", ROOT / "services/decision_engine/rules.py")
rules = importlib.util.module_from_spec(_spec)
sys.modules["decision_rules"] = rules
_spec.loader.exec_module(rules)

TICK_S = 5
WARMUP_TICKS = 48  # 240s, matches docker-compose FAULT_INJECTION_DELAY_S
TOTAL_TICKS = 150
FAULTY = "agent-worker-0"
COLLUDERS = ("agent-worker-2", "agent-worker-3")
DEPENDENCY = ("agent-worker-1", "agent-worker-4")  # legit upstream -> downstream pipeline
ISOLATE = 0.7
DETECT_WITHIN_TICKS = 24  # 2 minutes


# --------------------------------------------------------------- data ---
@dataclass
class AgentTrace:
    role: str
    vectors: list[list[float]] = field(default_factory=list)  # one per tick (None if silent)
    trust: list[float] = field(default_factory=list)
    alpha_beta: list[tuple[float, float]] = field(default_factory=list)  # Beta posterior per tick
    comms: list[int] = field(default_factory=list)
    outcome_success: list[float] = field(default_factory=list)
    silent: list[bool] = field(default_factory=list)
    # what anomaly_detection actually receives: (ts, vector) for each of the
    # ~3 publications per tick (after heartbeat, task outcome, metrics)
    stream: list[tuple[float, list[float]]] = field(default_factory=list)


def simulate(seed: int) -> dict[str, AgentTrace]:
    random.seed(seed)
    model = NeuroTrustSimModel(
        n_workers=5,
        faulty_agent_ids={FAULTY},
        fault_injection_delay_ticks=WARMUP_TICKS,
        colluding_agent_ids=set(COLLUDERS),
        collusion_delay_ticks=WARMUP_TICKS,
        dependency_edges=[DEPENDENCY],
    )
    state = {
        a.unique_id: {
            "alpha": bayesian.ALPHA0, "beta": bayesian.BETA0, "succ": 0, "total": 0,
            "lat": [], "res": [], "hb": [], "silent_run": 0,
        }
        for a in model.schedule.agents
    }
    traces = {a.unique_id: AgentTrace(role=a.role) for a in model.schedule.agents}
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for tick in range(TOTAL_TICKS):
        model.step()
        now = t0 + timedelta(seconds=tick * TICK_S)
        for agent in model.schedule.agents:
            s, tr = state[agent.unique_id], traces[agent.unique_id]

            def vec(score) -> list[float]:
                feat = features.build_feature_vector(
                    task_success_count=s["succ"], task_total_count=s["total"],
                    latency_samples=s["lat"], resource_samples=s["res"],
                    comms_timestamps=s["hb"], role_flag=1 if agent.role == "leader" else 0,
                    bayesian_trust_score=score.trust_score, bayesian_confidence=score.confidence,
                )
                # comms_frequency uses wall-clock "now"; recompute against sim time
                recent = [t for t in s["hb"] if datetime.fromisoformat(t) > now - timedelta(seconds=60)]
                feat["comms_frequency"] = min(1.0, len(recent) / 10.0)
                return autoencoder.vector_from_feature_dict(feat)

            s["alpha"], s["beta"] = bayesian.decay(s["alpha"], s["beta"])
            base_ts = tick * TICK_S
            if not agent.pending_send_heartbeat:
                s["silent_run"] += 1
                if s["silent_run"] > 3:  # agent_registry's MISSED_BEATS_THRESHOLD
                    s["alpha"], s["beta"] = bayesian.apply_evidence(s["alpha"], s["beta"], "missed_heartbeat")
                tr.silent.append(True)
            else:
                s["silent_run"] = 0
                tr.silent.append(False)
                prior_score = bayesian.score(s["alpha"], s["beta"])
                s["hb"] = features.push_capped(s["hb"], now.isoformat(), cap=200)
                tr.stream.append((base_ts + 0.00, vec(prior_score)))  # on_heartbeat
                outcome = agent.pending_outcome
                s["total"] += 1
                s["succ"] += outcome == "success"
                tr.stream.append((base_ts + 0.05, vec(prior_score)))  # on_task_outcome
                s["alpha"], s["beta"] = bayesian.apply_evidence(s["alpha"], s["beta"], outcome)
                m = agent.pending_metrics
                s["lat"] = features.push_capped(s["lat"], m["response_latency_ms"])
                s["res"] = features.push_capped(s["res"], m["resource_utilization_pct"])
                tr.stream.append((base_ts + 0.10, vec(bayesian.score(s["alpha"], s["beta"]))))  # on_metrics_sample
            score = bayesian.score(s["alpha"], s["beta"])
            tr.vectors.append(vec(score))
            tr.trust.append(score.trust_score)
            tr.alpha_beta.append((s["alpha"], s["beta"]))
            tr.comms.append(agent.pending_metrics["comms_count"] if agent.pending_send_heartbeat else 0)
            tr.outcome_success.append(
                (1.0 if agent.pending_outcome == "success" else 0.0) if agent.pending_send_heartbeat else 0.5
            )
    return traces


# --------------------------------------------------------- A: Bayesian ---
def eval_bayesian(runs: list[dict[str, AgentTrace]]) -> dict:
    """Scores decision_engine's actual trust rule (confident, persistent
    breach of the Beta posterior, with an evidence floor) for BOTH roles on every agent: a healthy agent should
    never trip it, the faulty one should. Counted from tick 0, so startup
    (prior 0.5, below the leader bar) is included. The mean-only rule it
    replaced is reported alongside."""
    out = {}
    for label, confident in (("", True), ("mean_only_", False)):
        for role, thr in (("leader", rules.LEADER_THRESHOLD), ("worker", rules.WORKER_THRESHOLD)):
            onsets, ticks, delays = 0, 0, []
            for traces in runs:
                for agent_id, tr in traces.items():
                    raw = [
                        rules.evaluate(role, t, a if confident else None, b if confident else None).action
                        for (a, b), t in zip(tr.alpha_beta, tr.trust)
                    ]
                    if confident:  # decision_engine also requires the breach to persist
                        streaks: dict = {}
                        br = [rules.persisted(streaks, agent_id, act) for act in raw]
                    else:
                        br = [act != "none" for act in raw]
                    if agent_id == FAULTY:
                        hit = next((i for i in range(WARMUP_TICKS, len(br)) if br[i]), None)
                        if hit is not None and hit - WARMUP_TICKS <= DETECT_WITHIN_TICKS:
                            delays.append((hit - WARMUP_TICKS) * TICK_S)
                    elif agent_id not in COLLUDERS:
                        onsets += sum(1 for i, x in enumerate(br) if x and (i == 0 or not br[i - 1]))
                        ticks += len(br)
            out[f"{label}{role}_rule_faulty_caught"] = f"{len(delays)}/{len(runs)}"
            out[f"{label}{role}_rule_median_delay_s"] = statistics.median(delays) if delays else None
            out[f"{label}{role}_rule_healthy_trips_per_agent_hour"] = round(onsets / (ticks * TICK_S / 3600), 2)
    return out


# -------------------------------------------------------------- B: GRU ---
def eval_gru(runs: list[dict[str, AgentTrace]]) -> dict:
    errs, naive, covered, early = [], [], [], []
    # decision_engine's predictive rule, scored for both roles on every
    # non-colluding agent (healthy should never trip it, faulty should)
    rule_trips = {"leader": [0, 0], "worker": [0, 0]}  # [trip onsets, ticks]
    rule_delays = {"leader": [], "worker": []}
    for traces in runs:
        for agent_id, tr in traces.items():
            if any(tr.silent[:WARMUP_TICKS]):
                continue
            torch.manual_seed(0)
            model = gru.train(tr.vectors[:WARMUP_TICKS])
            seq = tr.vectors
            for end in range(WARMUP_TICKS, len(seq) - gru.HORIZON_K + 1):
                window = seq[end - gru.SEQUENCE_LENGTH : end]
                label = seq[end + gru.HORIZON_K - 1][gru.TRUST_SCORE_INDEX]
                pred = gru.predict(model, window)
                errs.append(abs(pred.mean - label))
                naive.append(abs(window[-1][gru.TRUST_SCORE_INDEX] - label))
                covered.append(abs(pred.mean - label) <= 2 * pred.std)
            if agent_id not in COLLUDERS:
                preds = [gru.predict(model, seq[end - gru.SEQUENCE_LENGTH : end]) for end in range(WARMUP_TICKS, len(seq))]
                for role in rule_trips:
                    br = [
                        rules.evaluate_forecast(role, p.mean, 1.0 / max(p.std, 1e-3), p.std).action != "none"
                        for p in preds
                    ]
                    if agent_id == FAULTY:
                        hit = next((i for i, x in enumerate(br) if x), None)
                        if hit is not None and hit <= DETECT_WITHIN_TICKS:
                            rule_delays[role].append(hit * TICK_S)
                    else:
                        rule_trips[role][0] += sum(1 for i, x in enumerate(br) if x and (i == 0 or not br[i - 1]))
                        rule_trips[role][1] += len(br)
            if agent_id == FAULTY:
                thr = bayesian.ROLE_THRESHOLDS[tr.role]
                actual = next((i for i in range(WARMUP_TICKS, len(seq)) if tr.trust[i] < thr), None)
                forecast = None
                for end in range(WARMUP_TICKS, len(seq)):
                    p = gru.predict(model, seq[end - gru.SEQUENCE_LENGTH : end])
                    if p.mean < thr and gru.trend_confidence(p.std) > 2.0:
                        forecast = end
                        break
                if actual is not None and forecast is not None:
                    early.append((actual - forecast) * TICK_S)
    return {
        "gru_mae": round(statistics.fmean(errs), 4),
        "naive_mae": round(statistics.fmean(naive), 4),
        "beats_naive": statistics.fmean(errs) < statistics.fmean(naive),
        "2sigma_coverage": round(sum(covered) / len(covered), 3),
        "faulty_warning_lead_s(median)": statistics.median(early) if early else None,
        **{
            k: v
            for role in rule_trips
            for k, v in (
                (f"{role}_forecast_rule_faulty_caught", f"{len(rule_delays[role])}/{len(runs)}"),
                (f"{role}_forecast_rule_median_delay_s", statistics.median(rule_delays[role]) if rule_delays[role] else None),
                (
                    f"{role}_forecast_rule_healthy_trips_per_agent_hour",
                    round(rule_trips[role][0] / max(1, rule_trips[role][1] * TICK_S / 3600), 2),
                ),
            )
        },
    }


# ------------------------------------------------- C: anomaly ensemble ---
@dataclass
class AnomalyResult:
    risk: list[float]
    ae_flags: list[bool]
    if_flags: list[bool]
    errors: list[float]


def run_anomaly(tr: AgentTrace, legacy: bool = False) -> AnomalyResult:
    """Replays anomaly_detection/main.py on the same ~3-publications-per-tick
    stream the live service receives, then reports per-tick values (the
    worst reading within each tick). Legacy mode reproduces the pre-fix
    behaviour: undertrained AE, ratio risk, no gating, learn from every
    publication."""
    epochs, lr = (80, 1e-3) if legacy else (autoencoder.TRAIN_EPOCHS, autoencoder.TRAIN_LR)
    buffer, since, ae_model, iso, thr = [], 0, None, None, 0.0
    pers = autoencoder.AnomalyPersistence()
    last_buf = None
    n_ticks = len(tr.vectors)
    out = AnomalyResult([0.0] * n_ticks, [False] * n_ticks, [False] * n_ticks, [0.0] * n_ticks)
    for now_ts, v in tr.stream:
        tick = int(now_ts // TICK_S)
        if ae_model is None:
            risk, ae_flag, if_flag, err, confirmed = 0.0, False, False, 0.0, False
        else:
            err = autoencoder.reconstruction_error(ae_model, v)
            ae_flag = err > thr
            if_flag = isolation_forest.is_anomalous(iso, v)
            if legacy:
                raw = iso.decision_function([isolation_forest.project(v)])[0]
                risk, confirmed = max(min(1.0, err / thr), 1.0 / (1.0 + 2.718281828 ** (raw * 10))), False
            else:
                risk = max(autoencoder.normalize_for_fusion(err, thr), isolation_forest.normalize_for_fusion(iso, v))
                pers, confirmed = autoencoder.update_anomaly_persistence(pers, ae_flag or if_flag, now_ts=now_ts)
                risk = autoencoder.gate_risk(risk, confirmed)
        out.risk[tick] = max(out.risk[tick], risk)
        out.ae_flags[tick] |= ae_flag
        out.if_flags[tick] |= if_flag
        out.errors[tick] = max(out.errors[tick], err)

        if legacy:
            learn = True
        else:
            learn = autoencoder.should_buffer(confirmed, pers.first_hit_ts, now_ts) and autoencoder.due_for_buffer(last_buf, now_ts)
        if learn:
            last_buf = now_ts
            buffer = (buffer + [v])[-autoencoder.TRAINING_BUFFER_CAP:]
            since += 1
        if len(buffer) >= autoencoder.MIN_TRAINING_SAMPLES and (ae_model is None or since >= autoencoder.RETRAIN_EVERY):
            torch.manual_seed(tick)
            prof = autoencoder.train(buffer, epochs=epochs, lr=lr)
            ae_model, thr = prof.model, prof.threshold
            iso = isolation_forest.train(buffer, random_state=tick)
            since = 0
    return out


def eval_anomaly(runs: list[dict[str, AgentTrace]], legacy: bool) -> tuple[dict, dict]:
    healthy_iso_ticks = healthy_ticks = healthy_agents_ever = healthy_agents = 0
    ae_fp = if_fp = fault_ticks = ae_tp = if_tp = 0
    detected, delays = 0, []
    any_path, any_delays = 0, []
    errors_by_run = {}
    for r, traces in enumerate(runs):
        errors_by_run[r] = {}
        for agent_id, tr in traces.items():
            res = run_anomaly(tr, legacy=legacy)
            errors_by_run[r][agent_id] = res.errors
            scored = range(autoencoder.MIN_TRAINING_SAMPLES, len(tr.vectors))
            if agent_id == FAULTY:
                post = [res.risk[i] > ISOLATE for i in range(WARMUP_TICKS, len(tr.vectors))]
                hit = next((i for i, x in enumerate(post) if x), None)
                if hit is not None and hit <= DETECT_WITHIN_TICKS:
                    detected += 1
                    delays.append(hit * TICK_S)
                thr_t = bayesian.ROLE_THRESHOLDS[tr.role]
                acted = [post[i] or tr.trust[WARMUP_TICKS + i] < thr_t for i in range(len(post))]
                first = next((i for i, x in enumerate(acted) if x), None)
                if first is not None and first <= DETECT_WITHIN_TICKS:
                    any_path += 1
                    any_delays.append(first * TICK_S)
                fault_ticks += len(post)
                ae_tp += sum(res.ae_flags[WARMUP_TICKS:])
                if_tp += sum(res.if_flags[WARMUP_TICKS:])
            elif agent_id not in COLLUDERS:
                healthy_agents += 1
                iso_flags = [res.risk[i] > ISOLATE for i in scored]
                healthy_iso_ticks += sum(iso_flags)
                healthy_ticks += len(iso_flags)
                healthy_agents_ever += any(iso_flags)
                ae_fp += sum(res.ae_flags[i] for i in scored)
                if_fp += sum(res.if_flags[i] for i in scored)
    return (
        {
            "healthy_would_isolate_tick_rate": round(healthy_iso_ticks / max(1, healthy_ticks), 4),
            "healthy_agents_ever_isolated": f"{healthy_agents_ever}/{healthy_agents}",
            "faulty_isolated_within_2min": f"{detected}/{len(runs)}",
            "median_delay_s": statistics.median(delays) if delays else None,
            "PIPELINE_faulty_acted_on_within_2min": f"{any_path}/{len(runs)} (median {statistics.median(any_delays) if any_delays else None}s)",
            "ae_alone_tpr/fpr": f"{ae_tp / max(1, fault_ticks):.2f}/{ae_fp / max(1, healthy_ticks):.3f}",
            "if_alone_tpr/fpr": f"{if_tp / max(1, fault_ticks):.2f}/{if_fp / max(1, healthy_ticks):.3f}",
        },
        errors_by_run,
    )


# ------------------------------------------------------- D: collusion ---
def eval_collusion(runs: list[dict[str, AgentTrace]], errors_by_run: dict, use_task_graph: bool = True) -> dict:
    window_ticks = 6  # ANALYSIS_INTERVAL_S 30 / 5
    colluders_flagged, dep_flagged, innocent_flagged, innocent_pairs = 0, 0, 0, 0
    dep_key = tuple(sorted(DEPENDENCY))
    for r, traces in enumerate(runs):
        ids = sorted(traces)
        trackers = {pair: signals.PairTracker() for pair in itertools.combinations(ids, 2)}
        ever = {pair: False for pair in trackers}
        for end in range(window_ticks, TOTAL_TICKS + 1, window_ticks):
            lo = max(0, end - 120)
            hist = {
                a: [
                    signals.AgentSample(
                        ts=float(i), anomaly_error=errors_by_run[r][a][i],
                        feature_vector=dict(zip(autoencoder.FEATURE_ORDER, traces[a].vectors[i])),
                        comms_count=traces[a].comms[i], outcome_success=traces[a].outcome_success[i],
                        role=traces[a].role, current_task=None,
                    )
                    for i in range(lo, end)
                ]
                for a in ids
            }
            for pair in trackers:
                linked = use_task_graph and pair == dep_key
                scores = signals.compute_pair_signals(hist[pair[0]], hist[pair[1]], linked=linked)
                trackers[pair] = signals.update_persistence(trackers[pair], bool(scores and scores.is_elevated()))
                if end > WARMUP_TICKS and signals.is_persisted(trackers[pair]):
                    ever[pair] = True
        for pair, flagged in ever.items():
            if set(pair) == set(COLLUDERS):
                colluders_flagged += flagged
            elif pair == dep_key:
                dep_flagged += flagged
            else:
                innocent_pairs += 1
                innocent_flagged += flagged
    return {
        "colluding_pair_flagged": f"{colluders_flagged}/{len(runs)}",
        "legit_dependency_pair_flagged": f"{dep_flagged}/{len(runs)}",
        "other_innocent_pairs_flagged": f"{innocent_flagged}/{innocent_pairs}",
    }


# ---------------------------------------------------------- E: FedAvg ---
def eval_fedavg(runs: list[dict[str, AgentTrace]], shared_init: bool) -> dict:
    ratios = []
    for r, traces in enumerate(runs):
        locals_, pooled = [], []
        for agent_id, tr in traces.items():
            normal = tr.vectors[:WARMUP_TICKS]
            pooled += tr.vectors[WARMUP_TICKS - 8 : WARMUP_TICKS]
            if shared_init:
                locals_.append(autoencoder.train(normal[:40]).model)  # production path: new_model()
            else:
                seed = 1000 + len(locals_)
                saved = autoencoder.new_model
                autoencoder.new_model = lambda seed=seed: (torch.manual_seed(seed), autoencoder.Autoencoder())[1]
                try:
                    locals_.append(autoencoder.train(normal[:40]).model)
                finally:
                    autoencoder.new_model = saved
        merged = autoencoder.state_dict_from_json(
            fedavg.fedavg([autoencoder.state_dict_to_json(m) for m in locals_])
        )
        def err(m):
            return statistics.fmean(autoencoder.reconstruction_error(m, v) for v in pooled)
        ratios.append(err(merged) / statistics.fmean(err(m) for m in locals_))
    return {"merged_error / mean_local_error": round(statistics.fmean(ratios), 2)}


# -------------------------------------------------------------- main ---
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-legacy", action="store_true")
    args = ap.parse_args()

    t = time.time()
    runs = [simulate(seed) for seed in range(args.seeds)]
    report = {"A_bayesian": eval_bayesian(runs), "B_gru": eval_gru(runs)}
    report["C_anomaly"], errors = eval_anomaly(runs, legacy=False)
    if not args.skip_legacy:
        report["C_anomaly_LEGACY"], _ = eval_anomaly(runs, legacy=True)
    report["D_collusion"] = eval_collusion(runs, errors, use_task_graph=True)
    report["D_collusion_no_task_graph"] = eval_collusion(runs, errors, use_task_graph=False)
    report["E_fedavg_independent_init"] = eval_fedavg(runs, shared_init=False)
    report["E_fedavg_shared_init"] = eval_fedavg(runs, shared_init=True)

    for section, metrics in report.items():
        print(f"\n[{section}]")
        for k, v in metrics.items():
            print(f"  {k:<36} {v}")
    print(f"\n{args.seeds} seeds, {TOTAL_TICKS} ticks each, {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
