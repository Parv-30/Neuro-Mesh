"""Rule engine, ML doc §6. Pure functions so they're cheap to unit test.

Only rules backed by data our current event schema can actually produce are
implemented for real:
  - silent_agent       <- AgentMissedHeartbeat (agent_registry's own monitor)
  - message_flooding   <- AgentMetricsSample.comms_count, summed over a
                           short window
  - resource_spike     <- AgentMetricsSample.resource_utilization_pct vs.
                           this agent's own recent baseline
  - security_flagged_outcome <- AgentTaskOutcome(outcome="security_flagged"),
                           standing in for spoofed_identity/task_contradiction
                           (docs' rules for those need message signatures /
                           downstream task verification we don't simulate)

replay_attack, impossible_transition, and leader_override_abuse need
message-hash / task-state-machine / command-authorization data this system
doesn't produce yet -- deliberately not implemented rather than faked.
collusion_signal is explicitly deferred to M5 per the build plan.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta

# base_weight table, ML doc §6 (spoofed_identity's weight reused for our
# security_flagged_outcome stand-in -- same severity class: an explicit,
# high-confidence signal rather than a statistical inference)
BASE_WEIGHTS = {
    "message_flooding": 2.0,
    "silent_agent": 1.0,
    "resource_spike": 2.0,
    "security_flagged_outcome": 5.0,
}

RECENCY_WINDOW_S = 60.0
SECURITY_SCORE_CAP = 10.0

MESSAGE_FLOOD_WINDOW_S = 10.0
ROLE_MSG_THRESHOLD = {"leader": 30, "worker": 20}

RESOURCE_SPIKE_MULTIPLIER = 2.0
RESOURCE_SPIKE_MIN_SAMPLES = 5

ISOLATION_THRESHOLD = 0.7
WATCH_THRESHOLD = 0.4


def recency_multiplier(age_s: float, window_s: float = RECENCY_WINDOW_S) -> float:
    """Older events within the window count for less -- a rule hit from 55
    seconds ago shouldn't weigh the same as one from this instant.
    """
    return max(0.3, 1.0 - age_s / window_s)


def severity(rule_type: str, age_s: float) -> float:
    return BASE_WEIGHTS[rule_type] * recency_multiplier(age_s)


def security_score(events: list[dict], now: datetime, window_s: float = RECENCY_WINDOW_S) -> float:
    total = 0.0
    for e in events:
        ts = e["ts"] if isinstance(e["ts"], datetime) else datetime.fromisoformat(e["ts"])
        age = (now - ts).total_seconds()
        if age > window_s or age < 0:
            continue
        total += severity(e["rule_type"], age)
    return min(total, SECURITY_SCORE_CAP)


def combined_security_risk(security_score_value: float, reconstruction_error_normalized: float = 0.0) -> float:
    """ML doc §6: max(normalize(security_score), normalize(reconstruction_error)).
    The autoencoder term (from anomaly_detection, M3) is 0.0 for an agent
    whose autoencoder hasn't trained yet.
    """
    return max(security_score_value / SECURITY_SCORE_CAP, reconstruction_error_normalized)


def normalize_reconstruction_error(error: float, threshold: float) -> float:
    """Scale an autoencoder reconstruction error against this agent's own
    fitted threshold onto ~[0,1] -- must match
    anomaly_detection/autoencoder.py::normalize_for_fusion, kept as a
    separate copy since services don't share code beyond neurotrust_common.
    """
    if threshold <= 0:
        return 0.0
    return min(1.0, error / threshold)


def check_resource_spike(latest: float, prior_samples: list[float]) -> bool:
    """Sudden deviation from THIS agent's own recent baseline, not a global
    threshold (system doc §4.3) -- and 'sudden', not a sustained shift, so
    we compare against the max of samples BEFORE this one.
    """
    if len(prior_samples) < RESOURCE_SPIKE_MIN_SAMPLES:
        return False
    baseline_max = max(prior_samples)
    return baseline_max > 0 and latest > baseline_max * RESOURCE_SPIKE_MULTIPLIER


def check_message_flooding(comms_samples: list[tuple[datetime, int]], role: str, now: datetime) -> bool:
    cutoff = now - timedelta(seconds=MESSAGE_FLOOD_WINDOW_S)
    total = sum(count for ts, count in comms_samples if ts > cutoff)
    threshold = ROLE_MSG_THRESHOLD.get(role, ROLE_MSG_THRESHOLD["worker"])
    return total > threshold


@dataclass
class RiskBand:
    isolate: bool
    watch: bool


def classify_risk(combined_risk: float) -> RiskBand:
    return RiskBand(
        isolate=combined_risk > ISOLATION_THRESHOLD,
        watch=not (combined_risk > ISOLATION_THRESHOLD) and combined_risk > WATCH_THRESHOLD,
    )
