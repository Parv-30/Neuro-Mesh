"""Explicit, inspectable rule table (system doc §4.7) -- deliberately not a
black box. M1 only implements the two trust-threshold rules; security_flag
and collusion_flag branches are added in M2/M5 per the build plan.
"""
import math
from dataclasses import dataclass

LEADER_THRESHOLD = 0.65
WORKER_THRESHOLD = 0.45

# Trust rules fire on the Beta posterior, not just its mean: act only when
# P(true trust < threshold) >= BREACH_CONFIDENCE. A healthy agent's mean
# trust dips below the 0.65 leader bar ~5% of the time (one weighted
# failure does it), and every agent STARTS below it (Beta(1,1) = 0.5), so
# comparing the mean demoted healthy leaders several times an hour and at
# startup. A faulty agent's posterior sits far below either bar, so it is
# still caught -- see benchmark/ml_scorecard.txt, section A. Demoting a
# leader is disruptive, so it needs more certainty than redistributing a
# worker's tasks. Tuned on the simulator: 0 healthy breaches per hour for
# both roles, faulty agent caught in a median 55s (leader) / 80s (worker).
BREACH_CONFIDENCE = {"leader": 0.98, "worker": 0.70}

# ...only once there is real evidence, and only when the breach persists.
# A critical failure counts 3x, so a healthy agent with 3 unlucky failures
# among its first 6 tasks reads as Beta(4, 7): a "98% confident" breach --
# seen live demoting a healthy leader 45s after startup. Monte Carlo over
# 3,000 simulated agents (92% success), per 10 minutes:
#   evidence >= 8, 1 reading:  healthy leader demoted 6.1%, worker 6.6%
#   evidence >= 20, 3 readings: healthy leader demoted 0.5%, worker 0.3%
# while an agent that goes faulty is still caught 99% of the time, ~15s
# later (median 65s leader / 95s worker). A steady agent sits near 33.
MIN_EVIDENCE = 20.0
BREACH_PERSISTENCE = 3  # consecutive confident trust readings (~15s)


def persisted(streaks: dict, key: str, action: str, needed: int = BREACH_PERSISTENCE) -> bool:
    """Consecutive readings per key (an agent) that called for the same
    action; True once `needed` in a row. A clear reading ("none") or a
    different action restarts the count."""
    prev_action, count = streaks.get(key, ("none", 0))
    count = count + 1 if action != "none" and action == prev_action else (1 if action != "none" else 0)
    streaks[key] = (action, count)
    return action != "none" and count >= needed


def prob_below(alpha: float, beta: float, threshold: float) -> float:
    """P(trust < threshold) under Beta(alpha, beta), normal approximation
    (no scipy in the service image; accurate enough at these sizes)."""
    total = alpha + beta
    mean = alpha / total
    std = math.sqrt(alpha * beta / (total * total * (total + 1)))
    return 0.5 * (1 + math.erf((threshold - mean) / (std * math.sqrt(2))))


# must match security_monitoring/rules.py::ISOLATION_THRESHOLD -- that
# service is the source of truth for the security scoring, this is just
# the decision boundary the engine reacts to
SECURITY_ISOLATION_THRESHOLD = 0.7

# ML doc §5 fusion layer: trend_confidence = 1/predicted_std, gated so a
# wide/uncertain forecast never fires the predictive path on its own
MIN_TREND_CONFIDENCE = 2.0


@dataclass
class Decision:
    action: str
    rule: str


def evaluate(role: str, trust_score: float, alpha: float | None = None, beta: float | None = None) -> Decision:
    """Trust-threshold rules. With the Beta posterior (alpha, beta) the
    breach must also be confident (see BREACH_CONFIDENCE); without it
    (legacy callers) the posterior mean alone is compared."""

    def breached(threshold: float) -> bool:
        if trust_score >= threshold:
            return False
        if alpha is None or beta is None:
            return True
        if alpha + beta < MIN_EVIDENCE:
            return False
        return prob_below(alpha, beta, threshold) >= BREACH_CONFIDENCE[role]

    if role == "leader" and breached(LEADER_THRESHOLD):
        return Decision(
            action="reassign_leader",
            rule=f"P(trust < leader_threshold({LEADER_THRESHOLD})) >= {BREACH_CONFIDENCE['leader']} AND role == leader",
        )
    if role == "worker" and breached(WORKER_THRESHOLD):
        return Decision(
            action="redistribute_tasks",
            rule=f"P(trust < worker_threshold({WORKER_THRESHOLD})) >= {BREACH_CONFIDENCE['worker']} AND role == worker",
        )
    return Decision(action="none", rule="no threshold breached")


def evaluate_security(combined_risk: float) -> Decision:
    """security_flag == True -> isolate immediately (system doc §4.7).
    Security flags bypass the slower trust-decay path entirely -- this is
    evaluated independently of trust score, not merged into evaluate().
    """
    if combined_risk > SECURITY_ISOLATION_THRESHOLD:
        return Decision(
            action="isolate",
            rule=f"combined_security_risk > isolation_threshold({SECURITY_ISOLATION_THRESHOLD})",
        )
    return Decision(action="none", rule="security risk below isolation threshold")


def forecast_prob_below(predicted_mean: float, predicted_std: float, threshold: float) -> float:
    """P(future trust < threshold) under the forecaster's own distribution.
    The GRU is trained with a Laplace likelihood (std = sqrt(2) * scale),
    so this is the Laplace CDF."""
    b = max(predicted_std, 1e-6) / math.sqrt(2.0)
    z = (threshold - predicted_mean) / b
    return 1.0 - 0.5 * math.exp(-z) if z >= 0 else 0.5 * math.exp(z)


def evaluate_forecast(
    role: str, predicted_mean: float, trend_confidence: float, predicted_std: float | None = None
) -> Decision:
    """ML doc §5 fusion layer: predicted trust trend crossing the same
    role threshold as evaluate() -- but only acted on when the forecast is
    confident enough (trend_confidence > MIN_TREND_CONFIDENCE), so the
    Decision Engine doesn't act on a low-confidence forecast (ML doc §3).
    This is a predictive, EARLIER-warning path alongside evaluate()'s
    reactive one -- both can fire the same actions.

    With predicted_std, the crossing must also be as certain as the
    reactive rule requires (BREACH_CONFIDENCE): trend_confidence > 2 only
    means std < 0.5, which nearly every forecast satisfies, so on its own
    it let a forecast mean a hair under 0.65 demote a healthy leader.
    """
    if trend_confidence <= MIN_TREND_CONFIDENCE:
        return Decision(action="none", rule="forecast confidence below min_confidence")

    def breached(threshold: float) -> bool:
        if predicted_mean >= threshold:
            return False
        if predicted_std is None:
            return True
        return forecast_prob_below(predicted_mean, predicted_std, threshold) >= BREACH_CONFIDENCE[role]

    if role == "leader" and breached(LEADER_THRESHOLD):
        return Decision(
            action="reassign_leader",
            rule=f"P(predicted trust < leader_threshold({LEADER_THRESHOLD})) >= {BREACH_CONFIDENCE['leader']} AND role == leader AND trend_confidence > {MIN_TREND_CONFIDENCE}",
        )
    if role == "worker" and breached(WORKER_THRESHOLD):
        return Decision(
            action="redistribute_tasks",
            rule=f"P(predicted trust < worker_threshold({WORKER_THRESHOLD})) >= {BREACH_CONFIDENCE['worker']} AND role == worker AND trend_confidence > {MIN_TREND_CONFIDENCE}",
        )
    return Decision(action="none", rule="predicted trust trend above threshold")
