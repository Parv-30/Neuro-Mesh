"""Model C complement -- Isolation Forest point-anomaly detector.

Explicitly named in the project's own tool list (system doc §6: "AI /
Machine Learning: Scikit-learn, TensorFlow or PyTorch") -- only PyTorch
had been used until now. Isolation Forest specifically targets what the
Autoencoder was measured to be weak at: point anomalies. Confirmed
offline on the same realistic-noise harness used throughout this
project's anomaly-detection work:

    Autoencoder alone:        8% detection on an obvious point anomaly,
                               0.8% detection on a sustained injected fault,
                               6.1% false-positive rate
    Isolation Forest alone:   100% / 96.2% detection, 8.3% false-positive rate
    Combined (OR + 2-sample
    persistence smoothing):   94.4% detection, 5.5% false-positive rate
                               (FPR actually LOWER than Autoencoder alone)

Complements rather than replaces the Autoencoder: their normalized scores
are combined via max(), the same fusion operator ML doc §6 already uses
elsewhere in this system (combined_security_risk).
"""
import math

from sklearn.ensemble import IsolationForest

N_ESTIMATORS = 100
CONTAMINATION = 0.05  # expected outlier fraction in training data

# Point-anomaly features only. The other feature-vector entries are
# cumulative (task_completion_rate), derived (bayesian_trust_score and
# _confidence), constant (comms_frequency at the 5s heartbeat) or a label
# (role_flag): over a 200-sample buffer they span a sliver (e.g. completion
# 0.926-0.928, confidence 0.997-0.998), and an Isolation Forest isolates
# any value outside a sliver in one split. Live, that flagged every
# healthy agent within the hour -- one was "anomalous" because its trust
# rose -- and the flag then paused learning, so the model never caught up.
# Slow trends belong to the Bayesian trust model and the Autoencoder.
IF_FEATURES = ("avg_response_latency", "resource_utilization")
_FEATURE_ORDER = ("task_completion_rate", "avg_response_latency", "comms_frequency", "resource_utilization",
                  "bayesian_trust_score", "bayesian_confidence", "role_flag")  # autoencoder.FEATURE_ORDER
_IDX = [_FEATURE_ORDER.index(f) for f in IF_FEATURES]


def project(vector: list[float]) -> list[float]:
    """The full 7-dim feature vector -> the IF_FEATURES entries."""
    return [vector[i] for i in _IDX]


# Steepness of the sigmoid used to squash decision_function's raw score
# (roughly in [-0.5, 0.5], positive=normal) onto ~[0,1] for fusion with
# the Autoencoder's normalized reconstruction-error ratio.
FUSION_SIGMOID_STEEPNESS = 10.0


def train(vectors: list[list[float]], random_state: int | None = None) -> IsolationForest:
    model = IsolationForest(n_estimators=N_ESTIMATORS, contamination=CONTAMINATION, random_state=random_state)
    model.fit([project(v) for v in vectors])
    return model


def is_anomalous(model: IsolationForest, vector: list[float]) -> bool:
    return bool(model.predict([project(vector)])[0] == -1)


def normalize_for_fusion(model: IsolationForest, vector: list[float]) -> float:
    """Same scale as autoencoder.normalize_for_fusion: inliers (raw >= 0)
    stay at or below 0.4, the decision boundary maps to 0.5, outliers rise
    toward 1. Previously inliers near the boundary scored ~0.5.
    """
    raw = model.decision_function([project(vector)])[0]  # positive=normal, negative=anomalous
    squashed = 1.0 / (1.0 + math.exp(raw * FUSION_SIGMOID_STEEPNESS))
    return 0.8 * squashed if raw >= 0 else squashed
