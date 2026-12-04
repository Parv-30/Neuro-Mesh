import rules


def test_leader_below_threshold_triggers_reassignment():
    decision = rules.evaluate("leader", 0.5)
    assert decision.action == "reassign_leader"


def test_leader_above_threshold_no_action():
    decision = rules.evaluate("leader", 0.9)
    assert decision.action == "none"


def test_worker_below_threshold_triggers_redistribution():
    decision = rules.evaluate("worker", 0.3)
    assert decision.action == "redistribute_tasks"


def test_worker_above_threshold_no_action():
    decision = rules.evaluate("worker", 0.9)
    assert decision.action == "none"


def test_worker_between_worker_and_leader_threshold_is_fine():
    # 0.5 would fail a leader but a worker is only held to 0.45
    decision = rules.evaluate("worker", 0.5)
    assert decision.action == "none"


def test_security_risk_above_isolation_threshold_isolates():
    decision = rules.evaluate_security(0.9)
    assert decision.action == "isolate"


def test_security_risk_below_isolation_threshold_no_action():
    decision = rules.evaluate_security(0.3)
    assert decision.action == "none"


def test_forecast_low_confidence_no_action_even_below_threshold():
    decision = rules.evaluate_forecast("worker", 0.1, trend_confidence=1.0)
    assert decision.action == "none"


def test_forecast_confident_declining_leader_triggers_reassignment():
    decision = rules.evaluate_forecast("leader", 0.5, trend_confidence=5.0)
    assert decision.action == "reassign_leader"


def test_forecast_confident_declining_worker_triggers_redistribution():
    decision = rules.evaluate_forecast("worker", 0.3, trend_confidence=5.0)
    assert decision.action == "redistribute_tasks"


def test_forecast_confident_but_above_threshold_no_action():
    decision = rules.evaluate_forecast("worker", 0.9, trend_confidence=5.0)
    assert decision.action == "none"


def test_prior_alone_is_not_a_confident_leader_breach():
    # every agent starts at Beta(1,1) = 0.5, below the leader bar; with no
    # evidence that must not demote the leader
    assert rules.evaluate("leader", 0.5, alpha=1.0, beta=1.0).action == "none"


def test_healthy_dip_below_leader_bar_is_not_confident():
    # ~33 effective observations at mean 0.6: below 0.65 but not certain
    assert rules.evaluate("leader", 0.6, alpha=20.0, beta=13.3).action == "none"


def test_faulty_leader_is_a_confident_breach():
    decision = rules.evaluate("leader", 0.2, alpha=6.0, beta=24.0)
    assert decision.action == "reassign_leader"
    assert "P(trust <" in decision.rule


def test_faulty_worker_is_a_confident_breach():
    assert rules.evaluate("worker", 0.2, alpha=6.0, beta=24.0).action == "redistribute_tasks"


def test_prob_below_is_monotonic_in_evidence():
    weak = rules.prob_below(3.0, 2.0, 0.65)  # mean 0.6, little evidence
    strong = rules.prob_below(30.0, 20.0, 0.65)  # mean 0.6, lots of evidence
    assert 0.5 < weak < strong < 1.0


def test_forecast_just_under_leader_bar_is_not_confident():
    # mean 0.64, std 0.05: barely under 0.65 -- old rule demoted on this
    assert rules.evaluate_forecast("leader", 0.64, 1 / 0.05, predicted_std=0.05).action == "none"


def test_confident_forecast_breach_fires():
    assert rules.evaluate_forecast("leader", 0.3, 1 / 0.05, predicted_std=0.05).action == "reassign_leader"


def test_forecast_prob_below_is_a_cdf():
    assert rules.forecast_prob_below(0.5, 0.1, 0.5) == 0.5
    assert rules.forecast_prob_below(0.2, 0.1, 0.65) > 0.99
    assert rules.forecast_prob_below(0.9, 0.1, 0.65) < 0.02  # Laplace tails are fat


def test_too_little_evidence_never_breaches():
    # one success + one critical failure: P(trust < 0.45) = 0.74, but only
    # ~2 real observations -- seen redistributing healthy workers at startup
    assert rules.evaluate("worker", 1 / 3, alpha=2.0, beta=4.0).action == "none"
    assert rules.evaluate("worker", 0.2, alpha=1.0, beta=4.0).action == "none"


def test_breach_must_persist_and_a_clear_reading_resets_it():
    streaks = {}
    assert not rules.persisted(streaks, "a", "reassign_leader")
    assert not rules.persisted(streaks, "a", "reassign_leader")
    assert not rules.persisted(streaks, "a", "none")  # clear reading resets
    assert not rules.persisted(streaks, "a", "reassign_leader")
    assert not rules.persisted(streaks, "a", "reassign_leader")
    assert rules.persisted(streaks, "a", "reassign_leader")


def test_streaks_are_per_agent_and_per_action():
    streaks = {}
    for _ in range(2):
        rules.persisted(streaks, "a", "redistribute_tasks")
    assert not rules.persisted(streaks, "a", "reassign_leader")  # different action restarts
    assert not rules.persisted(streaks, "b", "redistribute_tasks")


def test_startup_bad_luck_is_below_the_evidence_floor():
    # live case: healthy leader, 3 critical failures in its first 6 tasks
    assert rules.evaluate("leader", 4 / 11, alpha=4.0, beta=7.0).action == "none"
