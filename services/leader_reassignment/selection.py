"""Pure leader-selection logic, kept separate from the event-bus wiring so
it is cheap to unit test.

Bug this fixes: the old code promoted the highest-trust worker even when
that worker was below the leader threshold. decision_engine holds leaders
to a stricter bar (0.65) than workers (0.45), so a worker sitting at 0.55
was healthy one second and "failing leader" the next. That fired another
reassign_leader straight away, and the leadership kept hopping between agents.
"""

# must match decision_engine/rules.py::LEADER_THRESHOLD
LEADER_THRESHOLD = 0.65


def choose_new_leader(candidates: dict[str, float], vacated: bool) -> str | None:
    """candidates: agent_id -> current trust score (active workers only).

    - Prefer the highest-trust candidate that meets the leader threshold.
    - If none qualifies and the leader seat is genuinely empty (the old
      leader was isolated), promote the best available anyway -- a team
      with no leader is worse than one with a below-bar leader.
    - If none qualifies and the current leader is merely under-performing
      (still active), keep it: swapping in someone who would fail the same
      check just moves the problem and restarts the flapping.
    """
    if not candidates:
        return None
    best_id = max(candidates, key=lambda a: (candidates[a], a))
    if candidates[best_id] >= LEADER_THRESHOLD:
        return best_id
    return best_id if vacated else None
