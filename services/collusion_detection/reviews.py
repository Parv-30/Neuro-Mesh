"""Pure rules for the collusion review queue (cooldowns after a flag or a
dismissal). Kept free of DB/bus code so it is cheap to unit test."""
from datetime import datetime, timedelta

GROUP_COOLDOWN_S = 180  # don't re-flag an unchanged, still-pending group every window
DISMISS_SUPPRESS_S = 1800  # an operator said "not collusion": stay quiet for 30 minutes


def group_key(group: list[str]) -> str:
    return "|".join(sorted(group))


def may_flag(last_status: str | None, last_event_at: datetime | None, now: datetime) -> bool:
    """last_status/last_event_at describe the most recent review for this
    exact group: when it was flagged (pending/approved) or decided (dismissed)."""
    if last_status is None or last_event_at is None:
        return True
    if last_status == "pending":
        return now - last_event_at >= timedelta(seconds=GROUP_COOLDOWN_S)
    # dismissed ("not collusion") or approved (already isolated on an
    # operator hold): stay quiet for a while after the decision
    return now - last_event_at >= timedelta(seconds=DISMISS_SUPPRESS_S)


def can_decide(status: str) -> bool:
    return status == "pending"
