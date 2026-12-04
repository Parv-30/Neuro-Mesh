from datetime import datetime, timedelta, timezone

import reviews

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_group_key_is_order_independent():
    assert reviews.group_key(["b", "a"]) == reviews.group_key(["a", "b"]) == "a|b"


def test_new_group_may_be_flagged():
    assert reviews.may_flag(None, None, NOW)


def test_pending_group_respects_cooldown():
    recent = NOW - timedelta(seconds=reviews.GROUP_COOLDOWN_S - 1)
    old = NOW - timedelta(seconds=reviews.GROUP_COOLDOWN_S + 1)
    assert not reviews.may_flag("pending", recent, NOW)
    assert reviews.may_flag("pending", old, NOW)


def test_dismissed_group_suppressed_for_longer():
    after_cooldown = NOW - timedelta(seconds=reviews.GROUP_COOLDOWN_S + 1)
    assert not reviews.may_flag("dismissed", after_cooldown, NOW)
    assert reviews.may_flag("dismissed", NOW - timedelta(seconds=reviews.DISMISS_SUPPRESS_S + 1), NOW)


def test_only_pending_reviews_can_be_decided():
    assert reviews.can_decide("pending")
    assert not reviews.can_decide("approved")
    assert not reviews.can_decide("dismissed")
