import selection


def test_picks_highest_qualified_candidate():
    assert selection.choose_new_leader({"a": 0.7, "b": 0.9, "c": 0.66}, vacated=False) == "b"


def test_underperforming_leader_kept_when_nobody_qualifies():
    # swapping in a 0.6 worker would just fail the 0.65 leader check next tick
    assert selection.choose_new_leader({"a": 0.6, "b": 0.55}, vacated=False) is None


def test_vacated_seat_filled_even_below_threshold():
    assert selection.choose_new_leader({"a": 0.6, "b": 0.55}, vacated=True) == "a"


def test_no_candidates():
    assert selection.choose_new_leader({}, vacated=True) is None


def test_threshold_is_inclusive():
    assert selection.choose_new_leader({"a": 0.65}, vacated=False) == "a"
