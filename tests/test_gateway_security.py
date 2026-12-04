import security


def test_parse_keys_ignores_blanks():
    assert security.parse_keys(" a, ,b ,") == frozenset({"a", "b"})
    assert security.parse_keys(None) == frozenset()


def test_key_validation():
    keys = security.parse_keys("alpha,beta")
    assert security.is_valid_key("beta", keys)
    assert not security.is_valid_key("gamma", keys)
    assert not security.is_valid_key(None, keys)
    assert not security.is_valid_key("", keys)


def test_no_keys_configured_rejects_everything():
    assert not security.is_valid_key("anything", frozenset())


def test_rate_limiter_allows_burst_then_blocks():
    rl = security.RateLimiter(rate_per_min=60, burst=3)
    assert [rl.check("k", now=0.0)[0] for _ in range(3)] == [True, True, True]
    allowed, retry = rl.check("k", now=0.0)
    assert not allowed and 0 < retry <= 1.0


def test_rate_limiter_refills_over_time():
    rl = security.RateLimiter(rate_per_min=60, burst=1)
    assert rl.check("k", now=0.0)[0]
    assert not rl.check("k", now=0.5)[0]
    assert rl.check("k", now=1.6)[0]


def test_rate_limits_are_per_key():
    rl = security.RateLimiter(rate_per_min=60, burst=1)
    assert rl.check("a", now=0.0)[0]
    assert rl.check("b", now=0.0)[0]
    assert not rl.check("a", now=0.0)[0]
