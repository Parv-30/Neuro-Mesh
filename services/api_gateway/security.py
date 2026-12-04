"""API-key auth and per-key rate limiting for the gateway. Pure logic, no
FastAPI imports, so it is cheap to unit test.

Keys come from GATEWAY_API_KEYS (comma-separated) and are sent in the
X-API-Key header. Rate limiting is a token bucket per key: RATE_PER_MIN
tokens refill per minute, up to BURST at once.
"""
import hmac
import time
from dataclasses import dataclass, field

DEFAULT_RATE_PER_MIN = 120
DEFAULT_BURST = 30


def parse_keys(raw: str | None) -> frozenset[str]:
    return frozenset(k.strip() for k in (raw or "").split(",") if k.strip())


def is_valid_key(presented: str | None, keys: frozenset[str]) -> bool:
    """Constant-time comparison against every configured key."""
    if not presented:
        return False
    return any(hmac.compare_digest(presented, k) for k in keys)


@dataclass
class _Bucket:
    tokens: float
    updated: float


@dataclass
class RateLimiter:
    rate_per_min: float = DEFAULT_RATE_PER_MIN
    burst: float = DEFAULT_BURST
    _buckets: dict[str, _Bucket] = field(default_factory=dict)

    def check(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.monotonic() if now is None else now
        rate_per_s = self.rate_per_min / 60.0
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = _Bucket(tokens=self.burst, updated=now)
        bucket.tokens = min(self.burst, bucket.tokens + (now - bucket.updated) * rate_per_s)
        bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0.0
        return False, (1.0 - bucket.tokens) / rate_per_s
