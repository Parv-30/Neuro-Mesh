# Past incident: retry storm (message_flood)

## Summary
agent-worker-3 sent about 30 messages per tick for several minutes against a peer median of 2, and receivers answered with RATE_LIMITED. Memory and dependency latency were normal. Root cause: a retry loop without backoff.
