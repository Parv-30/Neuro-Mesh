# Past incident: payment worker timeouts (slow_dependency)

## Summary
agent-worker-7 failed a third of its tasks with UPSTREAM_TIMEOUT. Dependency latency was about 1.1 s against a peer median of 38 ms; memory was flat. Root cause: the shared ledger store it calls was saturated. A config change to a different agent two minutes earlier was a red herring.
