# Past incident: routing config pushed to one worker (bad_config)

## Summary
Ninety seconds after config rev 31 was applied to agent-worker-2, it started failing with CONFIG_INVALID on over half its tasks while latency stayed at 120 ms. Other workers did not get the change and stayed healthy. Rolled back rev 31; failures stopped.
