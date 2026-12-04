# Past incident: worker vanished (silent_crash)

## Summary
agent-worker-1 reported one failed task with PROCESS_EXIT and then nothing: no heartbeats, outcomes or metrics. Its metrics just before were normal. Root cause: a segfault in a native library; the process did not restart on its own.
