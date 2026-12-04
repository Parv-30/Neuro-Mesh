# Error code glossary

## Codes and what they usually mean
- TRANSIENT_ERROR: background noise on healthy agents.
- UPSTREAM_TIMEOUT: a call to a dependency timed out. Sustained = slow dependency; occasional = noise.
- OOM_KILLED: the process ran out of memory. Points to a memory leak.
- PROCESS_RESTART: the process was killed and restarted (often after OOM).
- PROCESS_EXIT: the process exited. If the agent then goes silent, a silent crash.
- CONFIG_INVALID: the agent's configuration is wrong. Points to a bad config change.
- RATE_LIMITED: receivers are pushing back on message volume. Points to a message flood.
- VALIDATION_ERROR: bad input; usually noise.

## Reading codes
Look at the dominant code and whether it is sustained. One or two of any code is not evidence of a fault.
