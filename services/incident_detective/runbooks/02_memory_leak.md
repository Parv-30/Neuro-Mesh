# Memory leak

## Symptoms
Memory usage climbs steadily instead of wandering around a baseline (healthy agents sit near 45%). As it passes about 70%, latency rises with garbage-collection pauses; past about 85% tasks start failing with OOM_KILLED. When it hits the limit the process is killed and restarts (PROCESS_RESTART), memory drops back, and the climb starts again: a sawtooth.

## How to confirm
Two things together: memory clearly above the peer median (a leak sits well above the ~45% healthy baseline, at 1.2x peers or more) and a steep upward trend. A trend alone is not enough: over a two-minute window healthy agents wander by up to about ±6 %/min, so a modest slope on its own proves nothing. OOM_KILLED or PROCESS_RESTART error codes confirm it. Dependency latency stays normal.

## Often confused with
A slow dependency (latency up, but dependency latency is the cause and memory is flat). A brief resource spike (a single high reading that does not persist).

## Response
Restart buys time but the climb repeats. Capture the build or change that introduced it.
