# Slow dependency

## Symptoms
An agent's response latency rises because something it calls is slow. The tell-tale metric is dependency latency: healthy agents see about 40 ms, a slow dependency pushes it to several hundred ms or more. Failed tasks carry UPSTREAM_TIMEOUT. Memory and message volume stay normal.

## How to confirm
Compare dependency latency with peers (compare_peers). A slow dependency shows a large ratio (often 10x or more) on dependency latency, and response latency rises by roughly the same amount. Several UPSTREAM_TIMEOUT errors in a row matter; one or two on their own are normal background noise.

## Often confused with
A memory leak also raises latency, but through garbage-collection pauses: memory climbs first and dependency latency stays flat. A bad config can cause timeouts if it points the agent at the wrong endpoint; check for a recent config change to this agent.

## Response
The agent itself is usually healthy. Route around the dependency or wait for it to recover; isolating the agent rarely helps.
