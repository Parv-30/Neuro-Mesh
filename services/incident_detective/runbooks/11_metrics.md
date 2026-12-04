# Metrics reference

## Healthy ranges in this mesh
- response latency: about 120 ms (± 15)
- dependency latency: about 40 ms
- memory: wanders around 45%, no trend
- messages per tick: 0-3 (a few more on agents in a declared pipeline)
- resource use: about 40%
- task failures: about 8%

## Trust and security
Trust is a Bayesian score from task outcomes; leaders need 0.65, workers 0.45. Trust explains that an agent is failing, not why. The security score rises on rule hits (flooding, replay, silent agent, impossible transitions); the rules that fired are evidence of a cause.
