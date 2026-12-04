# Incident triage

## Order of checks
1. What did the mesh flag (get_signals)? Anomaly, security, missed heartbeats, collusion, decisions.
2. The agent's own metrics and error codes (get_metrics).
3. The same numbers against peers (compare_peers): a fault is a deviation, not an absolute value.
4. Recent changes (get_changes).
5. Trust and security history when the cause is still open.

## Keep alternatives open
Hold at least two hypotheses until the evidence rules one out. Most symptoms (high latency, failures) fit more than one cause; the separating evidence is usually one specific metric (dependency latency, memory trend, message volume, liveness).

## Generic degradation
An agent with high latency, high resource use, many failures with mixed codes and security flags, but no single dominant signature, does not match a specific cause. Report unknown and describe the symptoms.
