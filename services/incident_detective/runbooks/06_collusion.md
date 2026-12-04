# Collusion between agents

## Symptoms
Two or more agents behave in lock-step: synchronised message bursts, identical task outcomes at the same time, correlated resource shifts. Collusion detection flags the group after the pattern persists for several windows.

## How to confirm
The collusion flag itself plus per-agent evidence: bursts in both agents' message counts at the same times, and outcome corroboration. Agents that legitimately depend on each other (a declared task-graph edge) also correlate; detection subtracts a baseline for those.

## Response
Collusion is never acted on automatically. An operator reviews the group and approves or dismisses the review on the dashboard.
