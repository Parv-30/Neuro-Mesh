# Bad configuration change

## Symptoms
Shortly after a config change is applied to an agent, its tasks start failing with CONFIG_INVALID. Latency, memory and message volume stay normal: the agent responds quickly, it just does the wrong thing.

## How to confirm
Three things together: a config change to THIS agent (get_changes), failures starting after it, and CONFIG_INVALID as the dominant error code. A change on its own proves nothing; changes happen all the time.

## Decoys
A mesh-wide deployment or a change to a different agent close in time is a suspect, not proof. If the agent's errors are TRANSIENT_ERROR or UPSTREAM_TIMEOUT rather than CONFIG_INVALID, or other agents that got the same change are fine, look elsewhere.

## Response
Roll back the change. Record the change id in the incident.
