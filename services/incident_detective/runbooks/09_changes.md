# Changes and deployments

## Correlating changes with incidents
Every config change and deployment is recorded (get_changes), either for one agent or for the whole mesh. A change shortly before an incident is the first thing to check, and the most common false lead.

## When a change is the cause
The change targets the failing agent, failures start after it, and the errors match what the change could break (CONFIG_INVALID for config). Agents that did not get the change stay healthy.

## When it is a coincidence
Mesh-wide deployments touch every agent; if only one agent is failing, the deployment is unlikely to be the cause unless that agent's errors point to it. A change to a different agent is not evidence about this one.
