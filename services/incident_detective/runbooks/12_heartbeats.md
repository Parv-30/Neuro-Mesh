# Heartbeats and liveness

## How liveness is tracked
Agents send a heartbeat every 5 seconds. The registry counts missed beats and publishes a missed-heartbeat event; after enough misses the security engine fires silent_agent.

## Reading liveness evidence
Compare the agent's last heartbeat and last event with the snapshot time. A gap of several ticks with nothing at all is silence; an agent that is slow still reports, just late.

## Intermittent silence
An agent that goes quiet for a tick now and then while also failing tasks and showing high latency is degraded, not crashed. A silent crash is total and persistent.
