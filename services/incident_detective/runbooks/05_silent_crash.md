# Silent crash

## Symptoms
The agent stops reporting entirely: no heartbeats, no task outcomes, no metrics. The last thing it sent is often a failed task with PROCESS_EXIT. The registry counts missed heartbeats and the security engine may fire silent_agent.

## How to confirm
Liveness evidence: the last heartbeat and last event are well before the snapshot, and missed-heartbeat signals are present. Metrics before the silence look normal, which separates a crash from a slow decline.

## Often confused with
A network partition looks the same from the mesh's side; if many agents go silent together, suspect the network. A memory leak can end in a crash, but then memory climbs first and restarts show PROCESS_RESTART rather than staying silent.

## Response
Restart the agent and collect its last logs. Reassign its tasks.
