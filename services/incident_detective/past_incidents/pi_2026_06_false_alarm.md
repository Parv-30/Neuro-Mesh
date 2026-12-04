# Past incident: anomaly flag after a mesh deployment (no_fault)

## Summary
The anomaly detector flagged agent-worker-4 a minute after a mesh-wide deployment. Its metrics were in line with peers, its few failures were TRANSIENT_ERROR, and no other agent was affected. Closed as no_fault; the deployment was unrelated.
