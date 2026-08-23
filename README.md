# NeuroTrust Mesh

A self-evolving Cognitive Digital Twin framework for predictive trust and
autonomous collaboration in hierarchical multi-agent systems. Built as real
microservices connected over an async event bus (RabbitMQ), driven by a
Mesa-based multi-agent simulation.

Design docs: `NeuroTrust_Mesh_System_Architecture.md`,
`NeuroTrust_Mesh_ML_Model_Architecture.md` (see conversation / originals).
Build plan: `~/.claude/plans/composed-forging-riddle.md`.

## Milestone 1 (current)

Vertical slice: simulated agents heartbeat → get registered → get a
Cognitive Digital Twin → produce behavior features → get a live Bayesian
trust score → trigger a real decision-engine action (leader reassignment /
task redistribution), end to end over the real event bus, with every step
logged with its justifying evidence.

**Included:** Agent Registry, Cognitive Digital Twin service, Behavior
Analysis, Trust Prediction (Bayesian model only), Decision Engine (trust
threshold rules only), Leader Reassignment, Task Redistribution, Mesa
simulation with a fault-injection hook.

**Not yet built** (see plan for M2-M6): Autoencoder anomaly detection,
GRU trust forecaster, rule-based security engine, collusion detection,
federated learning, Agent Isolation, API Gateway, XAI dashboard.

## Running it

```bash
docker compose up --build
```

This starts RabbitMQ (management UI at http://localhost:15672, guest/guest),
Postgres, and all Milestone 1 services. The Mesa simulation registers 1
leader + 5 workers (one, `agent-worker-0`, is marked faulty by default via
`FAULTY_AGENT_IDS`) and heartbeats every 5 seconds.

Watch it work:

```bash
# trust score decaying for the faulty agent
curl http://localhost:8004/trust/agent-worker-0

# once it crosses the worker threshold (0.45), decision_engine's logs show
# a "decision made" entry, and agent_registry reflects the task move:
curl http://localhost:8001/agents/agent-worker-0

# full digital twin state (state mirror + rolling window + summary)
curl http://localhost:8002/twins/agent-worker-0
```

Service ports: agent_registry `8001`, cdt_service `8002`,
behavior_analysis `8003`, trust_prediction `8004`, decision_engine `8005`.
`leader_reassignment`, `task_redistribution`, and `mesa_sim` have no HTTP
API of their own (pure event consumers / the simulation driver).

## Running the unit tests

Unit tests cover the pure-function cores (Bayesian update math, feature
normalization, decision rule table) without needing Docker/Postgres/RabbitMQ:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt -r services/trust_prediction/requirements.txt
pytest tests/
```

## Repo layout

```
libs/neurotrust_common/   shared event bus client, logging, schemas, DB helper
services/<name>/          one FastAPI microservice per directory
simulation/mesa_sim/      Mesa-based multi-agent simulation + fault injection
infra/                    rabbitmq/postgres init assets (empty for now)
tests/                    unit tests for the pure-function service cores
```
