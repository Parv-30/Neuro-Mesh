# NeuroTrust Mesh

A self-evolving Cognitive Digital Twin framework for predictive trust and
autonomous collaboration in hierarchical multi-agent systems — built as
16 real microservices connected over an async event bus, driven by a
Mesa-based multi-agent simulation with genuine fault injection (single-agent
faults *and* coordinated collusion), and a live dashboard over all of it.

For the full system design, event flow, ML model details, and the design
decisions (and dead ends) behind them, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## What it does

Simulated agents heartbeat and work tasks. Their behavior is continuously
scored for trust (Bayesian) and forecast forward (GRU), checked against
their own historical baseline for anomalies (Autoencoder + Isolation
Forest ensemble), matched against rule-based security signals, and
cross-checked against each other for collusion. An Autonomous Decision
Engine fuses all of that into one explicit, inspectable rule table — plus
a combined per-agent `final_risk_signal` for the dashboard — and takes real
corrective action — reassigning a failing leader, redistributing a failing
worker's tasks, isolating a compromised agent (with automatic reinstatement
once it's no longer a risk, and a visible ETA on the dashboard while it
recovers), or flagging a suspected collusion group for human review. Both
the Autoencoder and the GRU forecaster are federated across agents via
FedAvg, with automatic validation and rollback if a merged model degrades.

State-mutating actions (role changes, task moves, isolation, reinstatement)
flow through the event bus rather than direct service-to-service calls;
read-only queries stay REST, a deliberate, documented split. An API Gateway
gives external/operator clients one entry point instead of needing to know
every service's address.

Every decision is logged with the exact rule and evidence that triggered
it — explainability was a first-class design constraint, not an
afterthought.

## Quickstart

```bash
docker compose up --build -d
```

This starts RabbitMQ (management UI at http://localhost:15672, guest/guest),
PostgreSQL (with pgvector), and all 17 application services. The Mesa simulation registers
1 leader + 5 workers and heartbeats every 5 seconds. By default:
- `agent-worker-0` goes faulty after a 240s warm-up (real failures, security
  flags, occasional silence and replayed messages). The warm-up lets every
  model train on clean data first.
- `agent-worker-2` and `agent-worker-3` start colluding after the same delay
  (synchronized comms bursts, correlated outcomes)
- `agent-worker-1 -> agent-worker-4` is a legitimate pipeline: upstream
  failures knock on downstream. Collusion detection must not flag it.

To get LLM root-cause reports from `incident_detective`, put an
OpenAI-compatible endpoint in `.env` (gitignored) before starting —
for example Gemini's free tier:

```bash
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash
LLM_API_KEY=<your key>
```

Without a key the service still runs and uses its rules-only baseline. To
try a specific fault instead of the default mixed one, set
`FAULT_TYPE=slow_dependency` (or `memory_leak`, `bad_config`,
`message_flood`, `silent_crash`) when starting.

Open **http://localhost:8000** for the live dashboard — every agent's
trust/risk/forecast at a glance (with a recovery ETA once isolated),
collusion signals and any pending human review, federated learning status
for both models, and a recent-decisions feed, all in one place. Give it a
few minutes to train its ML models on real behavioral history before it
gets interesting.

Or hit the APIs directly (through the gateway, or a service's own port):

```bash
# Bayesian trust score decaying for the faulty agent, with a plain-English explanation
curl http://localhost:8004/trust/agent-worker-0
# same call through the API Gateway's single entry point (needs an API key;
# default dev key is set in docker-compose.yml, override with GATEWAY_API_KEYS)
curl -H "X-API-Key: dev-local-key" http://localhost:8011/trust_prediction/trust/agent-worker-0

# once it crosses threshold, decision_engine's logs show a "decision made"
# entry and agent_registry reflects the real task/role move
curl http://localhost:8001/agents/agent-worker-0

# fused security risk (rule engine + anomaly ensemble)
curl http://localhost:8006/security/agent-worker-0

# GRU forecast — where trust is headed, with a confidence interval
curl http://localhost:8008/forecast/agent-worker-0

# collusion signals between every currently-tracked pair
curl http://localhost:8009/pairs

# collusion groups flagged for human review (never auto-isolated on this alone);
# approve or dismiss from the dashboard, or via the API:
curl http://localhost:8009/reviews
curl -X POST http://localhost:8009/reviews/1/dismiss -H "Content-Type: application/json" -d '{"operator": "alice"}'

# federated learning round history for both models (accepted/rolled-back merges)
curl http://localhost:8010/status

# currently-isolated agents and their recovery ETA
curl http://localhost:8012/isolated

# root-cause reports: what happened, the evidence behind it, what was ruled out
curl http://localhost:8013/incidents
curl http://localhost:8013/incidents/<id>
```

Bring it down cleanly with `docker compose down` (add `-v` to also drop
the Postgres volume for a truly clean slate on the next run).

## Services

| Service | Port | Responsibility |
|---|---|---|
| `dashboard` | 8000 | Live UI — aggregates every service below into one page |
| `agent_registry` | 8001 | Agent registration, heartbeats, role/status, missed-heartbeat monitor |
| `cdt_service` | 8002 | Cognitive Digital Twin — state mirror, short/long-term memory per agent |
| `behavior_analysis` | 8003 | 7-dim behavioral feature vector, per-agent z-score normalization |
| `trust_prediction` | 8004 | Bayesian (Beta) trust scoring — the reactive, explainable trust signal |
| `decision_engine` | 8005 | Fuses every signal into one explicit rule table and a combined risk signal; the only service that decides actions |
| `security_monitoring` | 8006 | Rule-based security engine (8 rules) + fuses in the anomaly ensemble's risk |
| `anomaly_detection` | 8007 | Autoencoder + Isolation Forest ensemble, per-agent, with federated fallback |
| `trust_forecast` | 8008 | GRU trust forecaster — the predictive, early-warning trust signal, federated |
| `collusion_detection` | 8009 | Cross-agent correlation signals vs. a role/task baseline, persistence-gated, human-review only |
| `federated_learning` | 8010 | FedAvg aggregation of both the anomaly detector's and the GRU's weights, with validation + rollback |
| `api_gateway` | 8011 | Single entry point with API-key auth and per-key rate limiting, reverse-proxies to every service by name |
| `agent_isolation` | 8012 | Executes isolation, pulls tasks/leadership, auto-reinstates on sustained recovery, exposes recovery ETA |
| `incident_detective` | 8013 | Groups flags into incidents and writes evidence-backed root-cause reports (LangGraph + RAG over runbooks); read-only, never acts |
| `leader_reassignment` | — | Promotes the highest-trust worker when a leader is reassigned |
| `task_redistribution` | — | Moves an unfinished task to another trusted, available worker |
| `mesa_sim` | — | The simulation itself — agents, fault injection, collusion injection |

Services with no port are pure event consumers with no HTTP API of their own.

## Running the unit tests

Covers every pure-function core (Bayesian math, feature normalization, rule
tables, autoencoder/isolation-forest/GRU training and scoring, FedAvg
aggregation for both federated models, collusion signal correlation, fusion
routing, recovery persistence) without needing Docker, Postgres, or
RabbitMQ — including statistical regression tests that pin down
false-positive rates against realistic noise, not just idealized synthetic
data.

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements-dev.txt
pip install -e libs/neurotrust_common
pip install "mesa>=2.3,<3.0"
pip install -r services/trust_prediction/requirements.txt
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r services/anomaly_detection/requirements.txt
pip install -r services/federated_learning/requirements.txt
pytest tests/
```

(The `torch`/`scikit-learn` installs are only needed for the ML-model test
files; the rest of the suite runs on the base dev requirements alone.)

### ML scorecard

`python benchmark/ml_eval.py --seeds 5` drives the real simulator through the
real feature, trust and model code and scores every model against a simple
baseline (Bayesian detection delay, GRU vs. "trust stays the same", anomaly
false isolations vs. fault detection, collusion with and without the task
graph, FedAvg merged vs. local error). Latest results: `benchmark/ml_scorecard.txt`.

| Model | Result (5 seeds) | Baseline |
|---|---|---|
| A. Bayesian trust rule | 0 healthy trips/agent-hour; faulty caught 5/5 leader (65s), 4/5 worker (82.5s) | mean-only rule: 9.3 / 1.9 healthy trips per hour |
| B. GRU forecast | MAE 0.0413, 2σ coverage 0.85; forecast rule 5/5 caught (20s), 0 healthy trips | naive MAE 0.0420 |
| C. Anomaly (AE + IF) | 0/15 healthy isolated; pipeline acts on 5/5 faulty (median 45s) | legacy: 15/15 healthy isolated |
| D. Collusion | 5/5 colluding pairs; 0/5 legitimate dependency pairs; 7/65 other innocent pairs | — |
| E. FedAvg (shared init) | merged / local error 1.07 | independent init: 6.61 |

The GRU ships with weights pretrained on simulated faults
(`services/trust_forecast/pretrained_gru.pt`). Regenerate them with
`python services/trust_forecast/pretrain.py` after changing features or the
GRU (a few minutes); pretraining uses simulator seeds 100+, picks the best
of 3 restarts on seeds 200+, and evaluation uses seeds 0-9.

### Incident Detective benchmark

```bash
python benchmark/run.py --mode rules        # instant, no LLM
python benchmark/run.py --mode llm_rag      # needs LLM_* in the environment
python benchmark/run.py --mode llm --split test
python benchmark/score.py                   # accuracy, confident-wrong, unknown rate, time, tokens
python benchmark/score.py --retrieval       # knowledge-base hit rate in the top 3
```

35 test cases (6 fault types × 5 variations, plus healthy and ambiguous
ones) and a separate 15-case tuning split. Each case runs the real
simulator and gives the detective only the frozen snapshot. Latest results:
`benchmark/incident_scorecard.txt`; details in `benchmark/README.md`.

## Project status

All six planned milestones are complete and verified end-to-end, plus a
follow-up tuning pass on the anomaly detector and a later pass closing every
gap found in an audit against the original design docs. See
[ARCHITECTURE.md](ARCHITECTURE.md#build-history--design-decisions) for what
each milestone added, what broke along the way, and how it got fixed.

| Milestone | Adds |
|---|---|
| M1 | Agent core, Cognitive Digital Twin, Bayesian trust, minimal decision loop |
| M2 | Rule-based security engine, real Agent Isolation with auto-reinstatement |
| M3 | Autoencoder anomaly detection, fault-injection warm-up |
| M4 | GRU trust forecaster, predictive decision path |
| M5 | Collusion detection (cross-agent correlation, human-review only) |
| M6 | Federated learning (FedAvg) for the anomaly detector, with rollback |
| Tuning | Persistence smoothing + Isolation Forest ensemble for the anomaly detector |
| Gap-closure | API Gateway; event-driven state mutations; 4 more security rules (replay, spoofed identity, task contradiction, impossible transition); combined `final_risk_signal` fusion layer; GRU federation; role/task-aware collusion baseline; dashboard recovery ETA and pending-review display |
| Phase 0 | Fixed the "everyone ends up isolated" cascade; retuned every ML model against a new scorecard (`benchmark/ml_eval.py`); GRU pretrained on simulated faults with a 30s early-warning horizon |
| Phase 1 | Security rules fed by real message metadata; decision/isolation/review state persisted in Postgres; operator approve/dismiss for collusion reviews with operator-held isolation; gateway API keys + rate limiting; sample-weighted FedAvg and a working federated GRU fallback; task-graph collusion baseline; trust rules act on a confident, persistent breach of the Beta posterior (no more leader churn); GRU trained on a Laplace loss |
| Phase 2 | Incident Detective: evidence-backed root-cause reports (LangGraph + RAG over runbooks, pgvector), read-only; five distinct simulated fault types; 35-case benchmark across rules / LLM / LLM+RAG; dashboard incidents panel |

## Known limitations

**Open issues and what to fix next are listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)** (most important: the anomaly detector drifts into isolating healthy agents after about an hour of live running).

- **Simulated world**: every fault, dependency and collusion pattern comes
  from `mesa_sim`. Scores in `benchmark/ml_scorecard.txt` are measured on
  that simulator, not on production traffic.
- **The task graph is declared, not inferred**: `mesa_sim` publishes its
  dependency edges (`task.graph`); collusion detection trusts that list.
- **One federated cluster**: all agents form a single FedAvg cluster
  (sample-count weighted, shared initialization).
- **Anomaly detection still misses some sustained faults** within its first
  two minutes; Bayesian trust and the rule engine catch those. See
  `benchmark/ml_scorecard.txt` for current numbers.
- **Gateway auth is API keys only**: no per-user identity or roles. Operator
  actions on the dashboard record the name the operator enters.
- **The Incident Detective is benchmarked offline**: the benchmark feeds it
  snapshots built from the simulator, and opens every case with the mesh
  already flagging the right agent. It scores the explanation, not
  detection. LLM results also vary a little from run to run.
- **Reads still go direct over REST**: only state-mutating writes go over
  the event bus, a documented tradeoff in `eventbus.py`.

## Repo layout

```
libs/neurotrust_common/     shared event bus client, logging, locks, schemas, fusion, DB helper
services/<name>/            one FastAPI microservice per directory
simulation/mesa_sim/        Mesa-based multi-agent simulation, fault + collusion injection
tests/                      unit tests for every service's pure-function core
benchmark/                  ML scorecard (ml_eval.py) and the Incident Detective benchmark (run.py, score.py)
docker-compose.yml          full 17-service stack + RabbitMQ + Postgres (pgvector)
```
