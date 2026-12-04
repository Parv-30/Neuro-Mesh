# NeuroTrust Mesh — Architecture

This document describes how the system is actually built: the event
topology, each service's responsibility, the ML models and the math
behind them, and the design decisions (including the ones that didn't
work) made while building it.

## Design principles

1. **Explainability over black-box scoring.** Every corrective action is
   logged with the exact rule and evidence that triggered it. This is why
   trust scoring, security rules, and the decision table are kept as
   separate, inspectable models rather than one opaque classifier.
2. **Event-driven, not request/response.** Trust and behavior signals are
   continuous streams, not one-off queries. Every service communicates
   over one RabbitMQ topic exchange (`neurotrust.events`), publishing and
   subscribing by routing key. No service calls another's business logic
   directly over HTTP except for the few places that genuinely need a
   synchronous action (isolation → registry status change, task pull).
3. **Detect deviation from an agent's own history, not a global norm.**
   Trust, behavior features, and anomaly detection are all calibrated
   per-agent. An agent's "normal" latency may be another agent's anomaly.
4. **Fuse independent signals conservatively.** Wherever two detectors
   feed one decision (rule engine + anomaly ensemble, reactive + predictive
   trust), they're combined via `max()`, and the highest-risk rule
   (collusion) is deliberately barred from ever triggering the highest-risk
   action (auto-isolation) — it can only ever route to human review.

## System diagram

```mermaid
flowchart TB
    subgraph sim["Simulation"]
        mesa["mesa_sim<br/>agents, fault + collusion injection"]
    end

    subgraph core["Agent Core"]
        registry["agent_registry<br/>heartbeats, roles, status"]
        cdt["cdt_service<br/>Cognitive Digital Twin"]
        behavior["behavior_analysis<br/>7-dim feature vector"]
    end

    subgraph trust["Trust Models"]
        bayesian["trust_prediction<br/>Bayesian (Beta) — reactive"]
        gru["trust_forecast<br/>GRU — predictive"]
    end

    subgraph security["Security & Anomaly"]
        anomaly["anomaly_detection<br/>Autoencoder + Isolation Forest"]
        secmon["security_monitoring<br/>rule engine + fusion"]
        collusion["collusion_detection<br/>cross-agent correlation"]
        fed["federated_learning<br/>FedAvg + validation/rollback"]
    end

    engine["decision_engine<br/>the ONE place actions are decided"]

    subgraph actions["Corrective Actions"]
        leader["leader_reassignment"]
        redistrib["task_redistribution"]
        isolate["agent_isolation<br/>+ auto-reinstatement"]
    end

    mesa --> registry
    registry -->|"agent.heartbeat, missed_heartbeat"| cdt & behavior & bayesian & secmon
    mesa -->|"agent.task_outcome, metrics_sample"| cdt & behavior & bayesian & secmon & collusion
    behavior -->|"behavior.features"| anomaly & gru & collusion & fed
    bayesian -->|"trust.score"| engine & behavior & cdt

    anomaly -->|"anomaly.score"| secmon & collusion
    secmon -->|"security.risk_update"| engine & bayesian & anomaly & isolate
    gru -->|"trust.forecast"| engine
    collusion -->|"collusion.flag"| engine
    fed -.->|"weights export/import"| anomaly

    engine -->|"decision.action"| leader & redistrib & isolate
    isolate -->|"decision.action (reused)"| leader & redistrib
    isolate -.->|"PATCH isolate/reinstate"| registry
    leader -.->|"PATCH role"| registry
    redistrib -.->|"PATCH task"| registry
```

## Event bus topology

One RabbitMQ topic exchange (`neurotrust.events`), one durable queue per
`(service, routing_key)` pair. Every event schema lives in
`libs/neurotrust_common/neurotrust_common/schemas.py`.

| Routing key | Published by | Consumed by |
|---|---|---|
| `agent.heartbeat` | `agent_registry` | `cdt_service`, `behavior_analysis`, `trust_prediction`, `security_monitoring` |
| `agent.missed_heartbeat` | `agent_registry` | `trust_prediction`, `security_monitoring`, `incident_detective` |
| `agent.task_outcome` | `mesa_sim` | `cdt_service`, `behavior_analysis`, `trust_prediction`, `security_monitoring`, `collusion_detection` |
| `agent.metrics_sample` | `mesa_sim` | `cdt_service`, `behavior_analysis`, `security_monitoring`, `collusion_detection` |
| `behavior.features` | `behavior_analysis` | `anomaly_detection`, `trust_forecast`, `collusion_detection`, `federated_learning` |
| `trust.score` | `trust_prediction` | `decision_engine`, `behavior_analysis`, `cdt_service` |
| `anomaly.score` | `anomaly_detection` | `security_monitoring`, `collusion_detection`, `incident_detective` |
| `trust.forecast` | `trust_forecast` | `decision_engine` |
| `security.risk_update` | `security_monitoring` | `decision_engine`, `trust_prediction`, `anomaly_detection`, `agent_isolation`, `incident_detective` |
| `collusion.flag` | `collusion_detection` | `decision_engine`, `incident_detective` |
| `decision.action` | `decision_engine`, `agent_isolation` (reused) | `leader_reassignment`, `task_redistribution`, `agent_isolation`, `incident_detective` |
| `risk.final_signal` | `decision_engine` | (dashboard / any consumer of the fused view) |
| `collusion.review_decided` | `collusion_detection` (operator action) | `decision_engine` |
| `task.graph` | `mesa_sim` | `collusion_detection` |
| `change.applied` | `mesa_sim` (config changes, deployments) | `incident_detective` |
| `incident.reported` | `incident_detective` | (informational; nothing acts on it) |
| `agent.role_change_requested`, `agent.task_change_requested`, `agent.isolation_requested`, `agent.reinstate_requested` | `leader_reassignment`, `task_redistribution`, `agent_isolation` | `agent_registry` |

`federated_learning` also talks to `anomaly_detection` and `trust_forecast`
directly over HTTP (`GET /models/export`, `POST /models/import_federated`)
since weight transfer isn't a streaming signal — it's a discrete, occasional
pull/push. State *changes* (role, task, isolation, reinstatement) go over
the bus as `agent.*_requested` events; only read-only lookups (candidate
lists, current agent state) use `agent_registry`'s HTTP API.

## Services

### Agent core

**`agent_registry`** — the source of truth for agent identity, role,
status, and current task. Runs a background monitor that flags an agent
silent after 3 missed heartbeats (5s cadence). Every status/role/task
mutation goes through here, so every other service that filters
"active workers" gets a consistent view for free.

**`cdt_service`** — one Cognitive Digital Twin per agent: a state mirror
(latest snapshot), a short-term rolling window (last ~50 events), and a
long-term compressed summary (outcome counters). This is what makes an
isolated agent's "observation mode" possible — its twin keeps updating
even after isolation, just excluded from task/leadership eligibility.

**`behavior_analysis`** — builds the 7-dim feature vector every other ML
model consumes: `task_completion_rate`, `avg_response_latency`,
`comms_frequency`, `resource_utilization`, `bayesian_trust_score`,
`bayesian_confidence`, `role_flag`. Latency and resource usage are
normalized via a **z-score run through a logistic squash** against each
agent's own history — not min-max — and against a **lagged baseline** that
leaves out the most recent 20 samples, so a sustained fault stays visible
instead of becoming the new "normal" within minutes (see [Build history](#build-history--design-decisions)).

### Trust models

**`trust_prediction`** (Model A — Bayesian Beta) — two counters per agent,
`α` (successes) and `β` (failures), decayed each tick (`λ=0.97`, tightened
to `0.90` while an agent is under security watch) and updated on new
evidence with severity-weighted increments (missed heartbeat=1.0,
failed task=3.0, security-flagged=5.0). `trust_score = α/(α+β)`, with a
one-sentence plain-English explanation generated from the same counters.
Leaders are held to a stricter threshold (0.65) than workers (0.45) — a
bad leader affects the whole team. The decision engine acts on the whole
posterior, not just its mean: a threshold counts as breached only when
P(trust < threshold | Beta(α, β)) ≥ 0.98 for a leader (demotion is
disruptive) or ≥ 0.70 for a worker — only once α+β ≥ 20, and only after
3 consecutive confident readings (~15s). Comparing the mean alone demoted
healthy leaders ~9 times an hour in the simulator: every agent *starts* at
0.5, below the leader bar, and one weighted failure dips a healthy agent
under it. Even the confident rule, with a low evidence floor, demoted a
healthy leader 45s after a live startup (3 unlucky failures in its first 6
tasks, each weighted 3×). A Monte Carlo over 3,000 simulated agents puts
healthy demotions at 0.5% per 10 minutes for a leader (from 6%) and 0.3%
for a worker, while 99% of agents that go faulty are still caught (median
~65s leader / ~95s worker). The 5-seed scorecard agrees: 0 healthy trips
per agent-hour (mean-only: 9.3 leader, 1.9 worker), faulty agents caught
5/5 leader (median 65s) and 4/5 worker (82.5s) within the 150-tick run.
See `decision_engine/rules.py`.

**`trust_forecast`** (Model B — GRU) — two-layer GRU (64→32 units) over a
20-timestep window of the same 7-dim feature vector, with two output heads
trained on a **Laplace** negative log-likelihood. The mean head predicts
the **change** in trust from the window's last value (residual
forecasting), **30 seconds ahead** (K=6), with a genuine uncertainty
estimate. Laplace rather than Gaussian because trust is flat most of the
time and drops occasionally: a Gaussian loss learns the conditional mean,
which those rare drops drag down, so it forecast small declines that
never came and lost to "trust stays the same"; the Laplace loss learns the
median and beats that baseline. Every agent's model starts from weights
**pretrained offline on simulated runs that include faults**
(`pretrain.py`, `pretrained_gru.pt`; 36 runs, best of 3 seeded restarts
on held-out validation runs) — a model that has only seen one agent's
healthy history has never seen a decline and cannot forecast one — then
adapts lightly (5 epochs) to its own data and fine-tunes every 100 new
timesteps. The decision engine acts on a forecast only when the forecast
itself is confident the threshold will be crossed (Laplace CDF, same
per-role confidence as the reactive rule); this predictive path catches a
faulty agent in a median ~20s, earlier than any other detector.

### Security & anomaly

**`anomaly_detection`** (Model C — Autoencoder + Isolation Forest
ensemble) — per-agent 7→16→4→16→7 autoencoder, trained via **k-fold
cross-validation** (not a literal train-set threshold — see below) so
`threshold = mean_error + 3·std_error` reflects genuine held-out
generalization error. Complemented by a per-agent **Isolation Forest**
(scikit-learn, named in the original tool list but unused until this
addition) specifically because it's strong exactly where the autoencoder
measured weak: point anomalies. Their scores map onto the shared risk scale
anchored at each agent's own threshold: at or below threshold → at most
0.4 (never past the watch band), the threshold itself → 0.5, 1.4× → 0.7
(isolation). The combined decision requires **2 elevated readings spanning
more than one tick** (persistence smoothing), and only a persisted anomaly
may push risk past the watch band. The model **scores each reading before
learning from it**: it learns from at most one sample per tick and never
from a confirmed anomaly (capped at 10 minutes so a permanent behaviour
change can't lock an agent out), plus a **contamination pause** driven by
the rule engine's `security_score`. A leader/worker role change remaps the
stored baseline instead of reading as an anomaly. Agents with no local
model yet fall back to the federated model from `federated_learning`.

**`security_monitoring`** — rule-based detection needing no training data:
`silent_agent` (missed heartbeats), `message_flooding` (comms burst vs.
role-based threshold), `resource_spike` (sudden deviation from an agent's
own baseline), `security_flagged_outcome`, plus four rules fed by message
metadata the simulator sends through `agent_registry`: `replay_attack` (a
message hash reseen within 120s), `spoofed_identity` (`sender_id` ≠
`agent_id`), `task_contradiction` (a task reported successful, later
failed) and `impossible_transition` (a task-state jump the state machine
forbids, checked **per task**, with retries of failed tasks allowed).
`leader_override_abuse` is not implemented: there is no command
authorization data to check. `combined_security_risk =
max(security_score/10, anomaly_risk)`.

**`collusion_detection`** — four signals per agent pair, each requiring
`≥MIN_OVERLAP_SAMPLES` aligned samples: timing correlation (anomaly-score
series), behavioral similarity (cosine similarity of feature-deviation
vectors, deliberately excluding two dimensions that turned out to be
near-constant across every agent — see below), comms-graph anomaly, and
outcome corroboration. Each signal counts only its excess over an
`expected_correlation` baseline: 0.45 for pairs linked in the **task graph**
(`task.graph`, published by `mesa_sim` — an upstream failure legitimately
knocks on downstream), 0.2 for a shared task, 0.1 for a shared role. A pair
needs **≥2 of 4 signals elevated** in a window, and
that must **persist across ≥3 consecutive windows**, before its group
gets flagged — and even then, the decision engine can only ever emit
`flag_for_review`, never `isolate`. This is explicitly the highest
false-positive-risk rule in the system per the original design docs.
Flags land in a Postgres review queue; an **operator approves or dismisses**
each one (dashboard buttons or `POST /reviews/{id}/approve|dismiss`).
Approval isolates the group on an operator hold via `decision_engine`;
dismissal suppresses re-flagging that group for 30 minutes.

**`federated_learning`** — FedAvg over every currently-trained agent's
autoencoder **and** GRU weights, weighted by each client's training-sample
count. Every client starts from the same initial weights — averaging
independently initialised networks mixes unrelated hidden units (measured:
merged error 6.3× the local mean, vs 1.0× with a shared init). Validated against a pooled,
cross-agent held-out sample set the aggregator never trains on. A merged
model is only pushed out if its validation error doesn't exceed the last
known-good model's by more than a small tolerance — otherwise the round is
rejected and the previous best keeps serving (automatic rollback). Both
services use the merged model as a fallback for agents with no local model
yet.

### Decision & corrective actions

**`decision_engine`** — the only service that decides an action. Four
independent triggers, each with its own cooldown to prevent flapping:
reactive trust threshold and predictive forecast threshold (both
"confident breach" rules — see Model A and Model B above), fused security risk threshold (bypasses the normal cooldown
— security flags act fast), and collusion persistence (always routes to
`flag_for_review`, never `isolate`). An operator-approved collusion review
is the one path from collusion to isolation, and it is a human decision.
Every decision is logged with the literal rule string and input values,
and stored in Postgres along with each cooldown, so a restart neither
forgets recent decisions nor re-fires actions straight away.

**`leader_reassignment`** / **`task_redistribution`** — ranked by current
trust score among active, eligible candidates. A worker is only promoted if
it meets the leader threshold (0.65); if nobody does, an under-performing
leader is kept, and only a vacated seat (isolated leader) is filled with
the best available.

**`agent_isolation`** — executes isolation, then *reuses*
`task_redistribution`'s and `leader_reassignment`'s own logic by
republishing `decision.action` events, rather than duplicating the
candidate-selection code. Runs a **sustained-recovery check**: an isolated
agent whose fused risk stays below the watch threshold for 60 continuous
seconds is automatically reinstated. Without this, isolation was a
one-way door — any nonzero false-positive rate anywhere upstream
compounded into "every agent eventually isolated forever" over a long
enough run. Isolation state (since when, recovery clock, operator hold) is
stored in Postgres. Operator-held isolations are never auto-reinstated;
`POST /isolated/{agent_id}/release` ends them.

### Incident investigation

**`incident_detective`** — answers "why was this agent flagged?" with an
evidence-backed root-cause report, or says "unknown". It is strictly
read-only: it publishes `incident.reported` and nothing that changes the
mesh; `decision_engine` alone acts.

- **Incidents.** Anomaly flags, security risk above the watch band,
  collusion flags, decisions and missed heartbeats open an incident (one
  collecting incident per agent; one per collusion group). It collects
  signals for 30s, then freezes a snapshot; after that it never widens —
  a signal naming an agent it does not cover (a collusion flag arriving
  mid-investigation) opens its own incident for the group — digital twins of the flagged agents
  and every peer, trust, security state, and config changes/deployments
  from the last 15 minutes — and is investigated from a one-at-a-time
  queue. Handlers only record; restarts requeue unfinished work; an agent
  gets no new incident for 120s after a report.
- **Tools** (all read-only, all over the snapshot): signals, metrics,
  trust, security, changes, peer comparison, pair comparison
  (`compare_agents`: same-tick message-count correlation and outcome
  agreement for two agents, next to a baseline of each paired with the
  others; colluding pairs score 0.93-0.99, every other pair including the
  legitimate dependency pair at most 0.54), and knowledge search. Every
  item carries an `evidence_id` and is stored with the incident. The
  snapshot also covers trust and security (the SPEC reads those live) so
  evidence is fixed and every cited id can be checked afterwards.
- **Loop** (LangGraph): gather (signals, the first agent's metrics, the
  pair comparison when a group was flagged, and in RAG mode a runbook
  search) → hypothesise (at least two competing
  causes) → test (read-only calls to separate them; one extra round
  allowed) → report. At most 6 tool calls and 90 seconds. JSON-mode chat
  rather than native tool calling, for robustness on small free models.
- **Validation.** Every evidence id and knowledge ref must be one a tool
  actually returned (one invented id sinks the cause; a knowledge id
  that search did return but was filed as evidence is moved to the
  references and never counts as evidence); any cause other
  than `unknown` needs two evidence items; below the tuned confidence
  floor the cause becomes `unknown`.
- **RAG.** 12 runbooks (one chunk per section) and past incident
  reports, embedded locally (all-MiniLM-L6-v2, 384-d) into a pgvector
  table; finished reports are added as new past incidents. Search
  returns nothing below a tuned similarity floor. Benchmark cases are
  never indexed.
- **Faults to explain.** `mesa_sim` can inject five distinct faults
  besides the original mixed one, each with its own signature
  (dependency latency, memory trend, config change + error code, message
  volume, silence), plus decoy config changes and deployments.

## Data flow: a worked example

A faulty agent's task fails, and the system reacts:

1. `mesa_sim` publishes `agent.task_outcome(outcome=failed_critical)`.
2. `trust_prediction` applies the evidence (β += 3.0), recomputes
   `trust_score`, publishes `trust.score`.
3. `behavior_analysis` updates the agent's feature vector, publishes
   `behavior.features`.
4. `anomaly_detection` scores the new vector against the agent's own
   trained ensemble; if both models agree twice in a row, publishes
   `anomaly.score(is_anomalous=True)`.
5. `security_monitoring` folds the anomaly score into
   `combined_security_risk`, publishes `security.risk_update`.
6. `decision_engine` sees `trust.score` cross the worker threshold *and*
   (independently, on its own cooldown) `security.risk_update` cross the
   isolation threshold — publishes `decision.action(redistribute_tasks)`
   and, if warranted, `decision.action(isolate)`.
7. `task_redistribution` moves the agent's pending task to another
   trusted, active worker. `agent_isolation` marks the agent isolated,
   pulls any remaining task, and starts watching for sustained recovery.
8. Once the agent's risk profile settles back down for 60 continuous
   seconds, `agent_isolation` reinstates it automatically.

## Build history & design decisions

Six planned milestones, plus a follow-up tuning pass. The interesting
parts are the bugs found and fixed along the way — several were only
caught because live behavior diverged sharply from offline test
expectations, which is why the test suite leans on *realistic*-noise
regression tests, not just idealized synthetic ones.

**M1 — Agent core, Bayesian trust, minimal decision loop.** First working
vertical slice. Caught during audit: `mapped_column(default=...)` in
SQLAlchemy only applies at flush time, so a freshly-created row's default
fields were `None` if read before the first commit — the very first
evidence event for any new agent was silently dropped. Fixed by passing
defaults explicitly in every `_get_or_create` helper across the codebase.
Also found: `logging.LoggerAdapter.process()` unconditionally overwrites
`kwargs["extra"]` with its own extra, silently discarding every
`extra={"trace": {...}}` passed at call sites — every structured log in
the system had been dropping its evidence payload since day one. Fixed
with a merging `ServiceLoggerAdapter`.

**M2 — Security rules, real isolation.** Added the rule engine and made
isolation an actual state change (not a stub). mesa_sim's fault model
gained real message-flooding bursts and silent ticks so the new rules had
genuine data to react to.

**M3 — Autoencoder anomaly detection.** The threshold-calibration saga:
a literal reading of "threshold = mean + 3·std, computed on the training
set" memorizes a ~30-sample training set almost immediately, making the
threshold razor-thin — confirmed live, nearly every healthy agent got
isolated. First fix (single random holdout split) passed its own unit
test but was itself statistically fragile at this data scale — a
different unlucky split on a later rebuild reproduced the same cascade.
Second fix: **k-fold cross-validation**, pooling held-out errors across
folds for a materially more stable threshold estimate while still
training the deployed model on all available data.

**M4 — GRU forecaster.** Introduced a genuinely deep bug: `behavior_analysis`
was normalizing latency/resource via min-max over a small rolling window
of unbounded Gaussian noise — the normalized value could swing 0.75→0.47
in three seconds for a *completely healthy, unchanging* agent. This fed
every downstream model unstable input. Replaced with a z-score run through
a logistic squash, which changes gradually as the running mean/std shift
instead of being dominated by whichever single sample is currently most
extreme. Also found and fixed a **self-referential feedback loop**: the
anomaly detector's own contamination gate (deciding whether to buffer new
training data) was driven by `combined_risk`, which includes the
detector's *own* prior output — an agent whose score crossed the watch
threshold from ordinary noise could get permanently locked out of
corrective retraining. Fixed by gating on `security_score` (independent
rule-engine signals) alone.

**M5 — Collusion detection.** Offline validation initially showed 0% false
positives — but live, `behavior_similarity` was elevated for *every* pair,
including totally unrelated agents. Root cause: `comms_frequency` (pinned
at 1.0 by heartbeat-cadence math) and `bayesian_confidence` (converges to
~0.99+ for any evidenced agent) contributed nearly identical deviation
vectors for every agent regardless of true correlation. The synthetic
test fixture had varied those fields independently per agent, which is
exactly why it didn't catch the bug — fixed both the signal (drop those
two dimensions) and the test fixture (make it match live data shape).

**M6 — Federated learning.** Implemented FedAvg + validation/rollback for
the autoencoder; verified live that a brand-new agent with zero local
training data got a real, non-zero anomaly score purely from the
federated fallback model.

**Tuning pass — persistence smoothing + Isolation Forest.** After M1–M6,
the anomaly detector still had a real single-reading false-positive rate
(~6% empirically, vs. the ~0.3% a Gaussian mean+3σ threshold implies —
reconstruction error is a non-negative, right-skewed distribution, so the
Gaussian assumption itself was part of the gap). Two approaches were
tried and **rejected with evidence** before landing on the fix that
worked:
- Percentile-based threshold instead of mean+3σ: FPR nearly tripled
  (6%→14%) — with only ~30-40 pooled calibration samples, percentile
  estimation is *less* stable than the parametric approach, not more.
- Higher std multiplier (4–6): killed fault detection to 0% for a
  marginal FPR gain — the detector was already weak, so there was nothing
  left to trade away.
- What worked: **persistence smoothing** (require 2 consecutive elevated
  readings, same pattern already proven in `security_monitoring` and
  `collusion_detection`), plus adding **Isolation Forest** as a genuine
  ensemble complement once offline validation showed the autoencoder's
  core detection power was weak independent of calibration (8% detection
  on an unambiguous point anomaly). Combined offline result: 94.4%
  detection at 5.5% FPR, versus the autoencoder alone's 0.8% / 6.1%.

**Phase 0 — the "everyone ends up isolated" cascade.** Live, every healthy
agent was isolated within ~3 minutes of startup, before any fault was even
injected. A new offline scorecard (`benchmark/ml_eval.py`) that drives the
real simulator through the real feature/trust/model code — and replays the
same ~3-publications-per-tick stream the live service sees — reproduced it
exactly: 9/9 healthy agents isolated, 55% of ticks above the isolation
line. Root causes, each confirmed before fixing:
- The autoencoder was effectively untrained (80 full-batch epochs at
  lr=1e-3: held-out error ~0.20 vs ~0.007 when fitted), so "reconstruction
  error" mostly measured the input vector's magnitude.
- Anomaly risk was `error / threshold`: an agent at 70% of its *own normal*
  threshold scored 0.7 — the isolation line — and recovery (< 0.4 for 60s)
  was practically unreachable.
- That raw risk went straight to isolation, bypassing persistence smoothing.
- Persistence counted the three publications per tick as separate readings,
  and learning from all three trained the model mid-warm-up on ~65s of data.
- A promotion flipped `role_flag`, which read as an anomaly; and
  `leader_reassignment` promoted workers below the leader threshold, so the
  new leader failed the check at once.

The scorecard also showed the anomaly model learning a fault as normal
(retraining on it), FedAvg averaging independently initialised networks
(merged model 6.3× worse than local), and the GRU never warning early (it
fired 5s *after* trust crossed the line, and lost to "trust stays the
same"). Fixes and their measured effect are in the services sections above
and in `benchmark/ml_scorecard.txt`; healthy agents ever isolated went from
9/9 to 0/9. Fault and collusion injection now start after a 240s warm-up so
every model trains on clean data first.

**Phase 1 — closing the documented limitations.** Message-level security
rules now get real data (and were fixed to track task state per task);
decision cooldowns/history, isolation tracking and the collusion review
queue moved to Postgres; operators can approve or dismiss collusion reviews,
with approval isolating the group on an operator hold; the gateway requires
an API key and rate-limits per key; FedAvg is sample-weighted and the merged
GRU is actually used (the import endpoint previously discarded it); and a
declared task graph gives collusion detection a real expected-correlation
baseline for legitimately dependent agents.

Verifying Phase 1 live surfaced leadership churn: on a fresh start the
leader was demoted within 30s and its replacement 5s later, and two
healthy workers had their tasks redistributed. The trust rules compared
the posterior *mean* to the threshold — every agent starts at 0.5 (below
the leader bar), and the reported "confidence" (1 − variance) is always
≥ 0.92, so it never separated 3 observations from 300. The rules now
require a confident breach of the posterior, for both the reactive and
the predictive path; the GRU moved to a Laplace loss in the same pass.
Phase 2's live run then caught a healthy leader demoted on early bad
luck, which led to the higher evidence floor and the 3-reading
persistence above.

## Known limitations

See the [README](README.md#known-limitations) for the concise list. In
more detail:

- **Everything is measured on the simulator.** Faults, dependencies and
  collusion are injected by `mesa_sim`; scorecard numbers describe that
  world, not production traffic.
- **The task graph is declared, not inferred.** `collusion_detection` trusts
  the edges `mesa_sim` publishes on `task.graph`.
- **Federated learning treats the whole fleet as one cluster** (weighted by
  sample count, shared initialisation, no multi-cluster topology).
- **`leader_override_abuse` is not implemented**: there is no command
  authorization data to check.
- **Gateway auth is shared API keys**, not per-user identity. Operator
  actions record the name the operator enters.
- **The anomaly detector misses some sustained faults early on.** Bayesian
  trust and the rule engine catch those; auto-reinstatement absorbs any
  residual false positives.
- **The Incident Detective is benchmarked offline** on simulator
  snapshots, with every case already flagged; it scores explanations, not
  detection. LLM answers vary slightly between runs.
- **Schema changes need a fresh database.** Tables are created with
  `create_all`, which adds new tables but not new columns; there are no
  migrations.
