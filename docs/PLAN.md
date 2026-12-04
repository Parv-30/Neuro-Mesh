# Build plan: Incident Detective + limitation fixes

Source spec: `SPEC.md` (Incident Detective). Each phase ends with passing
tests and its own commit.

## Decisions
| Topic | Choice |
|---|---|
| LLM | Any OpenAI-compatible endpoint via `langchain-openai`. Env: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`. Works with NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) and Gemini (`https://generativelanguage.googleapis.com/v1beta/openai/`), both free tiers. |
| Embeddings | Local `sentence-transformers/all-MiniLM-L6-v2`, 384-dim, so `vector(384)`. |
| Postgres | `pgvector/pgvector:pg16`, fresh volume. |
| Collusion review | Operator approves or dismisses from the dashboard. Never automatic. |

## Phase 0: Fix the isolation cascade (do first)
Suspected cause (from reading the code, not yet confirmed live):
1. `role_flag` is one of the anomaly detector's 7 inputs, learned per agent.
   When `leader_reassignment` promotes a worker, its `role_flag` flips 0 to 1.
   The demoted leader's flips 1 to 0. Both look anomalous to their own models.
   This leads to isolation, then another leader reassignment, and the chain repeats.
2. `leader_reassignment` promotes the highest-trust worker even when that
   worker is below the leader threshold (0.65). The new leader breaches it at
   once, which also feeds the chain.

Steps:
- Reproduce it live: run `docker compose up` and record isolations and role changes over time.
- Fix it: take `role_flag` out of the anomaly-model input, or retrain an agent's model after its role changes. Only promote a candidate whose trust is at least 0.65.
- Add regression tests and check live that the cascade no longer happens.

## Phase 1: Limitation fixes
1. Dead security rules: have `mesa_sim` send `sender_id`, `message_hash`, `task_state` and `task_id`, and have `agent_registry` pass them through.
2. Persist in-memory state to Postgres: `decision_engine` cooldowns and recent decisions, `agent_isolation` tracking, and `collusion_detection` reviews.
3. Collusion review workflow: `POST /reviews/{id}/approve|dismiss`, plus dashboard buttons.
4. Gateway: API-key auth (`GATEWAY_API_KEYS`) and per-key rate limiting.
5. Federated learning: weight FedAvg by each client's sample count.
6. Collusion baseline: add a real task graph to `mesa_sim` and use it for `expected_correlation`.
7. Update ARCHITECTURE.md and the README limitations section.

## Phase 2: Incident Detective (SPEC section 12 build order)
1. Distinct fault types in `mesa_sim`: slow_dependency, memory_leak, bad_config, message_flood, silent_crash, collusion. Current behaviour stays the default.
2. New optional fields, the `change.applied` and `incident.reported` events, and storage of the new fields in `cdt_service`.
3. `incident_detective` service: incident grouping and storage, no LLM.
4. Read-only tools and report validation.
5. LangGraph loop without RAG.
6. RAG: 10-15 runbooks and past reports, pgvector, a tuned similarity threshold.
7. Benchmark: 35+ runs across 3 modes, plus about 30 retrieval queries.
8. Dashboard incidents panel.

## Risks
- Free-tier LLM rate limits: 35 runs x 2 LLM modes is roughly 70 investigations, so the benchmark runner needs throttling and retries.
- Smaller free models are weaker at tool calling. The report validator and the "unknown" fallback guard against that.
