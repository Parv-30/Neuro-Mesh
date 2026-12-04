# Benchmarks

Two independent benchmarks live here.

## 1. ML scorecard (`ml_eval.py`)

Drives the real simulator through the real trust, feature and model code
and scores every ML model against a simple baseline. Results:
`ml_scorecard.txt`. See the README's "ML scorecard" section.

## 2. Incident Detective (`run.py`, `score.py`)

Does `incident_detective` explain *why* an agent was flagged?

### Cases (`scenarios.yaml`)

- **Test split, 35 cases:** 6 fault types (slow_dependency, memory_leak,
  bad_config, message_flood, silent_crash, collusion) × 5 variations, plus
  5 healthy or ambiguous cases. Each fault type's variations differ in
  seed, severity (0.6–1.4), which agent is affected, and decoy changes:
  - a mesh-wide deployment 30s before the fault;
  - a harmless config change to a *different* agent.
- **The healthy and ambiguous cases** are:
  - a false alarm (expected `no_fault`);
  - a false alarm right after a deployment (`no_fault`);
  - a harmless config change on the flagged agent itself (`no_fault`);
  - two cases of the original mixed "generic" degradation, which matches
    no single cause (expected `unknown`).
- **Tune split, 15 cases:** different seeds and severities. Used only to
  pick the confidence floor; test cases never influence it.

### How a case runs

1. The real `mesa_sim` model runs with the case's fault.
2. The harness builds the incident snapshot exactly as the live services
   would: cdt_service twin windows (last 50 events), Bayesian trust,
   security-rule hits from `security_monitoring/rules.py`, and change
   records.
3. The detective gets **only that snapshot**. It never sees
   `scenarios.yaml`, the fault type or simulator internals. Every case
   starts from scratch.

Detection is out of scope: each case opens with the mesh already flagging
the right agent(s). The benchmark scores the explanation.

### Modes

- **`rules`:** fixed thresholds, no LLM. Deliberately naive: for example,
  it blames any recent change.
- **`llm`:** the LangGraph loop, without knowledge search.
- **`llm_rag`:** the LangGraph loop, plus search over the runbooks and
  past incidents. The benchmark cases are never indexed.

### Metrics

| Metric | Meaning |
|---|---|
| accuracy | final cause = expected cause |
| confident-wrong | named a specific cause and was wrong (the costly mistake) |
| unknown rate | answered `unknown` |
| time, tokens, cost | per case. Free tiers (NVIDIA, Gemini) cost $0; set `PRICE_IN` / `PRICE_OUT` (USD per 1M tokens) to see paid-tier cost. |

### Confidence floor

`run.py` validates reports with a floor of 0. `score.py` then picks the
floor that maximises accuracy minus confident-wrong on the **tune split**
of `llm_rag`, and applies it to every mode on the test split.

### Retrieval (`retrieval_queries.yaml`)

- 31 questions, each listing the documents that answer it.
- 5 off-topic questions that should retrieve nothing.

`score.py --retrieval` reports hit@3 for each similarity floor. The
service uses the highest floor that keeps hit@3 at its best and returns
nothing for every off-topic question.

### Running

```bash
python benchmark/run.py --mode rules
python benchmark/run.py --mode llm_rag            # LLM_BASE_URL / LLM_MODEL / LLM_API_KEY in the environment
python benchmark/run.py --mode llm --split test
python benchmark/score.py > benchmark/incident_scorecard.txt
python benchmark/score.py --retrieval
```

Results are cached per case in `results/<mode>.jsonl`, so a run that hits a
rate limit resumes where it stopped (`--retry-errors` reruns failed cases).
LLM answers vary slightly from run to run.
