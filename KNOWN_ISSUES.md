# Known issues and what to fix next

Status as of 2026-12-04. Items are ordered by priority. Each has the
evidence, the cause as far as it is known, and a suggested fix.

## 1. Anomaly detection isolates healthy agents after ~1 hour (HIGH)

**Symptom.** When the live stack runs for more than about an hour, the
Isolation Forest in `anomaly_detection` starts flagging healthy agents,
their combined risk passes 0.7, and `decision_engine` isolates them. In
one live run all 6 agents ended up isolated, including a leader with
trust 0.85.

**Why the scorecard missed it.** `benchmark/ml_eval.py` runs 150 ticks
(12.5 minutes). The drift only shows up later. A 1-hour offline replay
reproduces it: healthy agents were isolated ~22% of the time in the
second half hour (per agent 8%-44%).

**Causes found so far.**

1. *Near-constant / slow features.* Over the 200-sample training buffer,
   `task_completion_rate` (cumulative since start), `bayesian_confidence`
   (saturates ~0.997) and `comms_frequency` (always 1.0 at the 5s
   heartbeat) span a sliver, e.g. completion 0.926-0.928. An Isolation
   Forest isolates any value outside a sliver in one split, so normal
   drift (or trust *improving*) reads as an anomaly.
2. *Self-training collapse.* `contamination=0.05` makes every retrain
   (every 20 samples) call the outer 5% of its own training data
   anomalous, and anomalous readings are kept out of the next buffer. Each
   generation trains on a narrower slice, so "normal" keeps shrinking.

**Partial fix in this commit (not sufficient).** The Isolation Forest now
uses only per-tick features (`avg_response_latency`,
`resource_utilization`; see `isolation_forest.IF_FEATURES`). This removes
cause 1 but not cause 2: on the 1-hour replay healthy isolation dropped to
roughly 10-19%, still far too high. `contamination="auto"` was tried and
is worse (40-78% flagged) on these features.

**Suggested fix.**
- Gate the training buffer on *autoencoder*-confirmed anomalies only, so
  the Isolation Forest's own flags never prune its training data (the
  experiment comparing this was started but not finished; script idea:
  replay one healthy and one faulty agent for 480-720 ticks with each
  gating variant and compare healthy isolation rate vs. faults caught).
- Make `task_completion_rate` a rolling window (e.g. last 50 outcomes) in
  `behavior_analysis/features.py` instead of lifetime cumulative, and
  give `comms_frequency` a scale that is not saturated by heartbeats
  alone (count real messages, or divide by a larger constant). Note the
  GRU and federated models use the same feature vector, so retrain /
  re-pretrain after changing it.
- Add a long-run check to `ml_eval.py` (e.g. `--long-ticks 720`, report
  healthy isolation rate in the second half) so this cannot regress
  silently.

## 2. Duplicate collusion reviews pile up (MEDIUM)

`collusion_detection` created 50 pending reviews for the same pair
(agent-worker-2 / agent-worker-3) in one live run, one per analysis
window while the group stayed flagged. The dashboard's "Pending reviews"
count is therefore inflated.

**Suggested fix.** Before inserting a review, check for an existing
`pending` review for the same group and update it (windows persisted,
severity, pair scores) instead of adding a new row. Add a test.

## 3. Incident Detective: early memory leaks come back `unknown` (LOW)

`benchmark/incident_scorecard.txt`: llm_rag scores 32/35 (91%) on the test
split with 0 confident-wrong answers. Two of the three misses are memory
leaks reported as `unknown`. The runbook says OOM_KILLED /
PROCESS_RESTART "confirm" a leak; the model treats them as required, but
those codes only appear once memory passes ~85%, and these snapshots
catch the leak at 54-65%.

**Suggested fix.** One sentence in
`services/incident_detective/runbooks/02_memory_leak.md`: their absence
early in a leak does not rule it out. Then rerun
`python benchmark/run.py --mode llm_rag` (about 50 minutes on the NVIDIA
free tier) and check `python benchmark/score.py --retrieval` still shows
31/31.

## 4. Benchmark run for `llm` mode is incomplete (LOW)

`benchmark/results/llm.jsonl` has 13 of 35 cases that failed on the
NVIDIA free-tier rate limit (they show as errors, not wrong answers).
Finish with:

```bash
python benchmark/run.py --mode llm --split test --retry-errors --pause 10
python benchmark/score.py > benchmark/incident_scorecard.txt
```

Run only one benchmark at a time: two in parallel exceed the free-tier
rate limit.

## 5. Scorecard shows the rules baseline at 6% (LOW, reporting only)

`score.py` applies the confidence floor tuned on llm_rag (0.75) to every
mode. The rules baseline always reports confidence 0.6-0.7, so every rules
answer is downgraded to `unknown`. Either report rules at floor 0 (it has
no calibrated confidence) or tune the floor per mode.

## Notes for whoever picks this up

- LLM settings live in `.env` (gitignored): `LLM_BASE_URL`, `LLM_MODEL`
  (currently `minimaxai/minimax-m3.1-flash` on NVIDIA's free endpoint),
  `LLM_API_KEY`. Never commit `.env`.
- Test suite: `python -m pytest -q tests/` (229 passing at this commit).
