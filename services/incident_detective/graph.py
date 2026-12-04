"""LangGraph investigation loop (SPEC section 7):

    gather -> hypothesise -> test (-> test) -> report

- gather       no LLM: the signals and the flagged agent's metrics; in
               RAG mode also the runbooks matching what stands out.
- hypothesise  LLM proposes at least two competing causes and which
               read-only tools would tell them apart.
- test         runs those tools, then the LLM marks each hypothesis
               supported / refuted / open. It may ask for one more round.
- report       LLM writes the report; report.validate() then checks every
               id it cites. Anything unsupported becomes "unknown".

Hard limits: MAX_TOOL_CALLS tool calls and DEADLINE_S seconds in total.
Hitting either ends the investigation with "unknown".

The model only reads and explains. It has no tool that changes anything;
decision_engine alone acts on the mesh.

Model, endpoint and key come from LLM_MODEL / LLM_BASE_URL / LLM_API_KEY
(any OpenAI-compatible API). JSON-mode chat is used instead of native tool
calling: small free models are unreliable at tool calling, and the
validator catches anything malformed either way.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from report import ROOT_CAUSES, Report, ValidatedReport, parse, unknown, validate
from tools import Toolset

MAX_TOOL_CALLS = 6
DEADLINE_S = 90.0
MAX_TEST_ROUNDS = 2
LLM_RETRIES = 4


# ------------------------------------------------------------------ LLM ---
@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, u: Any) -> None:
        self.calls += 1
        if u is not None:
            self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(u, "completion_tokens", 0) or 0


class LLMError(RuntimeError):
    pass


class LLM:
    """Thin JSON-mode client over any OpenAI-compatible endpoint."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.model = model or os.environ.get("LLM_MODEL", "")
        key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.model or not key:
            raise LLMError("LLM_MODEL and LLM_API_KEY must be set")
        self._client = OpenAI(base_url=base_url or os.environ.get("LLM_BASE_URL") or None, api_key=key,
                              max_retries=0)

    def chat_json(self, system: str, user: str, usage: Usage, timeout_s: float) -> dict:
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        last: Exception | None = None
        retry_after = 0.0
        for attempt in range(LLM_RETRIES):
            if timeout_s <= 1:
                raise LLMError("deadline reached")
            started = time.monotonic()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    temperature=0,
                    timeout=timeout_s,
                )
                usage.add(resp.usage)
                text = resp.choices[0].message.content or ""
                return _loads(text)
            except (APIStatusError, APIConnectionError, APITimeoutError) as exc:
                last = exc
                status = getattr(exc, "status_code", None)
                if status is not None and status not in (408, 429, 500, 502, 503, 504):
                    raise LLMError(f"LLM request failed: {status}") from exc
                retry_after = _retry_after(exc)
            except ValueError as exc:  # unparseable JSON: ask again
                last = exc
            timeout_s -= time.monotonic() - started
            backoff = min(max(2 ** attempt * 2, retry_after), max(0.0, timeout_s - 5))
            if backoff > 0:
                time.sleep(backoff)
                timeout_s -= backoff
        raise LLMError(f"LLM unavailable after {LLM_RETRIES} attempts: {type(last).__name__}")


def _retry_after(exc: Exception) -> float:
    """Seconds from a 429/503 Retry-After header (0 when absent or unparseable)."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return max(0.0, float(headers.get("retry-after", 0)))
    except (TypeError, ValueError):
        return 0.0


def _loads(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


# -------------------------------------------------------------- prompts ---
SYSTEM = f"""You are an incident investigator for a multi-agent system ("the mesh").
The mesh flagged one or more agents. Find the root cause from evidence, or say "unknown".

You can only READ. You never isolate, restart or change anything; another component decides actions.

Possible root causes: {", ".join(ROOT_CAUSES)}.
- slow_dependency: the agent's downstream dependency is slow (high dependency latency, UPSTREAM_TIMEOUT failures).
- memory_leak: memory climbs steadily (often OOM_KILLED / PROCESS_RESTART), latency rises with it.
- bad_config: a config change to THIS agent shortly before failures, with CONFIG_INVALID errors.
  A change that merely happened nearby is a suspect, not proof.
- message_flood: sustained, very high message volume from the agent.
- silent_crash: the agent stopped reporting entirely (PROCESS_EXIT, missed heartbeats).
- collusion: two or more agents acting in lock-step (flagged by collusion detection).
- no_fault: the flag was a false alarm; metrics are in line with peers.
- unknown: evidence does not support one cause over the others.

Rules:
- Base every claim on evidence items you were shown, citing their exact evidence_id values.
- Keep at least two hypotheses open until evidence rules one out.
- Isolated error codes happen on healthy agents too; look for a sustained pattern versus peers.
- Reply with a single JSON object only."""


def _tool_menu(tools: Toolset) -> str:
    lines = [
        "get_signals() - what the mesh flagged, grouped by kind",
        "get_metrics(agent_id) - latency, dependency latency, memory trend, messages, outcomes, error codes, liveness",
        "get_trust(agent_id) - Bayesian trust score and why",
        "get_security(agent_id) - security score and which rules fired",
        "get_changes(agent_id, minutes) - config changes and deployments for the agent or the whole mesh",
        "compare_peers(agent_id) - the agent's numbers vs the median of the other agents",
        "compare_agents(agent_a, agent_b) - do two agents move in lock-step (message bursts, outcomes) vs a baseline",
    ]
    if "search_knowledge" in tools.catalog():
        lines.append("search_knowledge(query, k) - runbooks and past incident reports (cite knowledge_id values)")
    return "\n".join(f"- {line}" for line in lines)


def _evidence_block(evidence: list[dict]) -> str:
    return "\n".join(
        f"[{e.get('evidence_id') or e.get('knowledge_id')}] {e.get('text') or e.get('title', '')}"
        + (f"\n    {e['text'][:600]}" if e.get("knowledge_id") else "")
        for e in evidence
    ) or "(none yet)"


# ---------------------------------------------------------------- graph ---
class State(TypedDict, total=False):
    tools: Toolset
    llm: LLM
    usage: Usage
    started: float
    tool_calls: int
    evidence: list[dict]
    hypotheses: list[dict]
    plan: list[dict]
    rounds: int
    trace: list[dict]
    report: Report
    error: str


def _remaining(state: State) -> float:
    return DEADLINE_S - (time.monotonic() - state["started"])


def _call_tool(state: State, name: str, args: dict) -> list[dict]:
    if state["tool_calls"] >= MAX_TOOL_CALLS:
        return []
    fn = state["tools"].catalog().get(name)
    state["tool_calls"] += 1
    if fn is None:
        state["trace"].append({"tool": name, "args": args, "error": "no such tool"})
        return []
    allowed = {"get_signals": [], "get_metrics": ["agent_id"], "get_trust": ["agent_id"],
               "get_security": ["agent_id"], "get_changes": ["agent_id", "minutes"],
               "compare_peers": ["agent_id"], "compare_agents": ["agent_a", "agent_b"], "search_knowledge": ["query", "k"]}[name]
    clean = {k: v for k, v in (args or {}).items() if k in allowed}
    try:
        out = fn(**clean)
    except TypeError as exc:
        state["trace"].append({"tool": name, "args": clean, "error": str(exc)})
        return []
    state["trace"].append({"tool": name, "args": clean, "returned": len(out)})
    known = {e.get("evidence_id") or e.get("knowledge_id") for e in state["evidence"]}
    new = [e for e in out if (e.get("evidence_id") or e.get("knowledge_id")) not in known]
    state["evidence"] = state["evidence"] + new
    return out


def symptom_query(snapshot: dict) -> str:
    """A plain-words description of what stands out, used to pull the
    relevant runbooks up front. Only describes deviations from peers; it
    does not decide anything."""
    import statistics

    from tools import summarize_twin

    agents = snapshot.get("agent_ids", [])
    kinds = sorted({s["kind"] for s in snapshot.get("signals", [])})
    if not agents:
        return " ".join(kinds)
    me = summarize_twin(snapshot.get("twins", {}).get(agents[0]))
    peers = [summarize_twin(t) for t in snapshot.get("peers", {}).values()]

    def above(key: str, factor: float) -> bool:
        vals = [p[key] for p in peers if p.get(key) is not None]
        return me.get(key) is not None and bool(vals) and me[key] > factor * max(statistics.median(vals), 1e-6)

    words = [k.replace("_", " ") for k in kinds]
    if above("dependency_latency_ms_mean", 3):
        words.append("dependency latency far above peers")
    if (me.get("memory_slope_pct_per_min") or 0) > 2:
        words.append("memory climbing steadily")
    if above("comms_mean", 3):
        words.append("sustained high message volume")
    if above("latency_ms_mean", 1.5):
        words.append("response latency high")
    if me.get("error_codes"):
        words.append("errors " + " ".join(list(me["error_codes"])[:3]))
    if any(c.get("agent_id") in (agents[0], None) for c in snapshot.get("changes", [])):
        words.append("recent config change or deployment")
    if len(agents) > 1:
        words.append("several agents behaving together")
    if len(words) == len(kinds):
        words.append("metrics in line with peers")
    return "; ".join(words)


def gather(state: State) -> State:
    agents = state["tools"].snapshot.get("agent_ids", [])
    _call_tool(state, "get_signals", {})
    if agents:
        _call_tool(state, "get_metrics", {"agent_id": agents[0]})
    if len(agents) >= 2:  # a group was flagged together: are they in lock-step?
        _call_tool(state, "compare_agents", {"agent_a": agents[0], "agent_b": agents[1]})
    # RAG mode: look up runbooks for what stands out before hypothesising
    if "search_knowledge" in state["tools"].catalog():
        _call_tool(state, "search_knowledge", {"query": symptom_query(state["tools"].snapshot), "k": 3})
    return state


def hypothesise(state: State) -> State:
    agents = state["tools"].snapshot.get("agent_ids", [])
    budget = MAX_TOOL_CALLS - state["tool_calls"]
    user = f"""Flagged agent(s): {", ".join(agents)}

Evidence so far:
{_evidence_block(state["evidence"])}

Tools you may request (read-only), at most {budget} calls left in total:
{_tool_menu(state["tools"])}

Propose AT LEAST TWO competing hypotheses (root causes from the list) and a short test plan:
the tool calls that would best tell them apart. Use at most {min(budget, 3)} calls now.
JSON: {{"hypotheses": [{{"cause": "...", "why": "..."}}, ...],
        "plan": [{{"tool": "...", "args": {{...}}}}, ...]}}"""
    out = state["llm"].chat_json(SYSTEM, user, state["usage"], _remaining(state))
    hyps = [h for h in out.get("hypotheses", []) if isinstance(h, dict) and h.get("cause") in ROOT_CAUSES]
    if len(hyps) < 2:  # keep two alive no matter what the model did
        fallback = [c for c in ("no_fault", "unknown") if c not in {h["cause"] for h in hyps}]
        hyps += [{"cause": c, "why": "kept open as an alternative"} for c in fallback][: 2 - len(hyps)]
    state["hypotheses"] = [{**h, "status": "open"} for h in hyps]
    state["plan"] = [p for p in out.get("plan", []) if isinstance(p, dict)][: max(0, budget)]
    state["trace"].append({"step": "hypothesise", "hypotheses": [h["cause"] for h in hyps],
                           "plan": state["plan"]})
    return state


def test(state: State) -> State:
    for step in state.get("plan", []):
        _call_tool(state, str(step.get("tool", "")), step.get("args") or {})
    state["plan"] = []
    state["rounds"] = state.get("rounds", 0) + 1
    budget = MAX_TOOL_CALLS - state["tool_calls"]
    can_continue = budget > 0 and state["rounds"] < MAX_TEST_ROUNDS
    hyp_lines = "\n".join(f"- {h['cause']}: {h.get('why', '')}" for h in state["hypotheses"])
    user = f"""Hypotheses:
{hyp_lines}

Evidence:
{_evidence_block(state["evidence"])}

For each hypothesis decide: "supported", "refuted" or "open", citing evidence_ids.
""" + (f"""If two or more are still open and more evidence would separate them, request up to {budget}
more read-only calls in "plan" (tools: {", ".join(state["tools"].catalog())}). Otherwise leave "plan" empty.
""" if can_continue else 'No more tool calls are available; leave "plan" empty.\n') + """JSON: {"hypotheses": [{"cause": "...", "status": "...", "evidence_ids": [...], "why": "..."}],
       "plan": [{"tool": "...", "args": {...}}]}"""
    out = state["llm"].chat_json(SYSTEM, user, state["usage"], _remaining(state))
    by_cause = {h.get("cause"): h for h in out.get("hypotheses", []) if isinstance(h, dict)}
    for h in state["hypotheses"]:
        upd = by_cause.get(h["cause"])
        if upd and upd.get("status") in ("supported", "refuted", "open"):
            h.update(status=upd["status"], why=upd.get("why", h.get("why", "")),
                     evidence_ids=upd.get("evidence_ids", []))
    state["plan"] = [p for p in out.get("plan", []) if isinstance(p, dict)][:budget] if can_continue else []
    state["trace"].append({"step": "test", "round": state["rounds"],
                           "status": {h["cause"]: h["status"] for h in state["hypotheses"]},
                           "plan": state["plan"]})
    return state


def after_test(state: State) -> str:
    return "test" if state.get("plan") else "report"


def write_report(state: State) -> State:
    hyp_lines = "\n".join(f"- {h['cause']}: {h['status']} — {h.get('why', '')}" for h in state["hypotheses"])
    kb = "search_knowledge" in state["tools"].catalog()
    user = f"""Hypotheses after testing:
{hyp_lines}

Evidence:
{_evidence_block(state["evidence"])}

Write the final report. Cite at least two evidence_ids for any cause other than "unknown".
Use "unknown" if the evidence does not clearly favour one cause. Confidence is your probability (0-1)
that root_cause is right. List refuted causes in rejected_hypotheses.
{"Put knowledge_id values (kb-...) you relied on in knowledge_refs, never in evidence_ids: evidence_ids are only ids from the Evidence list above." if kb else "Leave knowledge_refs empty."}
JSON: {{"root_cause": "...", "summary": "2-3 plain sentences", "confidence": 0.0,
        "evidence_ids": [...], "rejected_hypotheses": [...], "knowledge_refs": [...]}}"""
    out = state["llm"].chat_json(SYSTEM, user, state["usage"], _remaining(state))
    state["report"] = parse(out) or unknown("The investigator's report did not match the schema.")
    state["trace"].append({"step": "report", "proposed": state["report"].root_cause})
    return state


def build_graph():
    g = StateGraph(State)
    g.add_node("gather", gather)
    g.add_node("hypothesise", hypothesise)
    g.add_node("test", test)
    g.add_node("report", write_report)
    g.set_entry_point("gather")
    g.add_edge("gather", "hypothesise")
    g.add_edge("hypothesise", "test")
    g.add_conditional_edges("test", after_test, {"test": "test", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


_GRAPH = None


@dataclass
class Outcome:
    validated: ValidatedReport
    usage: Usage
    seconds: float
    tool_calls: int
    trace: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    error: str | None = None


def investigate(tools: Toolset, llm: LLM, confidence_floor: float | None = None) -> Outcome:
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    state: State = {"tools": tools, "llm": llm, "usage": Usage(), "started": time.monotonic(), "tool_calls": 0,
                    "evidence": [], "hypotheses": [], "plan": [], "rounds": 0, "trace": []}
    error = None
    try:
        state = _GRAPH.invoke(state, {"recursion_limit": 12})
        rep = state["report"]
    except LLMError as exc:
        error = str(exc)
        rep = unknown(f"Investigation stopped: {exc}.", rejected=[])
    kw = {} if confidence_floor is None else {"confidence_floor": confidence_floor}
    validated = validate(rep, set(tools.seen), set(tools.knowledge_seen), **kw)
    return Outcome(validated, state["usage"], time.monotonic() - state["started"], state["tool_calls"],
                   state.get("trace", []), state.get("evidence", []), error)
