"""The LangGraph loop with a scripted stand-in for the LLM (no network)."""
import graph
from graph import MAX_TOOL_CALLS, LLMError, Usage, investigate
from test_incidents import snapshot, twin
from tools import Toolset


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def chat_json(self, system, user, usage: Usage, timeout_s):
        self.prompts.append(user)
        usage.add(None)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


HYP = {"hypotheses": [{"cause": "slow_dependency", "why": "dep latency"}, {"cause": "memory_leak", "why": "?"}],
       "plan": [{"tool": "compare_peers", "args": {"agent_id": "x"}}, {"tool": "get_changes", "args": {"agent_id": "x"}}]}
TESTED = {"hypotheses": [{"cause": "slow_dependency", "status": "supported", "evidence_ids": []},
                         {"cause": "memory_leak", "status": "refuted"}], "plan": []}


def tools():
    return Toolset("inc", snapshot(twin("x", dep=900, codes=("UPSTREAM_TIMEOUT", None))))


def test_happy_path_produces_a_validated_report():
    report = {"root_cause": "slow_dependency", "summary": "s", "confidence": 0.9,
              "evidence_ids": ["met-x-dependency", "peer-x-dependency_latency_ms_mean"],
              "rejected_hypotheses": ["memory_leak"], "knowledge_refs": []}
    out = investigate(tools(), ScriptedLLM(HYP, TESTED, report))
    assert out.validated.valid and out.validated.report.root_cause == "slow_dependency"
    assert out.tool_calls == 4 and out.usage.calls == 3


def test_invented_evidence_is_caught_by_the_validator():
    report = {"root_cause": "slow_dependency", "summary": "s", "confidence": 0.9,
              "evidence_ids": ["met-x-dependency", "dep-trace-7"], "rejected_hypotheses": [], "knowledge_refs": []}
    out = investigate(tools(), ScriptedLLM(HYP, TESTED, report))
    assert out.validated.report.root_cause == "unknown" and out.validated.proposed_cause == "slow_dependency"


def test_tool_budget_is_enforced_even_if_the_model_asks_for_more():
    greedy = {"hypotheses": HYP["hypotheses"], "plan": [{"tool": "get_trust", "args": {"agent_id": "x"}}] * 20}
    more = {"hypotheses": TESTED["hypotheses"], "plan": [{"tool": "get_security", "args": {"agent_id": "x"}}] * 20}
    report = {"root_cause": "unknown", "summary": "s", "confidence": 0.2}
    out = investigate(tools(), ScriptedLLM(greedy, more, more, report))
    assert out.tool_calls == MAX_TOOL_CALLS


def test_only_one_hypothesis_is_padded_to_two():
    one = {"hypotheses": [{"cause": "slow_dependency", "why": "x"}], "plan": []}
    llm = ScriptedLLM(one, TESTED, {"root_cause": "unknown", "summary": "s", "confidence": 0.1})
    investigate(tools(), llm)
    assert "no_fault" in llm.prompts[1]  # the padded alternative reached the test step


def test_llm_failure_ends_in_unknown_not_a_crash():
    out = investigate(tools(), ScriptedLLM(LLMError("rate limited")))
    assert out.validated.report.root_cause == "unknown" and out.error


def test_garbage_report_becomes_unknown():
    out = investigate(tools(), ScriptedLLM(HYP, TESTED, {"root_cause": "gremlins"}))
    assert out.validated.report.root_cause == "unknown"


def test_the_model_never_gets_a_write_tool():
    names = set(tools().catalog())
    assert names == {"get_signals", "get_metrics", "get_trust", "get_security", "get_changes", "compare_peers", "compare_agents"}
    assert not any(w in n for n in names for w in ("isolate", "restart", "set", "update", "delete"))


def test_rag_mode_retrieves_runbooks_up_front():
    calls = []

    def search(q, k):
        calls.append(q)
        return [{"id": "kb-01_slow_dependency-symptoms", "title": "Slow dependency / Symptoms", "chunk": "c", "score": 0.7}]

    t = Toolset("inc", snapshot(twin("x", dep=900, codes=("UPSTREAM_TIMEOUT", None))), search=search)
    report = {"root_cause": "slow_dependency", "summary": "s", "confidence": 0.9,
              "evidence_ids": ["met-x-dependency", "met-x-outcomes"], "knowledge_refs": ["kb-01_slow_dependency-symptoms"]}
    out = investigate(t, ScriptedLLM(HYP, TESTED, report))
    assert calls and "dependency latency far above peers" in calls[0]
    assert out.validated.valid and out.validated.report.knowledge_refs == ["kb-01_slow_dependency-symptoms"]


def test_symptom_query_describes_a_quiet_agent_as_normal():
    assert "metrics in line with peers" in graph.symptom_query(snapshot(twin("x")))


def test_retry_after_header_is_read():
    from types import SimpleNamespace

    from graph import _retry_after

    exc = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "12"}))
    assert _retry_after(exc) == 12.0
    assert _retry_after(SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "soon"}))) == 0.0
    assert _retry_after(ValueError("no response")) == 0.0
