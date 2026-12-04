from report import CONFIDENCE_FLOOR, Report, parse, validate

KNOWN = {"met-x-memory", "met-x-outcomes", "sig-anomaly"}


def rep(**kw):
    base = dict(root_cause="memory_leak", summary="s", confidence=0.8,
                evidence_ids=["met-x-memory", "met-x-outcomes"])
    return Report(**{**base, **kw})


def test_well_supported_report_passes_unchanged():
    v = validate(rep(), KNOWN, set())
    assert v.valid and v.report.root_cause == "memory_leak" and v.problems == []


def test_invented_evidence_id_sinks_the_cause_even_with_enough_real_ones():
    v = validate(rep(evidence_ids=["met-x-memory", "met-x-outcomes", "made-up"]), KNOWN, set())
    assert not v.valid and v.report.root_cause == "unknown"
    assert v.report.evidence_ids == ["met-x-memory", "met-x-outcomes"]
    v = validate(rep(evidence_ids=["met-x-memory", "made-up"]), KNOWN, set())
    assert not v.valid and v.report.root_cause == "unknown" and v.proposed_cause == "memory_leak"
    assert v.report.evidence_ids == ["met-x-memory"]


def test_duplicate_ids_do_not_count_twice():
    assert validate(rep(evidence_ids=["met-x-memory", "met-x-memory"]), KNOWN, set()).report.root_cause == "unknown"


def test_low_confidence_becomes_unknown():
    v = validate(rep(confidence=CONFIDENCE_FLOOR - 0.01), KNOWN, set())
    assert v.report.root_cause == "unknown"
    assert validate(rep(confidence=0.5), KNOWN, set(), confidence_floor=0.4).report.root_cause == "memory_leak"


def test_unknown_needs_no_evidence():
    v = validate(rep(root_cause="unknown", confidence=0.1, evidence_ids=[]), KNOWN, set())
    assert v.valid and v.report.root_cause == "unknown"


def test_knowledge_refs_must_have_been_retrieved():
    v = validate(rep(knowledge_refs=["kb-1", "kb-9"]), KNOWN, {"kb-1"})
    assert not v.valid and v.report.knowledge_refs == ["kb-1"]
    # SPEC: every id must exist -- a fabricated citation sinks the cause
    assert v.report.root_cause == "unknown"


def test_parse_rejects_out_of_schema_output():
    assert parse({"root_cause": "gremlins", "summary": "s", "confidence": 0.9}) is None
    assert parse({"root_cause": "no_fault", "summary": "s", "confidence": 1.5}) is None
    assert parse({"root_cause": "no_fault", "summary": "s", "confidence": 0.9}).root_cause == "no_fault"


def test_retrieved_kb_id_in_evidence_is_moved_not_fatal():
    rep = Report(root_cause="memory_leak", summary="s", confidence=0.9,
                 evidence_ids=["ev-1", "ev-2", "kb-a"], rejected_hypotheses=[], knowledge_refs=[])
    v = validate(rep, {"ev-1", "ev-2"}, {"kb-a"}, confidence_floor=0.6)
    assert v.valid and v.report.root_cause == "memory_leak"
    assert v.report.evidence_ids == ["ev-1", "ev-2"] and v.report.knowledge_refs == ["kb-a"]


def test_kb_id_does_not_count_as_evidence():
    rep = Report(root_cause="memory_leak", summary="s", confidence=0.9,
                 evidence_ids=["ev-1", "kb-a"], rejected_hypotheses=[], knowledge_refs=[])
    v = validate(rep, {"ev-1"}, {"kb-a"}, confidence_floor=0.6)
    assert v.report.root_cause == "unknown"
