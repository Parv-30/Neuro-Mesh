"""Root-cause report schema and validation (SPEC section 8).

The validator is the guard against a weak or over-confident model: it
never trusts the report's own claims about evidence.
- every evidence id must be one a tool actually returned, and every
  knowledge ref a document search actually returned -- one fabricated id
  sinks the whole cause (a model that invents evidence is not trusted on
  the rest);
- any cause other than "unknown" needs at least two evidence items;
- below CONFIDENCE_FLOOR the cause becomes "unknown".
A report that fails is downgraded to "unknown", not rejected, and the
reasons are kept so an operator can see why.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

RootCause = Literal[
    "slow_dependency", "memory_leak", "bad_config", "message_flood",
    "silent_crash", "collusion", "no_fault", "unknown",
]
ROOT_CAUSES: tuple[str, ...] = RootCause.__args__  # type: ignore[attr-defined]

# Starting value from the SPEC; tuned on tuning-split benchmark cases (never
# the test split) -- see benchmark/README.md.
CONFIDENCE_FLOOR = 0.6
MIN_EVIDENCE = 2


class Report(BaseModel):
    root_cause: RootCause
    summary: str
    confidence: float = Field(ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    rejected_hypotheses: list[str] = Field(default_factory=list)
    knowledge_refs: list[str] = Field(default_factory=list)


class ValidatedReport(BaseModel):
    report: Report
    proposed_cause: str  # what the investigator said before validation
    valid: bool
    problems: list[str] = Field(default_factory=list)


def unknown(summary: str, evidence_ids: list[str] | None = None, rejected: list[str] | None = None) -> Report:
    return Report(root_cause="unknown", summary=summary, confidence=0.0,
                  evidence_ids=evidence_ids or [], rejected_hypotheses=rejected or [])


def parse(raw: dict) -> Report | None:
    try:
        return Report.model_validate(raw)
    except ValidationError:
        return None


def validate(
    report: Report,
    known_evidence: set[str],
    known_knowledge: set[str],
    confidence_floor: float = CONFIDENCE_FLOOR,
) -> ValidatedReport:
    problems = []
    # A knowledge id that search really returned but was filed under
    # evidence_ids is moved to knowledge_refs: it is not fabricated, but
    # it is not evidence about this incident either, so it never counts
    # towards MIN_EVIDENCE.
    misfiled = [e for e in report.evidence_ids if e not in known_evidence and e in known_knowledge]
    if misfiled:
        report = report.model_copy(update={
            "evidence_ids": [e for e in report.evidence_ids if e not in misfiled],
            "knowledge_refs": list(dict.fromkeys([*report.knowledge_refs, *misfiled])),
        })
    bad_ev = [e for e in report.evidence_ids if e not in known_evidence]
    if bad_ev:
        problems.append(f"evidence ids never returned by a tool: {bad_ev}")
    bad_kb = [k for k in report.knowledge_refs if k not in known_knowledge]
    if bad_kb:
        problems.append(f"knowledge refs never returned by search: {bad_kb}")
    good_ev = [e for e in dict.fromkeys(report.evidence_ids) if e in known_evidence]
    good_kb = [k for k in dict.fromkeys(report.knowledge_refs) if k in known_knowledge]

    if report.root_cause != "unknown" and len(good_ev) < MIN_EVIDENCE:
        problems.append(f"'{report.root_cause}' cites {len(good_ev)} valid evidence item(s); needs {MIN_EVIDENCE}")
    if report.root_cause != "unknown" and report.confidence < confidence_floor:
        problems.append(f"confidence {report.confidence:.2f} is below {confidence_floor}")

    if problems and report.root_cause != "unknown":
        final = Report(
            root_cause="unknown",
            summary=f"Not enough support to name a cause (proposed: {report.root_cause}). {report.summary}",
            confidence=report.confidence,
            evidence_ids=good_ev,
            rejected_hypotheses=report.rejected_hypotheses,
            knowledge_refs=good_kb,
        )
        return ValidatedReport(report=final, proposed_cause=report.root_cause, valid=False, problems=problems)
    final = report.model_copy(update={"evidence_ids": good_ev, "knowledge_refs": good_kb})
    return ValidatedReport(report=final, proposed_cause=report.root_cause, valid=not problems, problems=problems)
