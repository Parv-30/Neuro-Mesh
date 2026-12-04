from neurotrust_common.schemas import AgentMetricsSample, AgentTaskOutcome, ConfigChanged, IncidentReported


def test_new_metric_fields_are_optional_for_old_producers():
    m = AgentMetricsSample(agent_id="a", response_latency_ms=1, resource_utilization_pct=2, comms_count=0)
    assert m.memory_usage_pct is None and m.dependency_latency_ms is None
    assert AgentTaskOutcome(agent_id="a", outcome="success").error_code is None


def test_change_and_incident_events_round_trip():
    c = ConfigChanged(change_id="chg-1", agent_id=None, kind="deployment", summary="mesh v2")
    assert ConfigChanged.model_validate_json(c.model_dump_json()) == c
    assert ConfigChanged.routing_key == "change.applied"
    r = IncidentReported(incident_id="inc-1", agent_ids=["a"], root_cause="unknown", confidence=0.0)
    assert IncidentReported.routing_key == "incident.reported"
    assert IncidentReported.model_validate_json(r.model_dump_json()) == r
