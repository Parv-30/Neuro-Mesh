from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

import selection
from neurotrust_common import EventBus, get_logger, get_settings
from neurotrust_common.schemas import AgentRoleChangeRequested, DecisionAction

SERVICE_NAME = "leader_reassignment"
AGENT_REGISTRY_URL = "http://agent_registry:8000"
TRUST_PREDICTION_URL = "http://trust_prediction:8000"

settings = get_settings(SERVICE_NAME)
log = get_logger(SERVICE_NAME, settings.log_level)
bus = EventBus(settings.rabbitmq_url, SERVICE_NAME)


async def _candidate_scores(client: httpx.AsyncClient, exclude_agent_id: str) -> dict[str, float]:
    """Trust score of every active worker except the outgoing leader
    (system doc §4.8). Capability matching is deferred -- one flat team.
    """
    resp = await client.get(f"{AGENT_REGISTRY_URL}/agents", params={"role": "worker", "status": "active"})
    resp.raise_for_status()
    scores: dict[str, float] = {}
    for candidate in resp.json():
        agent_id = candidate["agent_id"]
        if agent_id == exclude_agent_id:
            continue
        trust_resp = await client.get(f"{TRUST_PREDICTION_URL}/trust/{agent_id}")
        scores[agent_id] = trust_resp.json()["trust_score"] if trust_resp.status_code == 200 else 0.5
    return scores


async def _is_vacated(client: httpx.AsyncClient, agent_id: str) -> bool:
    """The seat is empty when the outgoing leader is isolated (or gone)."""
    resp = await client.get(f"{AGENT_REGISTRY_URL}/agents/{agent_id}")
    if resp.status_code != 200:
        return True
    return resp.json()["status"] != "active"


async def on_decision(event: DecisionAction) -> None:
    if event.action != "reassign_leader":
        return

    async with httpx.AsyncClient(timeout=10) as client:
        scores = await _candidate_scores(client, exclude_agent_id=event.agent_id)
        # isolation publishes its own AgentIsolationRequested before this
        # decision; the rule string is a fallback in case registry hasn't
        # applied it yet
        vacated = "isolated" in event.rule or await _is_vacated(client, event.agent_id)

    promoted = selection.choose_new_leader(scores, vacated=vacated)
    if promoted is None:
        log.warning(
            "leader kept: no candidate meets the leader threshold",
            extra={"trace": {"agent_id": event.agent_id, "candidates": scores, "vacated": vacated}},
        )
        return

    # Role change is a write/trigger, not a query -- flows through the
    # event bus (system doc §2/§12) rather than a direct PATCH; the
    # candidate lookups above stay REST since they're read-only queries.
    await bus.publish(AgentRoleChangeRequested(agent_id=event.agent_id, role="worker"))
    await bus.publish(AgentRoleChangeRequested(agent_id=promoted, role="leader"))

    log.info(
        "leader reassigned",
        extra={
            "trace": {
                "demoted": event.agent_id,
                "promoted": promoted,
                "promoted_trust": scores[promoted],
                "vacated": vacated,
                "rule": event.rule,
                "inputs": event.inputs,
            }
        },
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    await bus.connect()
    await bus.subscribe(["decision.action"], DecisionAction, on_decision)
    log.info("leader_reassignment started")
    yield
    await bus.close()


app = FastAPI(title="Leader Reassignment Service", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}
