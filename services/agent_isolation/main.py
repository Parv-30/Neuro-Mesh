import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI

import recovery
from neurotrust_common import EventBus, get_logger, get_settings
from neurotrust_common.locks import KeyedLock
from neurotrust_common.schemas import DecisionAction, SecurityRiskUpdate

SERVICE_NAME = "agent_isolation"
AGENT_REGISTRY_URL = "http://agent_registry:8000"

settings = get_settings(SERVICE_NAME)
log = get_logger(SERVICE_NAME, settings.log_level)
bus = EventBus(settings.rabbitmq_url, SERVICE_NAME)

# Tracks only CURRENTLY isolated agents -- in-memory, same tradeoff as
# decision_engine's cooldown dict. Seeded from the registry on startup so
# a service restart doesn't lose track of who's isolated.
_isolated: dict[str, recovery.RecoveryState] = {}
_agent_locks = KeyedLock()


async def on_decision(event: DecisionAction) -> None:
    if event.action != "isolate":
        return

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.patch(f"{AGENT_REGISTRY_URL}/agents/{event.agent_id}/isolate")
        if resp.status_code != 200:
            log.warning(
                "isolate call failed",
                extra={"trace": {"agent_id": event.agent_id, "status_code": resp.status_code}},
            )
            return

    async with _agent_locks.get(event.agent_id):
        _isolated[event.agent_id] = recovery.RecoveryState()
    log.info(
        "agent isolated",
        extra={"trace": {"agent_id": event.agent_id, "rule": event.rule, "inputs": event.inputs}},
    )

    # Removes agent from active task pool (system doc §4.10) -- reuse
    # task_redistribution's existing logic rather than duplicating it by
    # republishing the same decision it already knows how to act on. The
    # CDT keeps observing the isolated agent (no change needed there);
    # only its eligibility as a task/leadership candidate is affected,
    # which agent_registry's status="isolated" already excludes it from
    # everywhere candidates are queried (role=worker, status=active).
    await bus.publish(
        DecisionAction(
            agent_id=event.agent_id,
            role=event.role,
            action="redistribute_tasks",
            rule="agent isolated -- pulling its active task",
            inputs=event.inputs,
        )
    )

    if event.role == "leader":
        # An isolated leader also leaves the leader role vacant -- reuse
        # leader_reassignment the same way, for the same reason.
        await bus.publish(
            DecisionAction(
                agent_id=event.agent_id,
                role=event.role,
                action="reassign_leader",
                rule="agent isolated -- leader role vacated",
                inputs=event.inputs,
            )
        )


async def on_security_risk(event: SecurityRiskUpdate) -> None:
    async with _agent_locks.get(event.agent_id):
        if event.agent_id not in _isolated:
            return  # only track agents we know are currently isolated

        state, should_reinstate = recovery.update(
            _isolated[event.agent_id], event.combined_risk, datetime.now(timezone.utc)
        )
        if not should_reinstate:
            _isolated[event.agent_id] = state
            return

        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.patch(f"{AGENT_REGISTRY_URL}/agents/{event.agent_id}/reinstate")
            if resp.status_code != 200:
                log.warning(
                    "reinstate call failed",
                    extra={"trace": {"agent_id": event.agent_id, "status_code": resp.status_code}},
                )
                return

        del _isolated[event.agent_id]

    log.info(
        "agent reinstated",
        extra={"trace": {"agent_id": event.agent_id, "combined_risk": event.combined_risk}},
    )


async def _seed_isolated_agents() -> None:
    """A restart loses the in-memory tracking dict -- reload it from the
    registry so currently-isolated agents stay tracked for recovery
    instead of getting stuck isolated forever until the next fresh flag.
    """
    async with httpx.AsyncClient(timeout=10) as client:
        for attempt in range(30):
            try:
                resp = await client.get(f"{AGENT_REGISTRY_URL}/agents", params={"status": "isolated"})
                if resp.status_code == 200:
                    for agent in resp.json():
                        _isolated[agent["agent_id"]] = recovery.RecoveryState()
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await _seed_isolated_agents()
    await bus.connect()
    await bus.subscribe(["decision.action"], DecisionAction, on_decision)
    await bus.subscribe(["security.risk_update"], SecurityRiskUpdate, on_security_risk)
    log.info("agent_isolation started", extra={"trace": {"seeded_isolated": list(_isolated)}})
    yield
    await bus.close()


app = FastAPI(title="Agent Isolation Service", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}
