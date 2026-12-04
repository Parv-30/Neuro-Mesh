import asyncio
import itertools
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import select

import reviews
import signals
from models import CollusionReview
from neurotrust_common import EventBus, get_logger, get_settings
from neurotrust_common.db import Database
from neurotrust_common.schemas import (
    AgentHeartbeat,
    CollusionReviewDecided,
    AgentMetricsSample,
    AgentTaskOutcome,
    AnomalyScore,
    BehaviorFeatures,
    CollusionFlag,
    CollusionSignalScores,
    TaskGraph,
)

SERVICE_NAME = "collusion_detection"
SNAPSHOT_INTERVAL_S = 5  # matches the heartbeat cadence used as the sampling tick elsewhere
ANALYSIS_INTERVAL_S = 30  # one "window" (ML doc §7) = one analysis pass
HISTORY_CAP = 120

settings = get_settings(SERVICE_NAME)
log = get_logger(SERVICE_NAME, settings.log_level)
bus = EventBus(settings.rabbitmq_url, SERVICE_NAME)
db = Database(settings.postgres_dsn)

# Correlation history and persistence counters are in-memory on purpose: a
# restart starting them over is fine for a signal about RECENT windows. The
# human-review queue is NOT -- it lives in Postgres (collusion_reviews).
_history: dict[str, deque] = {}
_latest_anomaly: dict[str, float] = {}
_latest_features: dict[str, dict] = {}
_latest_role: dict[str, str] = {}
_latest_task: dict[str, str | None] = {}
_comms_since_snapshot: dict[str, int] = {}
_latest_outcome: dict[str, float] = {}
_pair_trackers: dict[tuple[str, str], signals.PairTracker] = {}
_linked_pairs: set[tuple[str, str]] = set()  # from the task graph, order-independent


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


async def on_task_graph(event: TaskGraph) -> None:
    global _linked_pairs
    _linked_pairs = {_pair_key(a, b) for a, b in event.edges}


async def on_heartbeat(event: AgentHeartbeat) -> None:
    _latest_role[event.agent_id] = event.role
    _latest_task[event.agent_id] = event.current_task


async def on_anomaly_score(event: AnomalyScore) -> None:
    _latest_anomaly[event.agent_id] = event.reconstruction_error
    _latest_role[event.agent_id] = event.role


async def on_behavior_features(event: BehaviorFeatures) -> None:
    _latest_features[event.agent_id] = event.model_dump()
    _latest_role[event.agent_id] = "leader" if event.role_flag == 1 else "worker"


async def on_metrics_sample(event: AgentMetricsSample) -> None:
    _comms_since_snapshot[event.agent_id] = _comms_since_snapshot.get(event.agent_id, 0) + event.comms_count


async def on_task_outcome(event: AgentTaskOutcome) -> None:
    _latest_outcome[event.agent_id] = 1.0 if event.outcome == "success" else 0.0


async def _snapshot_tick() -> None:
    while True:
        await asyncio.sleep(SNAPSHOT_INTERVAL_S)
        now = time.monotonic()
        known_agents = set(_latest_features) | set(_latest_anomaly)
        for agent_id in known_agents:
            sample = signals.AgentSample(
                ts=now,
                anomaly_error=_latest_anomaly.get(agent_id, 0.0),
                feature_vector=_latest_features.get(agent_id, {}),
                comms_count=_comms_since_snapshot.pop(agent_id, 0),
                outcome_success=_latest_outcome.get(agent_id, 0.5),
                role=_latest_role.get(agent_id),
                current_task=_latest_task.get(agent_id),
            )
            _history.setdefault(agent_id, deque(maxlen=HISTORY_CAP)).append(sample)


async def _analysis_tick() -> None:
    while True:
        await asyncio.sleep(ANALYSIS_INTERVAL_S)
        agent_ids = list(_history)
        persisted_pairs: list[tuple[str, str]] = []
        pair_scores: dict[tuple[str, str], signals.CollusionScores] = {}

        for a, b in itertools.combinations(sorted(agent_ids), 2):
            key = _pair_key(a, b)
            scores = signals.compute_pair_signals(list(_history[a]), list(_history[b]), linked=key in _linked_pairs)
            if scores is None:
                continue
            tracker = _pair_trackers.get(key, signals.PairTracker())
            tracker = signals.update_persistence(tracker, scores.is_elevated())
            _pair_trackers[key] = tracker

            if signals.is_persisted(tracker):
                persisted_pairs.append(key)
                pair_scores[key] = scores
                if scores.is_elevated():
                    log.info(
                        "collusion pair persisted",
                        extra={
                            "trace": {
                                "pair": key,
                                "elevated_signals": scores.elevated_count(),
                                "score": scores.weighted_score(),
                            }
                        },
                    )

        for group in signals.connected_components(persisted_pairs):
            group_key = tuple(sorted(group))
            if not await _may_flag(group_key):
                continue

            group_pairs = [p for p in persisted_pairs if p[0] in group and p[1] in group]
            group_severity = sum(pair_scores[p].weighted_score() for p in group_pairs) / len(group_pairs)
            windows_persisted = min(_pair_trackers[p].consecutive_hits for p in group_pairs)

            flag = CollusionFlag(
                group=list(group_key),
                roles={agent_id: _latest_role.get(agent_id, "worker") for agent_id in group_key},
                group_severity=group_severity,
                pair_scores={
                    f"{p[0]}|{p[1]}": CollusionSignalScores(
                        timing_correlation=pair_scores[p].timing_correlation,
                        behavior_similarity=pair_scores[p].behavior_similarity,
                        comms_anomaly=pair_scores[p].comms_anomaly,
                        outcome_corroboration=pair_scores[p].outcome_corroboration,
                    )
                    for p in group_pairs
                },
                windows_persisted=windows_persisted,
            )
            async with db.session() as session:
                session.add(
                    CollusionReview(
                        flagged_at=flag.ts,
                        group_key=reviews.group_key(flag.group),
                        group=flag.group,
                        roles=flag.roles,
                        group_severity=flag.group_severity,
                        pair_scores={k: v.model_dump() for k, v in flag.pair_scores.items()},
                        windows_persisted=flag.windows_persisted,
                        status="pending",
                    )
                )
                await session.commit()
            await bus.publish(flag)
            log.warning(
                "collusion group flagged -- routed to human review, NOT auto-isolated",
                extra={"trace": {"group": group_key, "group_severity": group_severity, "windows_persisted": windows_persisted}},
            )


async def _may_flag(group: tuple[str, ...]) -> bool:
    async with db.session() as session:
        last = (
            await session.execute(
                select(CollusionReview)
                .where(CollusionReview.group_key == reviews.group_key(list(group)))
                .order_by(CollusionReview.flagged_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
    if last is None:
        return True
    last_event_at = last.decided_at if last.status != "pending" and last.decided_at else last.flagged_at
    return reviews.may_flag(last.status, last_event_at, datetime.now(timezone.utc))


@asynccontextmanager
async def lifespan(_: FastAPI):
    await db.create_all()
    await bus.connect()
    await bus.subscribe(["task.graph"], TaskGraph, on_task_graph)
    await bus.subscribe(["agent.heartbeat"], AgentHeartbeat, on_heartbeat)
    await bus.subscribe(["anomaly.score"], AnomalyScore, on_anomaly_score)
    await bus.subscribe(["behavior.features"], BehaviorFeatures, on_behavior_features)
    await bus.subscribe(["agent.metrics_sample"], AgentMetricsSample, on_metrics_sample)
    await bus.subscribe(["agent.task_outcome"], AgentTaskOutcome, on_task_outcome)
    snapshot_task = asyncio.create_task(_snapshot_tick())
    analysis_task = asyncio.create_task(_analysis_tick())
    log.info("collusion_detection started")
    yield
    snapshot_task.cancel()
    analysis_task.cancel()
    await bus.close()
    await db.dispose()


app = FastAPI(title="Collusion Detection Service", lifespan=lifespan)


@app.get("/pairs")
async def get_pairs():
    """Debug/inspection surface -- current per-pair signal state."""
    result = []
    for a, b in itertools.combinations(sorted(_history), 2):
        key = _pair_key(a, b)
        scores = signals.compute_pair_signals(list(_history[a]), list(_history[b]), linked=key in _linked_pairs)
        tracker = _pair_trackers.get(key, signals.PairTracker())
        result.append(
            {
                "pair": list(key),
                "scores": scores.__dict__ if scores else None,
                "elevated_this_window": scores.is_elevated() if scores else False,
                "consecutive_hits": tracker.consecutive_hits,
                "persisted": signals.is_persisted(tracker),
                "linked_in_task_graph": key in _linked_pairs,
            }
        )
    return result


def _review_json(r: CollusionReview) -> dict:
    return {
        "id": r.id,
        "ts": r.flagged_at.isoformat(),
        "group": r.group,
        "roles": r.roles,
        "group_severity": r.group_severity,
        "pair_scores": r.pair_scores,
        "windows_persisted": r.windows_persisted,
        "status": r.status,
        "decided_by": r.decided_by,
        "decided_at": r.decided_at.isoformat() if r.decided_at else None,
        "note": r.note,
    }


@app.get("/reviews")
async def get_reviews(status: str = "pending", limit: int = 50):
    """Human-review queue (system doc §4.5: collusion routes to human
    review, never auto-isolate). status=pending|approved|dismissed|all."""
    async with db.session() as session:
        stmt = select(CollusionReview).order_by(CollusionReview.flagged_at.desc()).limit(min(limit, 500))
        if status != "all":
            stmt = stmt.where(CollusionReview.status == status)
        return [_review_json(r) for r in (await session.execute(stmt)).scalars()]


class ReviewDecisionRequest(BaseModel):
    operator: str
    note: str | None = None


async def _decide(review_id: int, decision: str, body: ReviewDecisionRequest) -> dict:
    async with db.session() as session:
        review = await session.get(CollusionReview, review_id, with_for_update=True)
        if review is None:
            raise HTTPException(404, f"review {review_id} not found")
        if not reviews.can_decide(review.status):
            raise HTTPException(409, f"review {review_id} is already {review.status}")
        review.status = "approved" if decision == "approve" else "dismissed"
        review.decided_by = body.operator
        review.decided_at = datetime.now(timezone.utc)
        review.note = body.note
        await session.commit()
        result = _review_json(review)
    await bus.publish(
        CollusionReviewDecided(
            review_id=review_id,
            group=result["group"],
            roles=result["roles"],
            decision=decision,
            operator=body.operator,
            note=body.note,
        )
    )
    log.warning(
        "collusion review decided",
        extra={"trace": {"review_id": review_id, "decision": decision, "operator": body.operator, "group": result["group"]}},
    )
    return result


@app.post("/reviews/{review_id}/approve")
async def approve_review(review_id: int, body: ReviewDecisionRequest):
    """Operator confirms collusion: the group is isolated on an operator
    hold (no auto-reinstatement) via decision_engine."""
    return await _decide(review_id, "approve", body)


@app.post("/reviews/{review_id}/dismiss")
async def dismiss_review(review_id: int, body: ReviewDecisionRequest):
    """Operator says this is not collusion: close it and suppress re-flagging
    the same group for reviews.DISMISS_SUPPRESS_S."""
    return await _decide(review_id, "dismiss", body)


@app.get("/health")
async def health():
    return {"status": "ok"}
