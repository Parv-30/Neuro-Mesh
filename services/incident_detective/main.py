"""incident_detective: turns mesh flags into root-cause reports.

Event handlers only record signals and return (the bus drops a message
whose handler raises). A collector loop freezes each incident's snapshot
when its collection window closes, and one worker investigates queued
incidents one at a time. Investigations are read-only: this service
publishes `incident.reported` and nothing that changes the mesh.

INVESTIGATOR_MODE: llm_rag (default) | llm | rules. LLM modes fall back to
the rules baseline when LLM_MODEL / LLM_API_KEY are not set.
"""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import FastAPI, HTTPException
from sqlalchemy import select, text

import graph
import incidents as inc
import rag
import rules_baseline
from models import Change, Document, Incident
from neurotrust_common import EventBus, get_logger, get_settings
from neurotrust_common.db import Database
from neurotrust_common.schemas import (
    AgentMissedHeartbeat,
    AnomalyScore,
    CollusionFlag,
    ConfigChanged,
    DecisionAction,
    IncidentReported,
    SecurityRiskUpdate,
)
from report import CONFIDENCE_FLOOR, validate
from tools import Toolset

SERVICE_NAME = "incident_detective"
CDT_URL = os.environ.get("CDT_URL", "http://cdt_service:8000")
TRUST_URL = os.environ.get("TRUST_URL", "http://trust_prediction:8000")
SECURITY_URL = os.environ.get("SECURITY_URL", "http://security_monitoring:8000")
COLLECTOR_INTERVAL_S = 2.0

settings = get_settings(SERVICE_NAME)
log = get_logger(SERVICE_NAME, settings.log_level)
db = Database(settings.postgres_dsn)
bus = EventBus(settings.rabbitmq_url, SERVICE_NAME)

_route_lock = asyncio.Lock()
_open: dict[str, inc.OpenIncident] = {}
_last_reported: dict[str, float] = {}
_queue: asyncio.Queue[str] = asyncio.Queue()
_seq = 0
_embedder = rag.Embedder()
_loop: asyncio.AbstractEventLoop | None = None
_tasks: list[asyncio.Task] = []


def _mode() -> str:
    mode = os.environ.get("INVESTIGATOR_MODE", "llm_rag")
    if mode != "rules" and not (os.environ.get("LLM_MODEL") and os.environ.get("LLM_API_KEY")):
        return "rules"
    return mode


def _confidence_floor() -> float:
    return float(os.environ.get("REPORT_CONFIDENCE_FLOOR", CONFIDENCE_FLOOR))


# ---------------------------------------------------------- recording ---
async def _record(signal: inc.Signal | None) -> None:
    global _seq
    if signal is None:
        return
    async with _route_lock:
        r = inc.route(signal, list(_open.values()), _last_reported)
        if r.action == "suppress":
            return
        async with db.session() as session:
            if r.action == "attach":
                row = await session.get(Incident, r.incident_id)
                row.signals = inc.append_signal(list(row.signals), signal)
                row.agent_ids = r.agent_ids
                row.updated_at = datetime.now(timezone.utc)
                _open[row.id].agent_ids = set(r.agent_ids)
            else:
                _seq += 1
                iid = inc.new_incident_id(signal.ts, _seq)
                session.add(Incident(id=iid, agent_ids=r.agent_ids, status="collecting", opened_at=signal.ts,
                                     signals=[signal.to_dict()]))
                _open[iid] = inc.OpenIncident(iid, set(r.agent_ids), signal.ts, "collecting")
                log.info("incident opened", extra={"trace": {"incident_id": iid, "agents": r.agent_ids,
                                                             "first_signal": signal.kind}})
            await session.commit()


async def on_anomaly(e: AnomalyScore) -> None:
    await _record(inc.signal_from_anomaly(e))


async def on_security(e: SecurityRiskUpdate) -> None:
    await _record(inc.signal_from_security(e))


async def on_collusion(e: CollusionFlag) -> None:
    await _record(inc.signal_from_collusion(e))


async def on_decision(e: DecisionAction) -> None:
    await _record(inc.signal_from_decision(e))


async def on_missed_heartbeat(e: AgentMissedHeartbeat) -> None:
    await _record(inc.signal_from_missed_heartbeat(e))


async def on_change(e: ConfigChanged) -> None:
    async with db.session() as session:
        await session.merge(Change(change_id=e.change_id, agent_id=e.agent_id, kind=e.kind, summary=e.summary,
                                   ts=e.ts))
        await session.commit()


# ----------------------------------------------------------- snapshot ---
async def _get_json(client: httpx.AsyncClient, url: str):
    try:
        resp = await client.get(url)
        return resp.json() if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


async def _take_snapshot(row: Incident, now: float) -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        twins = await _get_json(client, f"{CDT_URL}/twins") or []
        trust, security = {}, {}
        for a in row.agent_ids:
            if (t := await _get_json(client, f"{TRUST_URL}/trust/{a}")) is not None:
                trust[a] = t
            if (s := await _get_json(client, f"{SECURITY_URL}/security/{a}")) is not None:
                security[a] = s
    since = datetime.fromtimestamp(now, timezone.utc) - timedelta(seconds=inc.CHANGE_LOOKBACK_S)
    async with db.session() as session:
        result = await session.execute(select(Change).where(Change.ts >= since))
        changes = [{"change_id": c.change_id, "agent_id": c.agent_id, "kind": c.kind, "summary": c.summary,
                    "ts": c.ts.timestamp()} for c in result.scalars()]
    return inc.build_snapshot(list(row.agent_ids), list(row.signals), twins, trust, security, changes, now)


async def _collector() -> None:
    while True:
        try:
            now = time.time()
            ready = [i.id for i in _open.values() if inc.ready_to_investigate(i.status, i.opened_at, now)]
            for iid in ready:
                async with db.session() as session:
                    row = await session.get(Incident, iid)
                    row.snapshot = await _take_snapshot(row, now)
                    row.status = "investigating"
                    row.updated_at = datetime.now(timezone.utc)
                    await session.commit()
                _open[iid].status = "investigating"
                await _queue.put(iid)
        except Exception:  # noqa: BLE001 - the loop must survive one bad incident
            log.exception("collector iteration failed")
        await asyncio.sleep(COLLECTOR_INTERVAL_S)


# ------------------------------------------------------ investigation ---
async def _pg_search(query: str, k: int) -> list[dict]:
    vec = (await asyncio.to_thread(_embedder.encode, [query]))[0]
    async with db.session() as session:
        dist = Document.embedding.cosine_distance(vec)
        result = await session.execute(select(Document, (1 - dist).label("sim")).order_by(dist).limit(max(1, min(k, 5))))
        floor = float(os.environ.get("RAG_MIN_SIMILARITY", rag.MIN_SIMILARITY))
        return [{"id": d.id, "title": d.title, "chunk": d.chunk, "source_type": d.source_type, "score": float(s)}
                for d, s in result.all() if s >= floor]


def _search_from_thread(query: str, k: int = 3) -> list[dict]:
    return asyncio.run_coroutine_threadsafe(_pg_search(query, k), _loop).result(timeout=30)


def _run_investigation(iid: str, snapshot: dict, mode: str) -> dict:
    """Blocking: runs in a worker thread."""
    tools = Toolset(iid, snapshot, search=_search_from_thread if mode == "llm_rag" else None)
    started = time.monotonic()
    if mode == "rules":
        rep = rules_baseline.investigate(tools)
        validated = validate(rep, set(tools.seen), set(), confidence_floor=_confidence_floor())
        stats = {"mode": mode, "seconds": round(time.monotonic() - started, 2), "tool_calls": len(tools.seen),
                 "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        trace, error = [{"step": "rules_baseline"}], None
    else:
        out = graph.investigate(tools, graph.LLM(), confidence_floor=_confidence_floor())
        validated, trace, error = out.validated, out.trace, out.error
        stats = {"mode": mode, "model": os.environ.get("LLM_MODEL"), "seconds": round(out.seconds, 2),
                 "tool_calls": out.tool_calls, "llm_calls": out.usage.calls,
                 "prompt_tokens": out.usage.prompt_tokens, "completion_tokens": out.usage.completion_tokens}
    return {
        "report": {**validated.report.model_dump(), "proposed_cause": validated.proposed_cause,
                   "valid": validated.valid, "problems": validated.problems},
        "evidence": {k: v.to_dict() for k, v in tools.seen.items()}
        | {k: {"knowledge_id": k, "title": v["title"], "text": v["chunk"]} for k, v in tools.knowledge_seen.items()},
        "trace": trace,
        "stats": stats,
        "error": error,
    }


async def _worker() -> None:
    while True:
        iid = await _queue.get()
        try:
            async with db.session() as session:
                row = await session.get(Incident, iid)
                snapshot, agents = row.snapshot, list(row.agent_ids)
            mode = _mode()
            result = await asyncio.to_thread(_run_investigation, iid, snapshot, mode)
            status = "failed" if result["error"] else "reported"
            async with db.session() as session:
                row = await session.get(Incident, iid)
                row.report, row.evidence, row.trace, row.stats = (result["report"], result["evidence"],
                                                                  result["trace"], result["stats"])
                row.status = status
                row.agent_ids = sorted(set(row.agent_ids) | set(agents))
                row.updated_at = datetime.now(timezone.utc)
                await session.commit()
                agents = list(row.agent_ids)
            now = time.time()
            for a in agents:
                _last_reported[a] = now
            _open.pop(iid, None)
            rep = result["report"]
            await bus.publish(IncidentReported(incident_id=iid, agent_ids=agents, root_cause=rep["root_cause"],
                                               confidence=rep["confidence"]))
            if status == "reported" and rep["root_cause"] != "unknown":
                await _index_documents([rag.incident_report_chunk(iid, agents, rep)])
            log.info("incident reported", extra={"trace": {"incident_id": iid, "status": status,
                                                           "root_cause": rep["root_cause"],
                                                           "confidence": rep["confidence"], **result["stats"]}})
        except Exception:  # noqa: BLE001 - mark failed, keep the worker alive
            log.exception("investigation failed", extra={"trace": {"incident_id": iid}})
            async with db.session() as session:
                row = await session.get(Incident, iid)
                if row is not None:
                    row.status = "failed"
                    await session.commit()
            _open.pop(iid, None)
        finally:
            _queue.task_done()


# ------------------------------------------------------------- startup ---
async def _index_documents(chunks: list[rag.Chunk]) -> None:
    if not chunks:
        return
    vectors = await asyncio.to_thread(_embedder.encode, [c.chunk for c in chunks])
    async with db.session() as session:
        for c, v in zip(chunks, vectors):
            await session.merge(Document(id=c.id, source_type=c.source_type, title=c.title, chunk=c.chunk,
                                         embedding=v))
        await session.commit()


async def _seed_knowledge() -> None:
    corpus = rag.load_corpus()
    async with db.session() as session:
        have = set((await session.execute(select(Document.id))).scalars())
    missing = [c for c in corpus if c.id not in have]
    await _index_documents(missing)
    log.info("knowledge base ready", extra={"trace": {"indexed": len(missing), "total": len(have) + len(missing)}})


async def _restore() -> None:
    """Requeue anything a restart interrupted; rebuild cooldowns."""
    global _seq
    async with db.session() as session:
        rows = (await session.execute(select(Incident))).scalars().all()
    _seq = len(rows)
    for row in rows:
        if row.status in inc.OPEN_STATUSES:
            _open[row.id] = inc.OpenIncident(row.id, set(row.agent_ids), row.opened_at, row.status)
            if row.status == "investigating":
                await _queue.put(row.id)  # collecting ones are picked up by the collector
        elif row.status == "reported":
            for a in row.agent_ids:
                _last_reported[a] = max(_last_reported.get(a, 0.0), row.updated_at.timestamp())
    log.info("incidents restored", extra={"trace": {"open": len(_open), "requeued": _queue.qsize()}})


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    async with db._engine.begin() as conn:  # noqa: SLF001 - extension must exist before the vector column
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    await db.create_all()
    await _restore()
    await bus.connect()
    await bus.subscribe(["anomaly.score"], AnomalyScore, on_anomaly)
    await bus.subscribe(["security.risk_update"], SecurityRiskUpdate, on_security)
    await bus.subscribe(["collusion.flag"], CollusionFlag, on_collusion)
    await bus.subscribe(["decision.action"], DecisionAction, on_decision)
    await bus.subscribe(["agent.missed_heartbeat"], AgentMissedHeartbeat, on_missed_heartbeat)
    await bus.subscribe(["change.applied"], ConfigChanged, on_change)
    _tasks.extend([asyncio.create_task(_seed_knowledge()), asyncio.create_task(_collector()),
                   asyncio.create_task(_worker())])
    log.info("incident_detective started", extra={"trace": {"mode": _mode()}})
    yield
    for t in _tasks:
        t.cancel()
    await bus.close()
    await db.dispose()


app = FastAPI(title="Incident Detective", lifespan=lifespan)


def _summary(row: Incident) -> dict:
    rep = row.report or {}
    return {"id": row.id, "agent_ids": row.agent_ids, "status": row.status,
            "opened_at": datetime.fromtimestamp(row.opened_at, timezone.utc).isoformat(),
            "signal_count": len(row.signals or []), "root_cause": rep.get("root_cause"),
            "confidence": rep.get("confidence"), "summary": rep.get("summary"), "stats": row.stats}


@app.get("/incidents")
async def list_incidents(limit: int = 50):
    async with db.session() as session:
        result = await session.execute(select(Incident).order_by(Incident.opened_at.desc()).limit(min(limit, 200)))
        return [_summary(r) for r in result.scalars()]


@app.get("/incidents/{incident_id}")
async def get_incident(incident_id: str):
    async with db.session() as session:
        row = await session.get(Incident, incident_id)
        if row is None:
            raise HTTPException(404, f"no incident {incident_id}")
        return {**_summary(row), "signals": row.signals, "report": row.report, "evidence": row.evidence,
                "trace": row.trace, "snapshot_taken_at": (row.snapshot or {}).get("taken_at")}


@app.get("/health")
async def health():
    return {"status": "ok", "mode": _mode(), "queued": _queue.qsize(), "open": len(_open)}
