from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from neurotrust_common.db import Base
from rag import EMBED_DIM


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Incident(Base):
    """One investigation. status: collecting -> investigating -> reported | failed.
    `evidence` holds every item a tool returned, so each id the report
    cites can be checked later; `trace` is the step-by-step log."""

    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    agent_ids: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String, index=True)
    opened_at: Mapped[float] = mapped_column(Float)  # epoch seconds
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    signals: Mapped[list] = mapped_column(JSON, default=list)
    snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    evidence: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    trace: Mapped[list | None] = mapped_column(JSON, nullable=True)
    stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # mode, seconds, tokens, tool calls


class Change(Base):
    __tablename__ = "changes"

    change_id: Mapped[str] = mapped_column(String, primary_key=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)  # None = whole mesh
    kind: Mapped[str] = mapped_column(String)
    summary: Mapped[str] = mapped_column(Text)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class Document(Base):
    """Knowledge base: runbook sections and past incident reports."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    source_type: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(String)
    chunk: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(Vector(EMBED_DIM))
