from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from neurotrust_common.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DecisionCooldown(Base):
    """Last time each (agent, action) fired. Was an in-memory dict, so a
    restart forgot every cooldown and could re-fire the same action at once."""

    __tablename__ = "decision_cooldowns"

    agent_id: Mapped[str] = mapped_column(String, primary_key=True)
    action: Mapped[str] = mapped_column(String, primary_key=True)
    last_at: Mapped[float] = mapped_column(Float, nullable=False)  # unix seconds


class DecisionRecord(Base):
    """Every non-"none" decision, with the rule and evidence that fired it."""

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    agent_id: Mapped[str] = mapped_column(String, index=True)
    role: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    rule: Mapped[str] = mapped_column(String)
    inputs: Mapped[dict] = mapped_column(JSON, default=dict)
