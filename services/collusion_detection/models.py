from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from neurotrust_common.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CollusionReview(Base):
    """A flagged collusion group awaiting (or past) operator review. Was an
    in-memory deque: a restart silently emptied the human-review queue."""

    __tablename__ = "collusion_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    flagged_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    group_key: Mapped[str] = mapped_column(String, index=True)  # sorted agent_ids joined by "|"
    group: Mapped[list] = mapped_column(JSON)
    roles: Mapped[dict] = mapped_column(JSON)
    group_severity: Mapped[float] = mapped_column(Float)
    pair_scores: Mapped[dict] = mapped_column(JSON)
    windows_persisted: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String, default="pending", index=True)  # pending|approved|dismissed
    decided_by: Mapped[str | None] = mapped_column(String, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    note: Mapped[str | None] = mapped_column(String, nullable=True)
