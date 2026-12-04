from datetime import datetime

from sqlalchemy import Boolean, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from neurotrust_common.db import Base


class IsolationState(Base):
    """One row per CURRENTLY isolated agent. Was an in-memory dict: a
    restart lost each agent's real isolation time and its recovery clock."""

    __tablename__ = "isolation_state"

    agent_id: Mapped[str] = mapped_column(String, primary_key=True)
    isolated_since: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    low_risk_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # operator-approved isolation (e.g. confirmed collusion): never
    # auto-reinstated, only released via POST /isolated/{agent_id}/release
    hold: Mapped[bool] = mapped_column(Boolean, default=False)
    hold_reason: Mapped[str | None] = mapped_column(String, nullable=True)
