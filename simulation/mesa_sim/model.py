import random

from mesa import Model
from mesa.time import RandomActivation

from agents import SimAgent


class NeuroTrustSimModel(Model):
    """N workers + 1 leader. `faulty_agent_ids` lets the driver mark
    specific agents as compromised/unreliable to demonstrate trust decay,
    security flags, and the resulting reassignment/redistribution loop.
    `fault_injection_delay_ticks` gives each faulty agent a normal
    warm-up period before its fault activates (see agents.py::SimAgent).

    `colluding_agent_ids` (exactly 2 agent_ids) makes those two agents'
    outcomes/comms/resource bumps move together after
    `collusion_delay_ticks` -- fault injection for the collusion_detection
    service (ML doc §7), the same warm-up-then-activate pattern as
    single-agent faults.
    """

    def __init__(
        self,
        n_workers: int = 5,
        faulty_agent_ids: set[str] | None = None,
        fault_injection_delay_ticks: int = 0,
        colluding_agent_ids: set[str] | None = None,
        collusion_delay_ticks: int = 0,
        dependency_edges: list[tuple[str, str]] | None = None,
        fault_type: str = "generic",
        fault_severity: float = 1.0,
        scheduled_changes: list[dict] | None = None,
    ):
        super().__init__()
        self.schedule = RandomActivation(self)
        faulty_agent_ids = faulty_agent_ids or set()
        self.colluding_agent_ids = colluding_agent_ids or set()
        self.collusion_delay_ticks = collusion_delay_ticks
        # (upstream, downstream): downstream consumes upstream's output, so an
        # upstream failure often knocks on and they message each other more.
        # Legitimate correlation that collusion detection must NOT flag.
        self.dependency_edges = list(dependency_edges or [])
        self.tick_count = 0
        # config/deployment changes applied this tick, for change.applied.
        # scheduled_changes are harmless decoys ({"tick", "agent_id" (None =
        # whole mesh), "kind", "summary"}): a change near an incident is a
        # suspect, not proof, and the benchmark uses these to check that.
        self.scheduled_changes = list(scheduled_changes or [])
        self.pending_changes: list[dict] = []
        self._change_seq = 0

        leader = SimAgent(
            "agent-leader",
            self,
            role="leader",
            will_be_faulty="agent-leader" in faulty_agent_ids,
            fault_injection_delay_ticks=fault_injection_delay_ticks,
            fault_type=fault_type,
            fault_severity=fault_severity,
        )
        self.schedule.add(leader)

        for i in range(n_workers):
            agent_id = f"agent-worker-{i}"
            worker = SimAgent(
                agent_id,
                self,
                role="worker",
                will_be_faulty=agent_id in faulty_agent_ids,
                fault_injection_delay_ticks=fault_injection_delay_ticks,
                fault_type=fault_type,
                fault_severity=fault_severity,
            )
            self.schedule.add(worker)

    def step(self) -> None:
        self.tick_count += 1
        self.schedule.step()
        self._apply_dependencies()
        if self.tick_count >= self.collusion_delay_ticks and len(self.colluding_agent_ids) == 2:
            self._apply_collusion()
        self._collect_changes()

    def _collect_changes(self) -> None:
        self.pending_changes = []
        found = [(a.unique_id, a.pending_change) for a in self.schedule.agents if a.pending_change]
        found += [(c.get("agent_id"), c) for c in self.scheduled_changes if c["tick"] == self.tick_count]
        for agent_id, change in found:
            self._change_seq += 1
            self.pending_changes.append(
                {
                    "change_id": f"chg-{self._change_seq:04d}",
                    "agent_id": agent_id,
                    "kind": change["kind"],
                    "summary": change["summary"],
                }
            )

    KNOCK_ON_FAILURE_P = 0.6

    def _apply_dependencies(self) -> None:
        by_id = {a.unique_id: a for a in self.schedule.agents}
        for up_id, down_id in self.dependency_edges:
            up, down = by_id.get(up_id), by_id.get(down_id)
            if up is None or down is None or not up.pending_send_heartbeat:
                continue
            if up.pending_outcome != "success" and down.pending_outcome == "success" and random.random() < self.KNOCK_ON_FAILURE_P:
                down.pending_outcome = "failed_critical"
                down.pending_task_state = "failed"
            # hand-off chatter: both sides exchange a few messages together
            handoff = random.randint(0, 3)
            up.pending_metrics["comms_count"] += handoff
            down.pending_metrics["comms_count"] += handoff

    def _apply_collusion(self) -> None:
        colluders = [a for a in self.schedule.agents if a.unique_id in self.colluding_agent_ids]
        if len(colluders) != 2:
            return
        a, b = colluders

        # synchronized comms burst -- feeds collusion_detection's
        # comms_anomaly signal
        comms = random.randint(12, 20) if random.random() < 0.4 else random.randint(0, 2)
        a.pending_metrics["comms_count"] = comms
        b.pending_metrics["comms_count"] = comms

        # synchronized outcome -- feeds outcome_corroboration
        shared_outcome = "success" if random.random() < 0.75 else "failed_critical"
        a.pending_outcome = shared_outcome
        b.pending_outcome = shared_outcome
        for agent in (a, b):  # keep the reported task state consistent with the overridden outcome
            agent.pending_task_state = "complete" if shared_outcome == "success" else "failed"

        # shared resource perturbation -- feeds timing/behavior correlation
        shift = random.gauss(0, 12)
        for agent in (a, b):
            agent.pending_metrics["resource_utilization_pct"] = max(
                0.0, min(100.0, agent.pending_metrics["resource_utilization_pct"] + shift)
            )
