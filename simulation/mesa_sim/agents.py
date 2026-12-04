import hashlib
import random

from mesa import Agent

# Fault types (SPEC: Incident Detective). "generic" is the original mixed
# fault and stays the default; the others each leave a distinct signature
# so a root-cause investigation can tell them apart:
#   slow_dependency  high dependency_latency_ms, UPSTREAM_TIMEOUT failures
#   memory_leak      memory_usage_pct climbs (sawtooth on restart), OOM_KILLED
#   bad_config       starts with a config change; CONFIG_INVALID failures
#   message_flood    sustained comms burst, RATE_LIMITED failures
#   silent_crash     last outcome PROCESS_EXIT, then no heartbeats at all
FAULT_TYPES = ("generic", "slow_dependency", "memory_leak", "bad_config", "message_flood", "silent_crash")


class SimAgent(Agent):
    """A simulated multi-agent-system participant. Each step decides a task
    outcome and a metrics sample; the async driver (run.py) does the actual
    HTTP/event-bus I/O since Mesa's scheduler is synchronous.

    `will_be_faulty` marks agents scheduled to go bad -- this is the
    fault-injection hook referenced in the ML doc §9 (labels from synthetic
    fault injection) and §11 (build order step 2). The fault doesn't start
    on tick 1: it activates after `fault_injection_delay_ticks`, so this
    agent contributes genuine normal-behavior data first. Without that
    warm-up, the Autoencoder (Model C, ML doc §4) -- which learns each
    agent's own "normal" baseline -- would be trained on nothing but faulty
    data for a permanently-faulty agent, making it unable to detect
    anything as a deviation.
    """

    def __init__(
        self,
        unique_id: str,
        model,
        role: str,
        will_be_faulty: bool = False,
        fault_injection_delay_ticks: int = 0,
        fault_type: str = "generic",
        fault_severity: float = 1.0,
    ):
        super().__init__(unique_id, model)
        if fault_type not in FAULT_TYPES:
            raise ValueError(f"unknown fault_type {fault_type!r}; expected one of {FAULT_TYPES}")
        self.role = role
        self.will_be_faulty = will_be_faulty
        self.fault_injection_delay_ticks = fault_injection_delay_ticks
        self.fault_type = fault_type
        self.fault_severity = fault_severity
        self.tick_count = 0
        self.faulty = False  # becomes True once the delay elapses
        self.fault_ticks = 0  # ticks since the fault activated
        # The newer metrics (memory, dependency latency, error codes) and the
        # non-generic faults draw from their own generator, seeded from the
        # global one WITHOUT consuming it, so the original metric stream --
        # and every score measured on it -- is unchanged.
        self.extra_rng = random.Random(f"{unique_id}|{random.getstate()[1][1]}")
        self.memory_pct = self.extra_rng.gauss(45, 3)
        self.pending_error_code: str | None = None
        self.pending_change: dict | None = None  # a config change this agent applied this tick
        self.current_task = f"task-{unique_id}-0"
        self.task_counter = 0
        self.pending_outcome: str | None = None
        self.pending_metrics: dict | None = None
        self.pending_send_heartbeat = True
        # integrity metadata for security_monitoring's message-level rules
        self.pending_task_id: str | None = None
        self.pending_task_state: str | None = None
        self.pending_message_hash: str | None = None
        self._last_message_hash: str | None = None

    @property
    def generic_faulty(self) -> bool:
        return self.faulty and self.fault_type == "generic"

    def _roll_outcome(self) -> str:
        if not self.generic_faulty:
            return "success" if random.random() < 0.92 else "failed_critical"
        # faulty agents drift toward failure/security-flagged behavior so
        # the Bayesian trust score decays and eventually crosses threshold
        roll = random.random()
        if roll < 0.5:
            return "failed_critical"
        if roll < 0.65:
            return "security_flagged"
        return "success"

    def _roll_metrics(self) -> dict:
        if not self.generic_faulty:
            latency = random.gauss(120, 15)
            resource = random.gauss(40, 8)
            comms_count = random.randint(0, 3)
        else:
            latency = random.gauss(400, 60)
            resource = random.gauss(85, 10)
            # occasional message-flooding burst -- feeds security_monitoring's
            # message_flooding rule (ML doc §6), which otherwise never sees
            # enough comms volume to fire under normal simulated traffic
            comms_count = random.randint(15, 25) if random.random() < 0.10 else random.randint(0, 3)

        # rare, brief resource spike for ANY agent (not just faulty ones) --
        # a genuine point anomaly distinct from a faulty agent's sustained
        # elevated baseline, demonstrating security_monitoring's
        # resource_spike rule independently of Bayesian trust decay
        if random.random() < 0.02:
            resource = min(100.0, resource * 3)

        return {
            "response_latency_ms": max(1.0, latency),
            "resource_utilization_pct": max(0.0, min(100.0, resource)),
            "comms_count": comms_count,
        }

    def step(self) -> None:
        self.tick_count += 1
        self.pending_change = None
        if self.will_be_faulty and not self.faulty and self.tick_count >= self.fault_injection_delay_ticks:
            self.faulty = True
        if self.faulty:
            self.fault_ticks += 1

        self.pending_outcome = self._roll_outcome()
        self.pending_metrics = self._roll_metrics()
        # faulty agents occasionally go silent entirely -- feeds
        # security_monitoring's silent_agent rule via agent_registry's
        # existing missed-heartbeat monitor
        self.pending_send_heartbeat = not (self.generic_faulty and random.random() < 0.15)
        # the task worked on this tick and where it ended up; a failed task
        # keeps its id and is retried next tick
        self.pending_task_id = self.current_task
        self.pending_task_state = "complete" if self.pending_outcome == "success" else "failed"
        fresh_hash = hashlib.sha256(f"{self.unique_id}|{self.tick_count}|{random.random()}".encode()).hexdigest()[:16]
        # a faulty agent occasionally re-sends an old message (replay_attack)
        if self.generic_faulty and self._last_message_hash and random.random() < 0.05:
            self.pending_message_hash = self._last_message_hash
        else:
            self.pending_message_hash = fresh_hash
            self._last_message_hash = fresh_hash

        self._roll_extra_metrics()
        if self.faulty and self.fault_type != "generic":
            self._apply_fault_signature()
        self.pending_task_state = "complete" if self.pending_outcome == "success" else "failed"
        if self.pending_outcome == "success":
            self.pending_error_code = None
        elif self.pending_error_code is None:
            self.pending_error_code = self._healthy_error_code()

        if self.pending_outcome == "success":
            self.task_counter += 1
            self.current_task = f"task-{self.unique_id}-{self.task_counter}"

    # ---------------------------------------------------- extra metrics ---
    def _healthy_error_code(self) -> str:
        """Ordinary failures carry ordinary codes. A few look like fault
        codes on purpose: one UPSTREAM_TIMEOUT is not a slow dependency."""
        roll = self.extra_rng.random()
        if self.generic_faulty and roll < 0.5:
            return "INTEGRITY_CHECK_FAILED" if self.pending_outcome == "security_flagged" else "INTERNAL_ERROR"
        if roll < 0.75:
            return "TRANSIENT_ERROR"
        if roll < 0.92:
            return "UPSTREAM_TIMEOUT"
        return "VALIDATION_ERROR"

    def _roll_extra_metrics(self) -> None:
        rng = self.extra_rng
        # healthy memory wanders around its own baseline
        self.memory_pct += rng.gauss(0, 1.0) + 0.05 * (45 - self.memory_pct)
        self.pending_metrics["memory_usage_pct"] = max(5.0, min(100.0, self.memory_pct))
        self.pending_metrics["dependency_latency_ms"] = max(1.0, rng.gauss(40, 8))
        self.pending_error_code = None

    def _fail(self, p: float, code: str) -> None:
        if self.pending_outcome == "success" and self.extra_rng.random() < p:
            self.pending_outcome = "failed_critical"
            self.pending_error_code = code

    def _apply_fault_signature(self) -> None:
        rng, sev, m, t = self.extra_rng, self.fault_severity, self.pending_metrics, self.fault_ticks
        kind = self.fault_type
        if kind == "slow_dependency":
            dep = max(1.0, rng.gauss(300 + 600 * sev, 120))
            m["dependency_latency_ms"] = dep
            m["response_latency_ms"] += 0.8 * dep
            self._fail(min(0.8, 0.35 * sev), "UPSTREAM_TIMEOUT")
        elif kind == "memory_leak":
            self.memory_pct = 45 + 1.2 * sev * t + rng.gauss(0, 1.5)
            if self.memory_pct >= 97:  # OOM kill and restart: sawtooth
                self.pending_outcome, self.pending_error_code = "failed_critical", "PROCESS_RESTART"
                self.fault_ticks = 0
                self.memory_pct = rng.gauss(45, 3)
            m["memory_usage_pct"] = max(5.0, min(100.0, self.memory_pct))
            m["resource_utilization_pct"] = min(100.0, m["resource_utilization_pct"] + 0.5 * max(0.0, self.memory_pct - 45))
            m["response_latency_ms"] += 8 * max(0.0, self.memory_pct - 70)  # GC pauses
            if self.memory_pct > 85:
                self._fail(0.8 * (self.memory_pct - 85) / 15, "OOM_KILLED")
        elif kind == "bad_config":
            if t == 1:
                self.pending_change = {
                    "kind": "config",
                    "summary": f"{self.unique_id}: set task_router.max_retries=0 and schema_version=v3 (config rev 42)",
                }
            self._fail(min(0.9, 0.55 * sev), "CONFIG_INVALID")
        elif kind == "message_flood":
            m["comms_count"] = max(0, int(rng.gauss(28 * sev, 5)))
            m["resource_utilization_pct"] = min(100.0, m["resource_utilization_pct"] + 15 * sev)
            self._fail(0.12 * sev, "RATE_LIMITED")
        elif kind == "silent_crash":
            if t == 1:
                self.pending_outcome, self.pending_error_code = "failed_critical", "PROCESS_EXIT"
            else:
                self.pending_send_heartbeat = False
