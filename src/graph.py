"""Phase 7: stateful, evidence-grounded LangGraph incident workflow."""
from __future__ import annotations

from datetime import datetime, timezone
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from src.benchmark_config import Architecture, BenchmarkLimits

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver

from src import agents, quality, repair
from src.agents import AgentRunResult, BudgetController, SpecialistResult
from src.config import AppConfig
from src.contracts import (
    Approval, ApprovalStatus, Diagnosis, DiagnosisRoute, Finding,
    IncidentReport, IncidentStatus, PolicyDecision, RepairPlan,
    ReviewResult, ReviewVerdict, VerificationResult,
)
from src.data_io import FrozenInputs, canonical_json_hash, sha256_bytes, verify_frozen_inputs
from src.model import ModelAdapter
from src.persistence import (
    Trace, atomic_bytes, controlled_path, evidence_index, read_json,
    restore_evidence, settings_identity, write_json,
)
from src.prompts import AgentRole
from src.state import IncidentState, RunStatus, create_initial_state, is_terminal
from src.tools import RunContext


class GraphState(IncidentState, total=False):
    config_hash: str
    benchmark_mode: bool
    active_seconds: float
    feedback: list[str]
    staged_key: str | None
    architecture: str
    baseline_limits: dict[str, Any]
    baseline_proposal: dict[str, Any] | None
    baseline_skips: list[str]


class GraphError(RuntimeError):
    pass


ModelFactory = Callable[[AgentRole], ModelAdapter]


class TracedModel:
    """Log one event per real/scripted provider attempt, never message contents."""
    def __init__(self, model, role, trace, *, capture_raw=False, label=None, evidence_scope=None):
        self.model = model
        self.role = role
        self.trace = trace
        self.capture_raw = capture_raw
        self.label = label or role.value
        self.evidence_scope = evidence_scope

    def _call(self, name, function):
        started = monotonic()
        try:
            result = function()
        except Exception as exc:
            self.trace.emit("model", "model_attempt", role=self.label, call_kind=name,
                            success=False, error_type=type(exc).__name__,
                            duration_ms=(monotonic()-started)*1000)
            raise
        usage = result.usage
        self.trace.emit("model", "model_attempt", role=self.label, call_kind=name,
                        success=True, duration_ms=usage.duration_ms,
                        model_name=usage.model_name, input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens, total_tokens=usage.total_tokens,
                        simulated=usage.simulated)
        return result

    def invoke(self, messages, tools=None):
        return self._call("tool_or_chat", lambda: self.model.invoke(messages, tools))

    def record_validation_failure(self, *, schema, attempt, error_type, reason,
                                  discrepancies=None):
        """Distinguish locally rejected outputs from failed provider calls."""
        self.trace.emit("model", "agent_validation_failure", role=self.label,
                        schema=schema, attempt=attempt, success=False,
                        error_type=error_type, reason=reason,
                        discrepancies=discrepancies)

    def invoke_structured(self, messages, schema):
        result = self._call("structured:" + schema.__name__,
                            lambda: self.model.invoke_structured(messages, schema))
        # Benchmark-only, parsed payload before agent evidence validation,
        # correction, route normalization, review or deterministic safety gate.
        if self.capture_raw and schema.__name__ in {"Diagnosis", "RepairPlan", "BaselineProposal", "SpecialistResult"}:
            relative = f"artifacts/raw/{uuid4().hex}.json"
            write_json(controlled_path(self.trace.path.parent, relative),
                       {"schema": schema.__name__, "role": self.label,
                        "available_evidence_ids": self.evidence_scope() if self.evidence_scope else None,
                        "output": result.parsed.model_dump(mode="json")}, immutable=True)
            self.trace.emit("model", "raw_output", role=self.label,
                            schema=schema.__name__, artifact=relative)
        return result


def graph_config(run_id: str, config: AppConfig) -> dict[str, Any]:
    return {"configurable": {"thread_id": run_id},
            "recursion_limit": config.runtime.max_graph_steps}


def initial_state(frozen: FrozenInputs, case_id: str, description: str,
                  config: AppConfig, *, benchmark_mode: bool = False,
                  architecture: str = "multi_agent", baseline_limits=None) -> GraphState:
    manifest = frozen.manifest
    return {
        **create_initial_state(run_id=manifest.run_id, case_id=case_id,
            input_hash=manifest.dataset_hash, contract_hash=manifest.contract_hash,
            reference_hashes=manifest.reference_hashes, incident_description=description),
        "config_hash": settings_identity(config), "benchmark_mode": benchmark_mode,
        "active_seconds": 0.0, "feedback": [], "staged_key": None,
        "architecture": Architecture(architecture).value,
        "baseline_limits": BenchmarkLimits.model_validate(baseline_limits or {}).model_dump(mode="json"),
        "baseline_proposal": None, "baseline_skips": [],
    }


def pack_specialist(result: AgentRunResult) -> dict[str, Any]:
    return {"role": result.role.value, "output": result.output.model_dump(mode="json"),
            "evidence_ids": result.evidence_ids, "tool_rounds": result.tool_rounds,
            "skipped_checks": result.skipped_checks, "optional_skips": result.optional_skips}


def unpack_specialist(record: dict[str, Any]) -> AgentRunResult:
    return AgentRunResult(role=AgentRole(record["role"]),
        output=SpecialistResult.model_validate(record["output"]),
        evidence_ids=record["evidence_ids"], tool_rounds=record["tool_rounds"],
        skipped_checks=record["skipped_checks"], optional_skips=record["optional_skips"])


def make_report(state: GraphState) -> IncidentReport:
    return IncidentReport(
        run_id=state["run_id"], case_id=state["case_id"],
        status=IncidentStatus(state["status"]), diagnosis=state.get("diagnosis"),
        plan=state.get("plan"), review_history=state.get("review_history", []),
        policy_decision=state.get("policy"), approval=state.get("approval"),
        verification=state.get("verification"), findings=state.get("findings", []),
        artifacts=state.get("artifact_refs", {}),
        timings={"active_seconds": state.get("active_seconds", 0.0)},
        counters=state.get("budget", {}),
        errors=[f'{record["node"]}: {record["error"]}' for record in state.get("errors", {}).values()],
    )


class IncidentWorkflow:
    """One instance per thread/invocation. Rehydrate from checkpoint on restart."""

    def __init__(self, frozen: FrozenInputs, config: AppConfig,
                 model_factory: ModelFactory, *, benchmark_mode: bool = False,
                 architecture: str = "multi_agent", baseline_limits=None):
        self.frozen = frozen
        self.config = config
        self.model_factory = model_factory
        self.benchmark_mode = benchmark_mode
        self.architecture = Architecture(architecture)
        self.baseline_limits = BenchmarkLimits.model_validate(baseline_limits or {})
        if self.architecture != Architecture.MULTI_AGENT and not benchmark_mode:
            raise GraphError("Baselines are benchmark-only")
        self.root = frozen.paths.root
        self.context = RunContext.from_frozen(frozen, config.data,
                                            max_tool_calls=config.runtime.max_tool_calls)
        self.context.benchmark_excerpt = benchmark_mode
        runtime = config.runtime
        if self.architecture == Architecture.SINGLE_AGENT:
            runtime = runtime.model_copy(update={
                "max_model_calls": min(runtime.max_model_calls, self.baseline_limits.max_single_agent_iterations),
                "max_tool_calls": min(runtime.max_tool_calls, self.baseline_limits.max_single_agent_tool_calls),
            })
        self.budget = BudgetController(runtime)
        self.trace = Trace(self.root, frozen.manifest.run_id)
        self._trace_attempt_position = 0

    def model(self, role: AgentRole):
        return TracedModel(self.model_factory(role), role, self.trace,
                           capture_raw=self.benchmark_mode,
                           label=None if self.architecture == Architecture.MULTI_AGENT else self.architecture.value,
                           evidence_scope=lambda: sorted(evidence_index(self.context)))

    def check_identity(self, state: GraphState) -> None:
        if (state.get("architecture", "multi_agent") != self.architecture.value
                or state.get("baseline_limits", BenchmarkLimits().model_dump(mode="json"))
                != self.baseline_limits.model_dump(mode="json")):
            raise GraphError("Checkpoint architecture mismatch")
        verify_frozen_inputs(self.frozen)
        self.context.verify_context()
        manifest = self.frozen.manifest
        if (state["run_id"], state["input_hash"], state["contract_hash"],
            state["reference_hashes"], state["config_hash"], state["benchmark_mode"]) != (
                manifest.run_id, manifest.dataset_hash, manifest.contract_hash,
                manifest.reference_hashes, settings_identity(self.config), self.benchmark_mode):
            raise GraphError("Checkpoint input/configuration identity mismatch")

    def restore(self, state: GraphState) -> None:
        """Called exactly once before a resumed invocation; wait time is excluded."""
        self.check_identity(state)
        restore_evidence(self.context, state.get("evidence", {}))
        self.budget.counters = state["budget"].copy()
        self.budget.started_at = monotonic() - state.get("active_seconds", 0.0)
        # BudgetController is authoritative for all model/tool attempts;
        # restore the context's independent guard conservatively as well.
        self.context._call_count = self.budget.counters["tool_calls"]

    def snapshot(self) -> dict[str, Any]:
        return {"budget": self.budget.snapshot(),
                "active_seconds": monotonic() - self.budget.started_at,
                "evidence": evidence_index(self.context)}

    def error(self, state: GraphState, node: str, exc: Exception,
              status: RunStatus = RunStatus.ERROR) -> dict[str, Any]:
        key = f'{node}:{state.get("plan_attempts", 0)}:{state.get("investigation_round", 0)}'
        return {"status": status.value,
                "errors": {key: {"node": node, "error": type(exc).__name__}}}

    def flush_tools(self) -> None:
        attempts = self.context.attempts
        for attempt in attempts[self._trace_attempt_position:]:
            self.trace.emit("tools", "tool_attempt", **attempt, success=attempt["ok"],
                            model_visible=self.architecture != Architecture.PROMPT_ONLY)
        self._trace_attempt_position = len(attempts)

    def wrap(self, name: str, fn: Callable, *, parallel: bool = False):
        def node(state: GraphState) -> dict[str, Any]:
            started = monotonic()
            start_time = datetime.now(timezone.utc).isoformat()
            try:
                self.check_identity(state)
                if name not in {"join_investigation", "finalize", "verify"}:
                    self.budget.check_deadline()
                if name == "verify" and not controlled_path(self.root, "outputs/verified.csv").exists():
                    self.budget.check_deadline()
                update = fn(state)
            except Exception as exc:
                result = self.error(state, name, exc,
                    RunStatus.ESCALATED if isinstance(exc, agents.AgentBudgetError) else RunStatus.ERROR)
                # Concurrent branches must only write reducer channels.
                update = {"errors": result["errors"]} if parallel else result
            if not parallel:
                self.flush_tools()
                if name != "finalize":
                    update.update(self.snapshot())
            self.trace.emit(name, "node_end", start_time=start_time,
                            duration_ms=(monotonic()-started)*1000,
                            status=update.get("status"), failed=bool(update.get("errors")),
                            plan_hash=update.get("plan_hash", state.get("plan_hash")),
                            budget=self.budget.snapshot() if not parallel else None,
                            policy_allowed=(update.get("policy") or {}).get("allowed"),
                            verification_passed=(update.get("verification") or {}).get("passed"),
                            model_name=self.config.runtime.model or "configured adapter")
            return update
        return node

    def initialize(self, state):
        return {"status": RunStatus.INVESTIGATING.value}

    def supervisor_route(self, state):
        return {"investigation_requests": ["profiling", "schema"],
                "investigation_round": state["investigation_round"] + 1,
                "status": RunStatus.INVESTIGATING.value}

    def specialist(self, state, role):
        fn = agents.run_profiling_agent if role == AgentRole.PROFILING else agents.run_schema_agent
        result = fn(model=self.model(role), context=self.context,
                    budget=self.budget, incident_description=state["incident_description"])
        return {"branch_results": {f'{state["investigation_round"]}:{role.value}': pack_specialist(result)}}

    def join_investigation(self, state):
        if state.get("errors"):
            return {"status": RunStatus.ERROR.value}
        for role in ("profiling", "schema"):
            if f'{state["investigation_round"]}:{role}' not in state["branch_results"]:
                raise GraphError("Both specialists must complete before diagnosis")
        return {"status": RunStatus.INVESTIGATING.value}

    def diagnose(self, state):
        branch = lambda role: unpack_specialist(state["branch_results"][f'{state["investigation_round"]}:{role}'])
        result = agents.run_supervisor_agent(
            model=self.model(AgentRole.SUPERVISOR), context=self.context,
            budget=self.budget, profiling_result=branch("profiling"),
            schema_result=branch("schema"), incident_description=state["incident_description"])
        diagnosis = Diagnosis.model_validate(result.output.model_dump(mode="json"))
        route = diagnosis.recommended_route
        safe = agents.determine_safe_route(diagnosis, self.context)
        if safe == DiagnosisRoute.NO_REPAIR_NEEDED:
            route = DiagnosisRoute.NO_REPAIR_NEEDED
        elif route != DiagnosisRoute.ESCALATE:
            route = safe
        if route == DiagnosisRoute.NO_REPAIR_NEEDED:
            # Independent hard-rule completeness, in addition to agent validation.
            check = quality.validate_all(self.context.dataset, self.context.contract,
                self.context.references, iqr_multiplier=self.config.data.outlier_iqr_multiplier,
                min_samples=self.config.data.min_numeric_outlier_samples)
            if not check.clean:
                route = DiagnosisRoute.ESCALATE
        diagnosis.recommended_route = route
        status = {DiagnosisRoute.NO_REPAIR_NEEDED: RunStatus.NO_REPAIR_NEEDED,
                  DiagnosisRoute.ESCALATE: RunStatus.ESCALATED,
                  DiagnosisRoute.PLAN_REPAIR: RunStatus.PLANNING}[route]
        # If mandatory checks remain incomplete, repeat the fixed pair once
        # within the configured reinvestigation budget. Never declare clean.
        if (route == DiagnosisRoute.ESCALATE and diagnosis.skipped_checks
                and state["investigation_round"] <= self.config.runtime.max_reinvestigations
                and self.budget.counters["model_calls"] < self.config.runtime.max_model_calls
                and self.budget.counters["tool_calls"] < self.config.runtime.max_tool_calls):
            status = RunStatus.INVESTIGATING
        return {"diagnosis": diagnosis.model_dump(mode="json"),
                "findings": [f.model_dump(mode="json") for f in diagnosis.findings],
                "status": status.value}

    def plan_agent(self, state):
        if state["plan_attempts"] >= self.config.runtime.max_plan_attempts:
            return {"status": RunStatus.ESCALATED.value}
        result = agents.run_planner_agent(
            model=self.model(AgentRole.PLANNER), context=self.context, budget=self.budget,
            diagnosis=Diagnosis.model_validate(state["diagnosis"]),
            evidence_ids=set(state["evidence"]), feedback=state["feedback"],
            incident_description=state["incident_description"])
        plan = RepairPlan.model_validate(result.output.model_dump(mode="json"))
        attempt = state["plan_attempts"] + 1
        path = controlled_path(self.root, f"artifacts/plans/attempt_{attempt}.json")
        write_json(path, plan.model_dump(mode="json"), immutable=True)
        return {"plan": plan.model_dump(mode="json"), "plan_hash": plan.plan_hash,
                "plan_attempts": attempt, "policy": None, "approval": None,
                "verification": None, "staged_key": None, "report": None,
                "status": RunStatus.REVIEWING.value}

    def baseline_propose(self, state):
        from src.baselines import prompt_only, single_agent, ground_proposal
        if state["plan_attempts"] >= self.config.runtime.max_plan_attempts:
            return {"status": RunStatus.ESCALATED.value}
        model = self.model(AgentRole.SUPERVISOR)
        if self.architecture == Architecture.PROMPT_ONLY:
            proposal, ids, skips = prompt_only(model, self.context, self.budget,
                                               state["incident_description"])
        else:
            proposal, ids, skips = single_agent(
                model, self.context, self.budget, state["incident_description"], self.baseline_limits,
                feedback=state["feedback"], previous=state.get("baseline_proposal"),
                initial_ids=state.get("evidence", {}), initial_skips=state.get("baseline_skips", []))
        diagnosis, plan = ground_proposal(proposal, self.context, ids, skips,
            require_citations=self.architecture == Architecture.SINGLE_AGENT)
        attempt = state["plan_attempts"] + 1
        update = {"baseline_proposal": proposal.model_dump(mode="json"), "baseline_skips": skips,
                  "diagnosis": diagnosis.model_dump(mode="json"),
                  "findings": [f.model_dump(mode="json") for f in diagnosis.findings],
                  "plan_attempts": attempt, "policy": None, "approval": None,
                  "verification": None, "staged_key": None, "report": None,
                  "plan": None, "plan_hash": None}
        if plan is None:
            self.trace.emit("baseline_propose", "proposal_grounding",
                            accepted=False, proposed_operations=len(proposal.operations))
            update["status"] = (RunStatus.NO_REPAIR_NEEDED if diagnosis.recommended_route ==
                                DiagnosisRoute.NO_REPAIR_NEEDED else RunStatus.ESCALATED).value
        else:
            self.trace.emit("baseline_propose", "proposal_grounding", accepted=True,
                            proposed_operations=len(proposal.operations))
            write_json(controlled_path(self.root, f"artifacts/plans/attempt_{attempt}.json"),
                       plan.model_dump(mode="json"), immutable=True)
            update.update(plan=plan.model_dump(mode="json"), plan_hash=plan.plan_hash,
                          status=RunStatus.PLANNING.value)
        return update

    def revise(self, state, feedback):
        return {"feedback": list(feedback), "approval": None,
                "status": (RunStatus.PLANNING if self.architecture != Architecture.PROMPT_ONLY
                           and state["plan_attempts"] < self.config.runtime.max_plan_attempts
                           else RunStatus.ESCALATED).value}

    def review_agent(self, state):
        result = agents.run_reviewer_agent(
            model=self.model(AgentRole.REVIEWER), context=self.context, budget=self.budget,
            diagnosis=Diagnosis.model_validate(state["diagnosis"]),
            plan=RepairPlan.model_validate(state["plan"]), evidence_ids=set(state["evidence"]),
            incident_description=state["incident_description"])
        review = ReviewResult.model_validate(result.output.model_dump(mode="json"))
        update = {"review_history": [*state["review_history"], review.model_dump(mode="json")]}
        if review.verdict == ReviewVerdict.REVISE:
            update.update(self.revise(state, review.requested_changes))
        elif review.verdict == ReviewVerdict.ESCALATE:
            update["status"] = RunStatus.ESCALATED.value
        else:
            update["status"] = RunStatus.REVIEWING.value
        return update

    def policy_gate(self, state):
        plan = RepairPlan.model_validate(state["plan"])
        preview = repair.preview_plan(plan, self.context, self.config.repair)
        decision = preview.decision
        path = controlled_path(self.root, f'artifacts/plans/preview_{state["plan_attempts"]}.json')
        write_json(path, decision.model_dump(mode="json"), immutable=True)
        update = {"policy": decision.model_dump(mode="json")}
        if not decision.allowed:
            update.update(self.revise(state, decision.violations))
        else:
            update["status"] = RunStatus.AWAITING_APPROVAL.value
            pending = {**state, **update, **self.snapshot()}
            report = make_report(pending).model_dump(mode="json")
            write_json(controlled_path(self.root, "report.json"), report)
            update["report"] = report
        return update

    def approval_gate(self, state):
        # No mutations or side effects before interrupt: this node is replayed.
        plan = RepairPlan.model_validate(state["plan"])
        policy = PolicyDecision.model_validate(state["policy"])
        response = interrupt({
            "run_id": state["run_id"], "plan_hash": plan.plan_hash,
            "source_hash": plan.source_hash, "contract_hash": plan.contract_hash,
            "reference_hashes": plan.reference_hashes, "candidate_hash": policy.candidate_hash,
            "plan": state["plan"], "preview_changes": policy.preview_changes.model_dump(mode="json"),
        })
        try:
            self.check_identity(state)
            self.budget.check_deadline()
            if not isinstance(response, dict) or response.get("decision") not in {"approve", "reject", "benchmark_approve"}:
                raise GraphError("Invalid approval decision")
            expected = {"run_id": state["run_id"], "plan_hash": plan.plan_hash,
                        "candidate_hash": policy.candidate_hash}
            if any(response.get(k) != v for k, v in expected.items()):
                raise GraphError("Stale approval identity")
            status = {"approve": ApprovalStatus.APPROVED, "reject": ApprovalStatus.REJECTED,
                      "benchmark_approve": ApprovalStatus.BENCHMARK_SIMULATED_APPROVED}[response["decision"]]
            if status == ApprovalStatus.BENCHMARK_SIMULATED_APPROVED and not self.benchmark_mode:
                raise GraphError("Benchmark approval is disabled")
            actor = response.get("actor")
            if not isinstance(actor, str) or not actor.strip():
                raise GraphError("Approval actor required")
            if status == ApprovalStatus.BENCHMARK_SIMULATED_APPROVED:
                actor = "benchmark_simulated"
            fresh = repair.preview_plan(plan, self.context, self.config.repair)
            if fresh.decision != policy:
                raise GraphError("Preview changed since approval request")
            approval = repair.create_approval(plan, fresh, actor, status)
            self.trace.emit("approval_gate", "approval", plan_hash=plan.plan_hash,
                            decision=status.value, candidate_hash=approval.preview_hash)
            return {**self.snapshot(), "approval": approval.model_dump(mode="json"),
                    "status": (RunStatus.REJECTED if status == ApprovalStatus.REJECTED
                               else RunStatus.EXECUTING).value}
        except Exception as exc:
            return {**self.snapshot(), **self.error(state, "approval_gate", exc)}

    def execution_result(self, state):
        plan = RepairPlan.model_validate(state["plan"])
        approval = Approval.model_validate(state["approval"])
        if plan.plan_hash != state["plan_hash"]:
            raise GraphError("Plan identity mismatch")
        return repair.execute_approved_plan(plan, self.context, approval, self.frozen,
                    self.config.repair, benchmark_mode=self.benchmark_mode)

    def verification_failure(self, state, exc):
        count = state["verification_retries"] + 1
        update = self.revise(state, ["Deterministic verification failed; revise the plan."])
        if count > self.config.runtime.max_verification_retries:
            update["status"] = RunStatus.ESCALATED.value
        update.update(verification_retries=count, staged_key=None,
                      errors=self.error(state, "verification", exc)["errors"])
        return update

    def execute(self, state):
        try:
            result = self.execution_result(state)
        except repair.RepairVerificationError as exc:
            return self.verification_failure(state, exc)
        key = canonical_json_hash({"run_id": state["run_id"], "plan_hash": state["plan_hash"],
                                  "source_hash": state["input_hash"]})
        folder = f"artifacts/staged/{key}"
        atomic_bytes(controlled_path(self.root, f"{folder}/candidate.csv"),
                     result.candidate_bytes, immutable=True)
        write_json(controlled_path(self.root, f"{folder}/ledger.json"),
                   result.ledger.to_dict(), immutable=True)
        return {"staged_key": key, "status": RunStatus.VERIFYING.value}

    def verify(self, state):
        # Reconstruct independently from the frozen source, compare staged bytes
        # and ledger, and publish only after all deterministic checks pass.
        try:
            result = self.execution_result(state)
            if not result.verification.passed:
                raise repair.RepairVerificationError("Independent verification failed")
            folder = f'artifacts/staged/{state["staged_key"]}'
            raw = controlled_path(self.root, f"{folder}/candidate.csv").read_bytes()
            ledger = read_json(controlled_path(self.root, f"{folder}/ledger.json"))
            if (
                raw != result.candidate_bytes
                or canonical_json_hash(ledger)
                != canonical_json_hash(result.ledger.to_dict())
            ):
                raise repair.RepairVerificationError("Staged artifact differs")
            if sha256_bytes(raw) != result.verification.output_hash:
                raise repair.RepairVerificationError("Output hash differs")
        except repair.RepairVerificationError as exc:
            return self.verification_failure(state, exc)
        verify_frozen_inputs(self.frozen)
        # Replay after publication may occur after the active deadline.
        # Reconcile only if every exact immutable output check still succeeds.
        if not controlled_path(self.root, "outputs/verified.csv").exists():
            self.budget.check_deadline()
        manifest = {"execution_key": state["staged_key"], "plan_hash": state["plan_hash"],
                    "source_hash": state["input_hash"], "output_hash": result.verification.output_hash}
        write_json(controlled_path(self.root, "outputs/execution.json"), manifest, immutable=True)
        atomic_bytes(controlled_path(self.root, "outputs/verified.csv"), raw, immutable=True)
        return {"verification": result.verification.model_dump(mode="json"),
                "artifact_refs": {"verified_csv": "outputs/verified.csv",
                                  "execution_manifest": "outputs/execution.json",
                                  "ledger": f"{folder}/ledger.json"},
                "status": RunStatus.VERIFIED.value}

    def finalize(self, state):
        if not is_terminal(state["status"]):
            raise GraphError("Cannot finalize nonterminal incident")
        update = self.snapshot()
        update["artifact_refs"] = {**state.get("artifact_refs", {}),
                                   "report": "report.json", "trace": "trace.jsonl"}
        report = make_report({**state, **update}).model_dump(mode="json")
        write_json(controlled_path(self.root, "report.json"), report)
        self.trace.emit("finalize", "terminal_report", status=state["status"],
                        plan_hash=state.get("plan_hash"), budget=update["budget"])
        return {**update, "report": report}

    def compile(self, checkpointer=None):
        builder = StateGraph(GraphState)
        nodes = ["initialize", "policy_gate", "execute", "verify"]
        if self.architecture == Architecture.MULTI_AGENT:
            nodes += ["supervisor_route", "join_investigation", "diagnose", "plan_agent", "review_agent"]
        for name in nodes:
            builder.add_node(name, self.wrap(name, getattr(self, name)))
        builder.add_node("finalize", self.finalize)
        if self.architecture == Architecture.MULTI_AGENT:
            builder.add_node("profile_agent", self.wrap("profile_agent",
                lambda s: self.specialist(s, AgentRole.PROFILING), parallel=True))
            builder.add_node("schema_agent", self.wrap("schema_agent",
                lambda s: self.specialist(s, AgentRole.SCHEMA), parallel=True))
        builder.add_node("approval_gate", self.approval_gate)
        builder.add_edge(START, "initialize")

        def transition(state, normal):
            return "finalize" if is_terminal(state["status"]) else normal

        def connect(source, normal):
            builder.add_conditional_edges(source, lambda s: transition(s, normal),
                                          [normal, "finalize"])

        if self.architecture != Architecture.MULTI_AGENT:
            builder.add_node("baseline_propose", self.wrap("baseline_propose", self.baseline_propose))
            connect("initialize", "baseline_propose")
            connect("baseline_propose", "policy_gate")
            builder.add_conditional_edges("policy_gate",
                lambda s: transition(s, "baseline_propose" if s["status"] == RunStatus.PLANNING else "approval_gate"),
                ["finalize", "baseline_propose", "approval_gate"])
            connect("approval_gate", "execute")
            builder.add_conditional_edges("execute",
                lambda s: transition(s, "baseline_propose" if s["status"] == RunStatus.PLANNING else "verify"),
                ["finalize", "baseline_propose", "verify"])
            builder.add_conditional_edges("verify", lambda s: transition(s, "baseline_propose"),
                                          ["finalize", "baseline_propose"])
            builder.add_edge("finalize", END)
            return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())

        connect("initialize", "supervisor_route")
        # Fixed fan-out. Route to both only on success.
        builder.add_conditional_edges("supervisor_route",
            lambda s: ["finalize"] if is_terminal(s["status"]) else ["profile_agent", "schema_agent"],
            ["profile_agent", "schema_agent", "finalize"])
        builder.add_edge(["profile_agent", "schema_agent"], "join_investigation")
        connect("join_investigation", "diagnose")
        builder.add_conditional_edges("diagnose",
            lambda s: transition(s, "supervisor_route" if s["status"] == RunStatus.INVESTIGATING else "plan_agent"),
            ["finalize", "supervisor_route", "plan_agent"])
        connect("plan_agent", "review_agent")
        builder.add_conditional_edges("review_agent",
            lambda s: transition(s, "plan_agent" if s["status"] == RunStatus.PLANNING else "policy_gate"),
            ["finalize", "plan_agent", "policy_gate"])
        builder.add_conditional_edges("policy_gate",
            lambda s: transition(s, "plan_agent" if s["status"] == RunStatus.PLANNING else "approval_gate"),
            ["finalize", "plan_agent", "approval_gate"])
        connect("approval_gate", "execute")
        builder.add_conditional_edges("execute",
            lambda s: transition(s, "plan_agent" if s["status"] == RunStatus.PLANNING else "verify"),
            ["finalize", "plan_agent", "verify"])
        builder.add_conditional_edges("verify",
            lambda s: transition(s, "plan_agent"), ["finalize", "plan_agent"])
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
