"""DataSentinel Phase 6: bounded, evidence-grounded agent implementations.

All agents are read-only. Plans and reviews are advisory; the deterministic
repair policy, approval gate and verification remain mandatory (Phase 7).
Share one RunContext and BudgetController per incident. Use separate fake
model instances for parallel branches, or an appropriate real model adapter.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from threading import RLock
from time import monotonic
from typing import Any, Callable, TypeVar

from langchain_core.messages import HumanMessage, ToolMessage, convert_to_messages
from pydantic import Field, ValidationError

from src.config import RuntimeConfig
from src.contracts import (
    ColumnType, Diagnosis, DiagnosisRoute, Evidence, Finding, IssueCode,
    Repairability, RepairPlan, ReviewResult, ReviewVerdict, Severity, StrictModel,
)
from src.model import (
    ModelAdapter, ModelInvocationError, ModelUsage, StructuredOutputError,
)
from src.prompts import AgentRole, build_messages, get_allowed_tools
from src.repair import RepairError, validate_operation_evidence
from src.state import RuntimeBudget, create_budget
from src.tools import EvidenceRegistry, RunContext, execute_tool

T = TypeVar("T", bound=StrictModel)


class AgentError(RuntimeError):
    """Base exception for agent execution."""


class AgentBudgetError(AgentError):
    """Runtime budget or deadline exceeded."""


class AgentToolError(AgentError):
    """Malformed tool request."""


class EvidenceValidationError(AgentError):
    """Unsupported evidence or unsafe structured output."""


class AgentOutputError(AgentError):
    """Agent could not produce an acceptable structured result."""


class SpecialistResult(StrictModel):
    """Typed result shared by the profiling and schema specialists."""

    findings: list[Finding] = Field(default_factory=list)
    skipped_checks: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1, max_length=2000)


@dataclass
class BudgetController:
    config: RuntimeConfig
    counters: RuntimeBudget = field(default_factory=create_budget)
    started_at: float = field(default_factory=monotonic)
    _lock: Any = field(default_factory=RLock, init=False, repr=False)

    def check_deadline(self) -> None:
        if monotonic() - self.started_at >= self.config.deadline_s:
            raise AgentBudgetError("Incident deadline exceeded.")

    def _reserve(self, key: str, limit: int) -> None:
        with self._lock:
            self.check_deadline()
            if self.counters[key] >= limit:
                raise AgentBudgetError(f"{key} budget exhausted.")
            self.counters[key] += 1

    def reserve_model_call(self) -> None:
        self._reserve("model_calls", self.config.max_model_calls)

    def reserve_tool_call(self) -> None:
        self._reserve("tool_calls", self.config.max_tool_calls)

    def record_model_failure(self) -> None:
        with self._lock:
            self.counters["failed_model_calls"] += 1

    def record_tool_failure(self) -> None:
        with self._lock:
            self.counters["failed_tool_calls"] += 1

    def record_usage(self, usage: ModelUsage) -> None:
        with self._lock:
            if usage.input_tokens is not None:
                self.counters["input_tokens"] += usage.input_tokens
            if usage.output_tokens is not None:
                self.counters["output_tokens"] += usage.output_tokens
            if usage.input_tokens is not None or usage.output_tokens is not None:
                self.counters["token_usage_reported_calls"] += 1

    def snapshot(self) -> RuntimeBudget:
        with self._lock:
            return self.counters.copy()


def make_tool_schema(name: str, description: str,
                     properties: dict[str, Any] | None = None,
                     required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": required or [], "additionalProperties": False},
    }}


TOOL_SCHEMAS = {
    "profile_dataset": make_tool_schema(
        "profile_dataset", "Inspect dataset statistics and missing values.",
        {"columns": {"type": "array", "items": {"type": "string"}}}),
    "validate_schema": make_tool_schema("validate_schema", "Check schema and types."),
    "check_duplicates": make_tool_schema("check_duplicates", "Check exact and conflicting duplicates."),
    "check_business_rules": make_tool_schema("check_business_rules", "Check nullability and numeric bounds."),
    "check_reference": make_tool_schema(
        "check_reference", "Check a declared reference mapping.",
        {"reference_id": {"type": "string"}}, ["reference_id"]),
    "detect_outliers": make_tool_schema(
        "detect_outliers", "Detect statistical outliers in a numeric column.",
        {"column": {"type": "string"}}, ["column"]),
    "sample_rows": make_tool_schema(
        "sample_rows", "Inspect a bounded sample of physical rows.",
        {"row_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}},
         "limit": {"type": "integer", "minimum": 1}}),
}


def get_role_tool_schemas(role: AgentRole) -> list[dict[str, Any]]:
    return [TOOL_SCHEMAS[name] for name in get_allowed_tools(role)]


@dataclass
class AgentRunResult:
    role: AgentRole
    output: StrictModel
    evidence_ids: list[str] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    tool_rounds: int = 0
    skipped_checks: list[str] = field(default_factory=list)
    optional_skips: list[str] = field(default_factory=list)


def invoke_with_budget(invocation: Callable[[], Any], budget: BudgetController) -> Any:
    attempts = budget.config.max_provider_retries + 1
    for attempt in range(attempts):
        budget.reserve_model_call()
        try:
            response = invocation()
        except ModelInvocationError:
            budget.record_model_failure()
            if attempt + 1 == attempts:
                raise
            continue
        except Exception:
            budget.record_model_failure()
            raise
        budget.record_usage(response.usage)
        budget.check_deadline()
        return response
    raise AgentOutputError("Model invocation failed.")


def execute_agent_tool(role: AgentRole, context: RunContext,
                       budget: BudgetController, call: dict[str, Any]) -> dict[str, Any]:
    budget.reserve_tool_call()
    name = call.get("name")
    if not isinstance(name, str) or name not in get_allowed_tools(role):
        budget.record_tool_failure()
        return {"tool_name": "<unauthorized>", "ok": False, "evidence_ids": [],
                "summary": {}, "samples": [], "skipped_checks": [],
                "optional_skips": [], "error_code": "UNAUTHORIZED_TOOL",
                "error_message": "Tool is not permitted for this role."}
    result = execute_tool(context, name, call.get("args", {}))
    if not result["ok"]:
        budget.record_tool_failure()
    budget.check_deadline()
    return result


def collect_evidence_ids(results: list[dict[str, Any]]) -> set[str]:
    return {eid for result in results for eid in result.get("evidence_ids", [])}


def collect_skipped_checks(results: list[dict[str, Any]]) -> list[str]:
    skipped = set()
    for result in results:
        skipped.update(result.get("skipped_checks", []))
        if not result["ok"] and not result.get("skipped_checks"):
            skipped.add(f'{result["tool_name"]}:{result.get("error_code", "FAILED")}')
    return sorted(skipped)


def run_agent(
    *, role: AgentRole, model: ModelAdapter, context: RunContext,
    budget: BudgetController, public_context: dict[str, Any], output_schema: type[T],
    output_validator: Callable[[T, set[str]], None] | None = None,
    initial_evidence_ids: set[str] | None = None,
) -> AgentRunResult:
    """Bounded tool loop followed by a separate typed-output invocation."""
    role = AgentRole(role)
    context.verify_context()
    messages = convert_to_messages(build_messages(role, public_context))
    tools = get_role_tool_schemas(role)
    tool_results: list[dict[str, Any]] = []
    evidence_ids = set(initial_evidence_ids or ())
    for eid in evidence_ids:
        resolve_evidence(context.evidence, eid)
    tool_rounds = 0

    if tools:
        for _ in range(budget.config.max_agent_tool_rounds):
            response = invoke_with_budget(lambda: model.invoke(messages, tools), budget)
            if response.message.invalid_tool_calls:
                raise AgentToolError("Malformed tool calls.")
            messages.append(response.message)
            if not response.tool_calls:
                break
            tool_rounds += 1
            call_ids = [call.get("id") for call in response.tool_calls]
            if any(not isinstance(cid, str) or not cid for cid in call_ids) or len(set(call_ids)) != len(call_ids):
                raise AgentToolError("Missing or duplicate tool call IDs.")
            for call in response.tool_calls:
                result = execute_agent_tool(role, context, budget, call)
                tool_results.append(result)
                evidence_ids.update(result.get("evidence_ids", []))
                messages.append(ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, allow_nan=False),
                    tool_call_id=call["id"],
                ))

    final_instruction = (
        "Return the final structured result now. Do not request more tools. "
        "Cite only evidence IDs supplied in context or tool results. "
        "For each finding use exactly one evidence ID and its exact count and severity. "
        "Report failed or incomplete checks."
    )
    # The specialist validator requires coverage of every distinct evidence ID,
    # even when different tools detect the same logical issue. Give the model
    # that exact contract using only its own trusted, already-observed evidence.
    ledger = None
    if output_schema is SpecialistResult:
        ledger = specialist_evidence_ledger(context.evidence, evidence_ids)
        final_instruction += (
            "\nReturn exactly one finding for EVERY entry in the required evidence "
            "ledger below. Copy each evidence_id as a one-element evidence_ids list "
            "and copy issue_code, severity and affected_count exactly. "
            "Do not merge or omit distinct evidence IDs even if they describe the "
            "same issue; the supervisor deduplicates overlapping findings later. "
            "Supply an evidence-grounded explanation and repairability for each finding. "
            "If the ledger is empty, return no findings.\n"
            "Required evidence ledger: " + json.dumps(ledger, ensure_ascii=False)
        )
    messages.append(HumanMessage(content=final_instruction))
    for attempt in range(2):
        output = None
        try:
            response = invoke_with_budget(
                lambda: model.invoke_structured(messages, output_schema), budget)
            output = output_schema.model_validate(response.parsed)
            if output_validator is not None:
                output_validator(output, evidence_ids)
            break
        except (StructuredOutputError, ValidationError, EvidenceValidationError) as exc:
            # EvidenceValidationError messages here are authored by our validators.
            # Never echo provider error details or arbitrary model-generated text.
            feedback = str(exc) if isinstance(exc, EvidenceValidationError) else "Output schema validation failed."
            discrepancies = (
                specialist_discrepancies(output, ledger)
                if ledger is not None and isinstance(output, SpecialistResult)
                else None
            )
            record_failure = getattr(model, "record_validation_failure", None)
            if callable(record_failure):
                record_failure(schema=output_schema.__name__, attempt=attempt + 1,
                               error_type=type(exc).__name__, reason=feedback,
                               discrepancies=discrepancies)
            if attempt == 1:
                raise AgentOutputError(f"{role.value} failed structured validation.") from exc
            correction = (
                "Produce a new complete structured result using the original evidence. "
                f"Validation problem: {feedback}"
            )
            if discrepancies is not None:
                correction += (
                    "\nCorrect these discrepancies against the required evidence ledger: "
                    + json.dumps(discrepancies, ensure_ascii=False)
                )
            if ledger is not None:
                correction += (
                    "\nReturn exactly one finding per required evidence ID, without merging "
                    "or omitting entries. Use the exact metadata from the ledger above."
                )
            messages.append(HumanMessage(content=correction))
    budget.check_deadline()
    return AgentRunResult(
        role=role, output=output, evidence_ids=sorted(evidence_ids),
        tool_results=tool_results, tool_rounds=tool_rounds,
        skipped_checks=collect_skipped_checks(tool_results),
        optional_skips=sorted({s for r in tool_results for s in r.get("optional_skips", [])}),
    )


# Evidence validation --------------------------------------------------------

def resolve_evidence(registry: EvidenceRegistry, evidence_id: str, *,
                     issue_code: IssueCode | None = None,
                     allowed_ids: set[str] | None = None) -> dict[str, Any]:
    if allowed_ids is not None and evidence_id not in allowed_ids:
        raise EvidenceValidationError("Evidence was not available to this agent.")
    try:
        return registry.get(evidence_id, issue_code=issue_code)
    except ValueError as exc:
        raise EvidenceValidationError("Unknown or invalid evidence reference.") from exc


def specialist_evidence_ledger(registry: EvidenceRegistry,
                               allowed_ids: set[str]) -> list[dict[str, Any]]:
    """Compact authoritative metadata; never include rows or evaluator labels."""
    ledger = []
    for eid in sorted(allowed_ids):
        evidence = resolve_evidence(registry, eid)["evidence"]
        ledger.append({
            "evidence_id": eid,
            "tool_name": evidence["tool_name"],
            "issue_code": evidence["issue_code"],
            "column": evidence["column"],
            "severity": evidence["details"]["severity"],
            "affected_count": evidence["affected_count"],
        })
    return ledger


def specialist_discrepancies(result: SpecialistResult,
                             ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify exact expected IDs/fields, without echoing untrusted output."""
    expected = {entry["evidence_id"]: entry for entry in ledger}
    seen: set[str] = set()
    duplicates: set[str] = set()
    invalid_findings: list[int] = []
    mismatches = []
    for position, finding in enumerate(result.findings, start=1):
        if len(finding.evidence_ids) != 1 or finding.evidence_ids[0] not in expected:
            invalid_findings.append(position)
            continue
        eid = finding.evidence_ids[0]
        if eid in seen:
            duplicates.add(eid)
        seen.add(eid)
        actual = {
            "issue_code": finding.issue_code.value,
            "severity": finding.severity.value,
            "affected_count": finding.affected_count,
        }
        fields = {key: expected[eid][key] for key, value in actual.items()
                  if value != expected[eid][key]}
        if fields:
            mismatches.append({"evidence_id": eid, "required": fields})
    return {
        "missing_evidence_ids": sorted(set(expected) - seen),
        "duplicate_evidence_ids": sorted(duplicates),
        "invalid_finding_positions": invalid_findings,
        "metadata_mismatches": mismatches,
    }


def validate_finding(finding: Finding, registry: EvidenceRegistry,
                     allowed_ids: set[str] | None = None) -> None:
    if len(finding.evidence_ids) != 1:
        raise EvidenceValidationError("Use exactly one evidence record per finding.")
    record = resolve_evidence(registry, finding.evidence_ids[0],
                              issue_code=finding.issue_code, allowed_ids=allowed_ids)
    evidence = Evidence.model_validate(record["evidence"])
    if finding.affected_count != evidence.affected_count:
        raise EvidenceValidationError("Finding count does not match evidence.")
    if finding.severity.value != evidence.details.get("severity"):
        raise EvidenceValidationError("Finding severity does not match evidence.")
    if finding.issue_code == IssueCode.STATISTICAL_OUTLIER and finding.severity != Severity.WARNING:
        raise EvidenceValidationError("Statistical outliers must remain warnings.")


def validate_finding_coverage(findings: list[Finding], required_ids: set[str]) -> None:
    reported = {eid for finding in findings for eid in finding.evidence_ids}
    if required_ids - reported:
        raise EvidenceValidationError(
            f"{len(required_ids - reported)} required evidence records were omitted.")


def _validate_findings(findings: list[Finding], registry: EvidenceRegistry,
                       allowed_ids: set[str]) -> None:
    seen: set[str] = set()
    for finding in findings:
        validate_finding(finding, registry, allowed_ids)
        eid = finding.evidence_ids[0]
        if eid in seen:
            raise EvidenceValidationError("Duplicate finding evidence.")
        seen.add(eid)


def validate_specialist_result(result: SpecialistResult, registry: EvidenceRegistry,
                               allowed_ids: set[str]) -> None:
    _validate_findings(result.findings, registry, allowed_ids)
    validate_finding_coverage(result.findings, allowed_ids)


def build_public_context(context: RunContext, incident_description: str = "") -> dict[str, Any]:
    payload = {
        "run_id": context.run_id,
        "incident_description": incident_description,
        "dataset": {"name": context.contract.dataset_name,
                    "input_hash": context.dataset.source_hash,
                    "row_count": context.dataset.row_count,
                    "columns": list(context.dataset.headers)},
        "contract": context.contract.model_dump(mode="json"),
        "contract_hash": context.evidence.contract_hash,
        "reference_ids": [r.id for r in context.contract.references],
        "reference_hashes": context.evidence.reference_hashes.copy(),
    }
    if getattr(context, "benchmark_excerpt", False):
        from src.baselines import raw_excerpt
        payload["raw_excerpt"] = raw_excerpt(context)
    return payload


def _public_evidence(context: RunContext, ids: set[str]) -> list[dict[str, Any]]:
    records = []
    for eid in sorted(ids):
        record = resolve_evidence(context.evidence, eid)
        evidence = Evidence.model_validate(record["evidence"]).model_dump(
            mode="json", exclude={"artifact_ref"})
        details = record["content"]["issue"]["details"]
        # Include only bounded non-row detail necessary to select safe operations.
        keys = ("present_aliases", "alias_targets", "repairable", "recoverable",
                "reference_id", "reference_hash", "policy_allows_fill",
                "lossless_normalization_count")
        evidence["operation_hints"] = {key: details[key] for key in keys if key in details}
        records.append(evidence)
    return records


# Profiling and schema specialists -----------------------------------------

def get_mandatory_checks(role: AgentRole, context: RunContext) -> list[tuple[str, dict[str, Any]]]:
    if role == AgentRole.PROFILING:
        return [("profile_dataset", {}), ("check_duplicates", {})] + [
            ("detect_outliers", {"column": column})
            for column, rule in context.contract.columns.items()
            if rule.type in (ColumnType.INTEGER, ColumnType.DECIMAL)
        ]
    if role == AgentRole.SCHEMA:
        return [("validate_schema", {}), ("check_business_rules", {})] + [
            ("check_reference", {"reference_id": ref.id}) for ref in context.contract.references
        ]
    return []


def run_mandatory_checks(role: AgentRole, context: RunContext,
                         budget: BudgetController) -> list[dict[str, Any]]:
    return [execute_agent_tool(role, context, budget, {"name": name, "args": args})
            for name, args in get_mandatory_checks(role, context)]


def run_specialist(*, role: AgentRole, model: ModelAdapter, context: RunContext,
                   budget: BudgetController, incident_description: str = "") -> AgentRunResult:
    role = AgentRole(role)
    if role not in (AgentRole.PROFILING, AgentRole.SCHEMA):
        raise AgentError("Invalid specialist role.")
    mandatory = run_mandatory_checks(role, context, budget)
    ids = collect_evidence_ids(mandatory)
    public = build_public_context(context, incident_description)
    public["mandatory_check_results"] = mandatory

    def validator(output: SpecialistResult, allowed: set[str]) -> None:
        validate_specialist_result(output, context.evidence, allowed)

    result = run_agent(role=role, model=model, context=context, budget=budget,
                       public_context=public, output_schema=SpecialistResult,
                       initial_evidence_ids=ids, output_validator=validator)
    result.tool_results = mandatory + result.tool_results
    result.skipped_checks = sorted(set(collect_skipped_checks(result.tool_results))
                                   | set(result.output.skipped_checks))
    result.optional_skips = sorted({s for r in result.tool_results for s in r.get("optional_skips", [])})
    result.output.skipped_checks = result.skipped_checks
    return result


def run_profiling_agent(*, model: ModelAdapter, context: RunContext,
                        budget: BudgetController, incident_description: str = "") -> AgentRunResult:
    return run_specialist(role=AgentRole.PROFILING, model=model, context=context,
                          budget=budget, incident_description=incident_description)


def run_schema_agent(*, model: ModelAdapter, context: RunContext,
                     budget: BudgetController, incident_description: str = "") -> AgentRunResult:
    return run_specialist(role=AgentRole.SCHEMA, model=model, context=context,
                          budget=budget, incident_description=incident_description)


# Supervisor ----------------------------------------------------------------

def _issue(registry: EvidenceRegistry, eid: str) -> dict[str, Any]:
    return resolve_evidence(registry, eid)["content"]["issue"]


def _finding_key(issue: dict[str, Any]) -> tuple:
    # Use the full physical row IDs, never the bounded evidence sample.
    return (issue["issue_code"], issue["column"], issue["severity"],
            issue["affected_count"], tuple(sorted(issue["row_ids"])))


def merge_specialist_findings(results: list[AgentRunResult],
                              registry: EvidenceRegistry) -> list[Finding]:
    merged: dict[tuple, Finding] = {}
    for result in results:
        for finding in result.output.findings:
            validate_finding(finding, registry, set(result.evidence_ids))
            issue = _issue(registry, finding.evidence_ids[0])
            key = _finding_key(issue)
            candidate = finding.model_copy(deep=True)
            existing = merged.get(key)
            if existing is None:
                merged[key] = candidate
            else:
                previous = _issue(registry, existing.evidence_ids[0])
                # Prefer evidence with trusted recovery details over a generic null check.
                if issue["details"].get("recoverable") and not previous["details"].get("recoverable"):
                    merged[key] = candidate
                if existing.repairability != candidate.repairability:
                    merged[key].repairability = Repairability.UNCERTAIN
    return list(merged.values())


def _repairability(finding: Finding, context: RunContext, ids: set[str]) -> Repairability:
    """Conservative catalog-based eligibility, not permission to execute."""
    issue = _issue(context.evidence, finding.evidence_ids[0])
    code, column, details = finding.issue_code, issue["column"], issue["details"]
    contract = context.contract
    permitted = False
    if code == IssueCode.MISSING_COLUMN:
        permitted = bool(details.get("repairable")) and len(details.get("present_aliases", [])) == 1
    elif code == IssueCode.EXTRA_COLUMN:
        targets = details.get("alias_targets", [])
        permitted = len(targets) == 1 and sum(
            a in context.dataset.headers for a in contract.columns[targets[0]].aliases
        ) == 1
    elif code == IssueCode.EXACT_DUPLICATE:
        permitted = contract.repair_policy.allow_exact_deduplication
    elif code in (IssueCode.NONCANONICAL_DATE, IssueCode.NONCANONICAL_ENUM):
        permitted = column != contract.primary_key
    elif code == IssueCode.INVALID_TYPE:
        permitted = (column != contract.primary_key
                     and column in contract.columns
                     and contract.columns[column].type in (ColumnType.INTEGER, ColumnType.DECIMAL)
                     and details.get("lossless_normalization_count", 0) == issue["affected_count"])
    elif code == IssueCode.NULL_REQUIRED and column != contract.primary_key:
        recoverable: set[int] = set()
        for eid in ids:
            other = _issue(context.evidence, eid)
            if (other["issue_code"] == code.value and other["column"] == column
                    and other["details"].get("recoverable") is True):
                recoverable.update(other["row_ids"])
        permitted = (contract.repair_policy.allow_reference_fill
                     and bool(issue["row_ids"])
                     and set(issue["row_ids"]).issubset(recoverable))
    elif code == IssueCode.STATISTICAL_OUTLIER:
        return Repairability.UNCERTAIN
    return Repairability.REPAIRABLE if permitted else Repairability.UNREPAIRABLE


def determine_safe_route(diagnosis: Diagnosis, context: RunContext | None = None) -> DiagnosisRoute:
    errors = [f for f in diagnosis.findings if f.severity == Severity.ERROR]
    if diagnosis.skipped_checks:
        # Header aliases can legitimately block checks on the original input.
        # Permit planning only for known structural skips that the repair preview
        # will have to resolve. Other incomplete checks always escalate.
        if context is None:
            return DiagnosisRoute.ESCALATE
        aliases = {
            _issue(context.evidence, f.evidence_ids[0])["column"]
            for f in errors
            if f.issue_code == IssueCode.MISSING_COLUMN
            and f.repairability == Repairability.REPAIRABLE
        }
        expected_skips = {
            f"{kind}:{col}:missing_column"
            for col in aliases for kind in ("schema", "profile", "duplicates", "business_rules", "outliers")
        }
        for ref in context.contract.references:
            if ref.local_key in aliases:
                expected_skips.add(f"reference:{ref.id}:missing_lookup_column")
            for col in ref.field_map:
                if col in aliases:
                    expected_skips.add(f"reference:{ref.id}:{col}:missing_column")
        if not set(diagnosis.skipped_checks).issubset(expected_skips):
            return DiagnosisRoute.ESCALATE
    if not errors:
        return DiagnosisRoute.NO_REPAIR_NEEDED
    if any(f.repairability != Repairability.REPAIRABLE for f in errors):
        return DiagnosisRoute.ESCALATE
    return DiagnosisRoute.PLAN_REPAIR


def validate_diagnosis(diagnosis: Diagnosis, registry: EvidenceRegistry,
                       allowed_ids: set[str], required_ids: set[str]) -> None:
    _validate_findings(diagnosis.findings, registry, allowed_ids)
    validate_finding_coverage(diagnosis.findings, required_ids)
    for hypothesis in diagnosis.hypotheses:
        for eid in hypothesis.evidence_ids:
            resolve_evidence(registry, eid, allowed_ids=allowed_ids)


def run_supervisor_agent(*, model: ModelAdapter, context: RunContext,
                         budget: BudgetController, profiling_result: AgentRunResult,
                         schema_result: AgentRunResult,
                         incident_description: str = "") -> AgentRunResult:
    branches = [profiling_result, schema_result]
    for branch, expected_role in zip(branches, (AgentRole.PROFILING, AgentRole.SCHEMA)):
        if branch.role != expected_role or not isinstance(branch.output, SpecialistResult):
            raise AgentError("Invalid supervisor branch inputs.")
        validate_specialist_result(branch.output, context.evidence, set(branch.evidence_ids))
    allowed = {eid for branch in branches for eid in branch.evidence_ids}
    findings = merge_specialist_findings(branches, context.evidence)
    for finding in findings:
        finding.repairability = _repairability(finding, context, allowed)
    required = {eid for finding in findings for eid in finding.evidence_ids}
    skips = {s for result in branches for s in result.skipped_checks + result.output.skipped_checks}
    public = build_public_context(context, incident_description)
    public.update(profiling_summary=profiling_result.output.summary,
                  schema_summary=schema_result.output.summary,
                  merged_findings=[f.model_dump(mode="json") for f in findings],
                  skipped_checks=sorted(skips), evidence=_public_evidence(context, allowed))
    public["instruction"] = "Report the merged findings using their supplied evidence IDs."

    def validator(output: Diagnosis, available: set[str]) -> None:
        validate_diagnosis(output, context.evidence, available, required)

    result = run_agent(role=AgentRole.SUPERVISOR, model=model, context=context,
                       budget=budget, public_context=public, output_schema=Diagnosis,
                       output_validator=validator, initial_evidence_ids=allowed)
    diagnosis = result.output
    # Canonical deterministic findings and counts are authoritative.
    model_findings = {f.evidence_ids[0]: f for f in diagnosis.findings}
    for finding in findings:
        proposed = model_findings[finding.evidence_ids[0]]
        finding.explanation = proposed.explanation
        if proposed.repairability != Repairability.REPAIRABLE:
            finding.repairability = proposed.repairability
    diagnosis.findings = findings
    diagnosis.skipped_checks = sorted(skips | set(diagnosis.skipped_checks))
    safe_route = determine_safe_route(diagnosis, context)
    if diagnosis.recommended_route != DiagnosisRoute.ESCALATE:
        diagnosis.recommended_route = safe_route
    result.skipped_checks = diagnosis.skipped_checks
    result.optional_skips = sorted({s for branch in branches for s in branch.optional_skips})
    return result


# Repair planning and independent review -----------------------------------

def validate_plan_evidence(plan: RepairPlan, context: RunContext,
                           allowed_ids: set[str]) -> None:
    context.verify_context()
    if (plan.source_hash != context.dataset.source_hash
            or plan.contract_hash != context.evidence.contract_hash
            or plan.reference_hashes != context.evidence.reference_hashes):
        raise EvidenceValidationError("Plan input hashes must match the current run.")
    for operation in plan.operations:
        for eid in operation.evidence_ids:
            resolve_evidence(context.evidence, eid, allowed_ids=allowed_ids)
        try:
            # Reuse the deterministic Phase 4 evidence/operation matcher.
            validate_operation_evidence(operation, context)
        except (RepairError, ValueError, KeyError) as exc:
            raise EvidenceValidationError(
                "An operation is not supported by its cited evidence.") from exc
        if operation.kind == "drop_exact_duplicates":
            if not context.contract.repair_policy.allow_exact_deduplication:
                raise EvidenceValidationError("Exact deduplication is disabled.")
        elif operation.kind == "fill_from_reference":
            if not context.contract.repair_policy.allow_reference_fill:
                raise EvidenceValidationError("Reference filling is disabled.")
        if getattr(operation, "column", None) == context.contract.primary_key:
            raise EvidenceValidationError("Primary-key values may not be changed.")
    _validate_findings(plan.unresolved_findings, context.evidence, allowed_ids)


def run_planner_agent(*, model: ModelAdapter, context: RunContext,
                      budget: BudgetController, diagnosis: Diagnosis,
                      evidence_ids: set[str] | list[str] | None = None,
                      feedback: list[str] | None = None,
                      incident_description: str = "") -> AgentRunResult:
    if (diagnosis.recommended_route != DiagnosisRoute.PLAN_REPAIR
            or determine_safe_route(diagnosis, context) != DiagnosisRoute.PLAN_REPAIR):
        raise AgentError("Diagnosis does not permit repair planning.")
    ids = set(evidence_ids or ()) | {eid for f in diagnosis.findings for eid in f.evidence_ids}
    ids.update(eid for h in diagnosis.hypotheses for eid in h.evidence_ids)
    validate_diagnosis(diagnosis, context.evidence, ids,
                       {eid for f in diagnosis.findings for eid in f.evidence_ids})
    public = build_public_context(context, incident_description)
    public.update(diagnosis=diagnosis.model_dump(mode="json"),
                  evidence=_public_evidence(context, ids),
                  source_hash=context.dataset.source_hash,
                  feedback=list(feedback or []))

    def validator(output: RepairPlan, allowed: set[str]) -> None:
        validate_plan_evidence(output, context, allowed)

    result = run_agent(role=AgentRole.PLANNER, model=model, context=context,
                       budget=budget, public_context=public, output_schema=RepairPlan,
                       output_validator=validator, initial_evidence_ids=ids)
    # A failed additional investigation cannot be silently ignored.
    if result.skipped_checks:
        raise AgentOutputError("Planning investigation was incomplete.")
    return result


# Alias supports either naming convention in Phase 7.
run_repair_planning_agent = run_planner_agent


def validate_review_result(review: ReviewResult, plan: RepairPlan,
                           context: RunContext, allowed_ids: set[str]) -> None:
    operations = {operation.operation_id for operation in plan.operations}
    for objection in review.objections:
        if objection.operation_id is not None and objection.operation_id not in operations:
            raise EvidenceValidationError("Review cites an unknown operation.")
        for eid in objection.evidence_ids:
            resolve_evidence(context.evidence, eid, allowed_ids=allowed_ids)
    if review.verdict == ReviewVerdict.ACCEPTED and any(
        f.severity == Severity.ERROR for f in plan.unresolved_findings
    ):
        raise EvidenceValidationError("Cannot accept a plan with unresolved blocking findings.")


def run_reviewer_agent(*, model: ModelAdapter, context: RunContext,
                       budget: BudgetController, diagnosis: Diagnosis, plan: RepairPlan,
                       evidence_ids: set[str] | list[str] | None = None,
                       incident_description: str = "") -> AgentRunResult:
    ids = set(evidence_ids or ()) | {eid for f in diagnosis.findings for eid in f.evidence_ids}
    ids.update(eid for h in diagnosis.hypotheses for eid in h.evidence_ids)
    ids.update(eid for op in plan.operations for eid in op.evidence_ids)
    ids.update(eid for f in plan.unresolved_findings for eid in f.evidence_ids)
    validate_plan_evidence(plan, context, ids)
    public = build_public_context(context, incident_description)
    public.update(diagnosis=diagnosis.model_dump(mode="json"),
                  plan=plan.model_dump(mode="json"), plan_hash=plan.plan_hash,
                  evidence=_public_evidence(context, ids),
                  review_instruction="Use verdict accepted, revise, or escalate. Acceptance is advisory only.")

    def validator(output: ReviewResult, allowed: set[str]) -> None:
        validate_review_result(output, plan, context, allowed)

    return run_agent(role=AgentRole.REVIEWER, model=model, context=context,
                     budget=budget, public_context=public, output_schema=ReviewResult,
                     output_validator=validator, initial_evidence_ids=ids)


run_independent_reviewer = run_reviewer_agent
