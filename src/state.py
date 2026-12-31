
"""
Shared LangGraph state for DataSentinel.

Defines lifecycle status, parallel state reducers,
runtime counters and initial incident state.
"""

from __future__ import annotations

from copy import deepcopy
from enum import StrEnum
from typing import Annotated, Any, TypedDict


# ============================================================
# 1. Run lifecycle
# ============================================================

class RunStatus(StrEnum):
    INITIALIZED = "INITIALIZED"
    INVESTIGATING = "INVESTIGATING"
    PLANNING = "PLANNING"
    REVIEWING = "REVIEWING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"

    NO_REPAIR_NEEDED = "NO_REPAIR_NEEDED"
    VERIFIED = "VERIFIED"
    ESCALATED = "ESCALATED"
    REJECTED = "REJECTED"
    ERROR = "ERROR"


TERMINAL_STATUSES = frozenset({
    RunStatus.NO_REPAIR_NEEDED,
    RunStatus.VERIFIED,
    RunStatus.ESCALATED,
    RunStatus.REJECTED,
    RunStatus.ERROR,
})


def is_terminal(status: str) -> bool:
    """Return whether the incident has reached a final state."""
    return status in TERMINAL_STATUSES


# ============================================================
# 2. State reducers
# ============================================================

class StateConflictError(ValueError):
    """Raised when identical state IDs contain different data."""


def merge_by_id(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Merge records by stable ID.

    Identical records are deduplicated.
    Conflicting records are rejected.
    Input dictionaries are never mutated.
    """
    merged = deepcopy(left)

    for record_id, record in right.items():

        if record_id in merged:
            if merged[record_id] != record:
                raise StateConflictError(
                    f"Conflicting state record: {record_id}"
                )
        else:
            merged[record_id] = deepcopy(record)

    return merged


# ============================================================
# 3. Runtime usage
# ============================================================

class RuntimeBudget(TypedDict):
    model_calls: int
    tool_calls: int
    failed_model_calls: int
    failed_tool_calls: int
    input_tokens: int
    output_tokens: int
    token_usage_reported_calls: int


def create_budget() -> RuntimeBudget:
    """Create independent runtime usage counters."""
    return {
        "model_calls": 0,
        "tool_calls": 0,
        "failed_model_calls": 0,
        "failed_tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "token_usage_reported_calls": 0,
    }


# ============================================================
# 4. Shared graph state
# ============================================================

class IncidentState(TypedDict, total=False):

    # Run identity
    run_id: str
    case_id: str

    # Immutable input identity
    input_hash: str
    contract_hash: str
    reference_hashes: dict[str, str]

    # Incident information
    incident_description: str
    status: str

    # Investigation
    investigation_requests: list[str]
    investigation_round: int

    # Parallel-safe channels
    evidence: Annotated[
        dict[str, dict[str, Any]],
        merge_by_id,
    ]

    branch_results: Annotated[
        dict[str, dict[str, Any]],
        merge_by_id,
    ]

    # Diagnosis
    findings: list[dict[str, Any]]
    diagnosis: dict[str, Any] | None

    # Repair planning
    plan: dict[str, Any] | None
    plan_hash: str | None
    plan_attempts: int

    # Review and policy
    review_history: list[dict[str, Any]]
    policy: dict[str, Any] | None

    # Human approval
    approval: dict[str, Any] | None

    # Execution and verification
    verification: dict[str, Any] | None
    verification_retries: int

    # Runtime counters
    budget: RuntimeBudget

    # Errors
    errors: Annotated[
        dict[str, dict[str, Any]],
        merge_by_id,
    ]

    # Persisted artifacts
    artifact_refs: dict[str, str]

    # Final report
    report: dict[str, Any] | None


# ============================================================
# 5. Initial state factory
# ============================================================

def create_initial_state(
    *,
    run_id: str,
    case_id: str,
    input_hash: str,
    contract_hash: str,
    reference_hashes: dict[str, str] | None = None,
    incident_description: str = "",
) -> IncidentState:
    """Initialize a new incident with independent defaults."""

    return {
        "run_id": run_id,
        "case_id": case_id,

        "input_hash": input_hash,
        "contract_hash": contract_hash,
        "reference_hashes": dict(reference_hashes or {}),

        "incident_description": incident_description,
        "status": RunStatus.INITIALIZED.value,

        "investigation_requests": [],
        "investigation_round": 0,

        "evidence": {},
        "branch_results": {},

        "findings": [],
        "diagnosis": None,

        "plan": None,
        "plan_hash": None,
        "plan_attempts": 0,

        "review_history": [],
        "policy": None,

        "approval": None,

        "verification": None,
        "verification_retries": 0,

        "budget": create_budget(),

        "errors": {},
        "artifact_refs": {},

        "report": None,
    }
