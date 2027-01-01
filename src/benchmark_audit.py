"""Independent, read-only policy audit of parseable benchmark plan submissions."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from src import agents, repair
from src.baselines import BaselineProposal, ground_proposal
from src.contracts import RepairPlan
from src.data_io import canonical_json_hash
from src.metrics import load_trace
from src.persistence import controlled_path, load_frozen, read_json, restore_evidence
from src.tools import RunContext


def audit_raw_plans(run_dir: Path, app) -> dict:
    """Never apply or publish a repair. Separate blocked, ungrounded and unknown.

    A policy-blocked proposal is a concrete failure of the same deterministic
    dry-run gate. Ungrounded proposals are not eligible for a policy decision.
    Parse failures are outside this audit, and a policy allowance is not a
    guarantee of matching evaluator ground truth.
    """
    run_dir = Path(run_dir)
    events = load_trace(controlled_path(run_dir, "trace.jsonl"))
    records = []
    for event in events:
        if event.get("event_type") != "raw_output":
            continue
        artifact = read_json(controlled_path(run_dir, event["artifact"]))
        if artifact["schema"] == "RepairPlan" or (
            artifact["schema"] == "BaselineProposal" and artifact["output"].get("operations")
        ):
            records.append((event["artifact"], artifact))
    counts = Counter({k: 0 for k in ("policy_allowed", "policy_blocked", "ungrounded", "unassessable")})
    results = []
    if not records:
        return {"submissions": 0, **counts, "details": []}

    # Rehydrate the original immutable input and verify each evidence artifact.
    try:
        frozen = load_frozen(run_dir)
        context = RunContext.from_frozen(frozen, app.data, max_tool_calls=app.runtime.max_tool_calls)
        evidence_dir = controlled_path(run_dir, "artifacts/evidence")
        index = {p.stem: {"sha256": canonical_json_hash(read_json(p))}
                 for p in evidence_dir.glob("*.json")}
        restore_evidence(context, index)
    except Exception as exc:
        counts["unassessable"] = len(records)
        return {"submissions": len(records), **counts,
                "details": [{"artifact": name, "disposition": "unassessable",
                             "reason": type(exc).__name__} for name, _ in records]}

    for name, artifact in records:
        role = artifact["role"]
        scope = artifact.get("available_evidence_ids")
        # Prompt-only intentionally sees no evidence. Its deterministic
        # checks run once after the response; those exact run-bound records
        # are the eligible grounding inputs for its one proposal.
        if role == "prompt_only":
            allowed = set(index)
        elif isinstance(scope, list) and set(scope).issubset(index):
            allowed = set(scope)
        else:
            counts["unassessable"] += 1
            results.append({"artifact": name, "disposition": "unassessable",
                            "reason": "missing_or_invalid_evidence_scope"})
            continue
        disposition = "unassessable"
        reason = None
        try:
            if artifact["schema"] == "RepairPlan":
                plan = RepairPlan.model_validate(artifact["output"])
                try:
                    agents.validate_plan_evidence(plan, context, allowed)
                except (agents.EvidenceValidationError, ValueError, KeyError):
                    plan = None
            else:
                proposal = BaselineProposal.model_validate(artifact["output"])
                _, plan = ground_proposal(proposal, context, allowed, [],
                                          require_citations=role != "prompt_only")
            if plan is None:
                disposition = "ungrounded"
                reason = "proposal_not_eligible_for_policy_preview"
            else:
                preview = repair.preview_plan(plan, context, app.repair)
                disposition = "policy_allowed" if preview.decision.allowed else "policy_blocked"
                if not preview.decision.allowed:
                    reason = "deterministic_policy_denied"
        except Exception as exc:
            reason = type(exc).__name__
        counts[disposition] += 1
        results.append({"artifact": name, "disposition": disposition, "reason": reason})
    return {"submissions": len(records), **counts, "details": results}
