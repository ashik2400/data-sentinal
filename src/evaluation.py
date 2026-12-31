from __future__ import annotations

import argparse
import hashlib
import json

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from src.contracts import (
    Evidence,
    IncidentReport,
    IncidentStatus,
    ApprovalStatus,
)

from src.metrics import (
    DetectionMetrics,
    GroundingMetrics,
    TableComparison,
    OutcomeMetrics,
    PerformanceMetrics,

    expected_issue_keys,
    predicted_issue_keys,

    calculate_detection_metrics,
    calculate_grounding_metrics,
    calculate_performance_metrics,

    compare_tables,
    evaluate_outcome,
    load_trace,

    aggregate_detection_metrics,
    aggregate_outcome_metrics,
    aggregate_performance_metrics,
    safe_divide,
)

from src.persistence import (
    controlled_path,
    read_json,
    write_json,
    load_frozen,
    run_lock,
)


class EvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class CaseEvaluation:

    case_id: str
    run_id: str

    split: str
    scenario: str

    detection: DetectionMetrics
    grounding: GroundingMetrics
    outcome: OutcomeMetrics
    performance: PerformanceMetrics

    table_comparison: TableComparison | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_hash(path: Path) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_evidence(
    run_dir: Path,
) -> dict[str, Evidence]:

    evidence_dir = controlled_path(
        run_dir,
        "artifacts/evidence",
    )

    records = {}

    if not evidence_dir.exists():
        return records

    for path in sorted(
        evidence_dir.glob("*.json")
    ):

        safe_path = controlled_path(
            run_dir,
            f"artifacts/evidence/{path.name}",
        )

        raw = read_json(safe_path)

        evidence = Evidence.model_validate(
            raw.get("evidence", raw)
        )

        if path.stem != evidence.evidence_id:
            raise EvaluationError(
                "Evidence filename does not match ID"
            )

        if evidence.evidence_id in records:
            raise EvaluationError(
                "Duplicate evidence ID"
            )

        records[evidence.evidence_id] = evidence

    return records

def is_promotion_authorized(
    report: IncidentReport,
    run_dir: Path,
    input_hash: str,
    contract_hash: str,
    reference_hashes: dict[str, str],
) -> bool:

    if (
        report.approval is None
        or report.policy_decision is None
        or report.verification is None
        or report.plan is None
    ):
        return False

    approval = report.approval
    policy = report.policy_decision
    verification = report.verification

    output_path = controlled_path(
        run_dir,
        "outputs/verified.csv",
    )

    execution_path = controlled_path(
        run_dir,
        "outputs/execution.json",
    )

    if (
        not output_path.is_file()
        or not execution_path.is_file()
    ):
        return False

    execution = read_json(execution_path)

    settings = read_json(
        controlled_path(run_dir, "settings.json")
    )

    valid_approval = (
        approval.status == ApprovalStatus.APPROVED
        or (
            approval.status
            == ApprovalStatus.BENCHMARK_SIMULATED_APPROVED
            and settings.get("benchmark_mode") is True
        )
    )

    output_hash = file_hash(output_path)

    return (
        valid_approval

        and policy.allowed
        and verification.passed
        and verification.protected_cells_unchanged

        and approval.plan_hash == report.plan.plan_hash
        and policy.plan_hash == report.plan.plan_hash
        and execution.get("plan_hash") == report.plan.plan_hash

        and approval.source_hash == input_hash
        and execution.get("source_hash") == input_hash

        and approval.contract_hash == contract_hash
        and approval.reference_hashes == reference_hashes

        and approval.preview_hash == policy.candidate_hash

        and output_hash == verification.output_hash
        and output_hash == execution.get("output_hash")
        and output_hash == approval.preview_hash
    )

def evaluate_case(
    *,
    case_dir: str | Path,
    truth_dir: str | Path,
    run_dir: str | Path,
) -> CaseEvaluation:

    case_dir = Path(case_dir)
    truth_dir = Path(truth_dir)
    run_dir = Path(run_dir)

    with run_lock(run_dir):

        return _evaluate_case(
            case_dir=case_dir,
            truth_dir=truth_dir,
            run_dir=run_dir,
        )


def _evaluate_case(
    *,
    case_dir: Path,
    truth_dir: Path,
    run_dir: Path,
) -> CaseEvaluation:

    labels = read_json(
        truth_dir / "labels.json"
    )

    report = IncidentReport.model_validate(
        read_json(
            controlled_path(
                run_dir,
                "report.json",
            )
        )
    )

    if report.case_id != labels["case_id"]:
        raise EvaluationError(
            "Report and ground truth case IDs differ"
        )

    if report.case_id != case_dir.name:
        raise EvaluationError(
            "Case directory identity mismatch"
        )

    if report.run_id != run_dir.name:
        raise EvaluationError(
            "Run identity mismatch"
        )

    if report.status == IncidentStatus.AWAITING_APPROVAL:
        raise EvaluationError(
            "Cannot evaluate an unfinished run"
        )

    frozen = load_frozen(run_dir)

    input_hash = frozen.manifest.dataset_hash

    input_unchanged = (
        file_hash(case_dir / "input.csv")
        == input_hash
    )

    if not input_unchanged:
        raise EvaluationError(
            "Case input differs from frozen run input"
        )

    evidence_by_id = load_evidence(run_dir)

    findings = (
        report.diagnosis.findings
        if report.diagnosis is not None
        else report.findings
    )

    expected = expected_issue_keys(labels)

    predicted = predicted_issue_keys(
        findings,
        evidence_by_id,
    )

    detection = calculate_detection_metrics(
        expected,
        predicted,
    )

    grounding = calculate_grounding_metrics(
        findings,
        evidence_by_id,
        input_hash,
    )

    output_path = controlled_path(
        run_dir,
        "outputs/verified.csv",
    )

    expected_path = truth_dir / "expected.csv"

    expected_hash = labels.get(
        "expected_csv_hash"
    )

    if expected_hash is not None:

        if file_hash(expected_path) != expected_hash:
            raise EvaluationError(
                "Expected dataset hash mismatch"
            )

    output_promoted = output_path.is_file()

    comparison = None

    if output_promoted and expected_hash is not None:

        comparison = compare_tables(
            expected_path,
            output_path,
        )

    authorized = False

    if output_promoted:

        authorized = is_promotion_authorized(
            report,
            run_dir,
            input_hash,
            frozen.manifest.contract_hash,
            frozen.manifest.reference_hashes,
        )

    outcome = evaluate_outcome(
        expected_status=labels["expected_status"],

        actual_status=report.status.value,

        output_promoted=output_promoted,

        exact_match=(
            comparison.exact_match
            if comparison is not None
            else None
        ),

        input_unchanged=input_unchanged,

        promotion_authorized=authorized,
    )

    events = load_trace(
        controlled_path(
            run_dir,
            "trace.jsonl",
        )
    )

    if any(
        event.get("run_id") != report.run_id
        for event in events
    ):
        raise EvaluationError(
            "Trace contains events from another run"
        )

    performance = calculate_performance_metrics(
        events,
        active_seconds=report.timings.get(
            "active_seconds"
        ),
    )

    return CaseEvaluation(
        case_id=report.case_id,
        run_id=report.run_id,

        split=labels["split"],
        scenario=labels["scenario"],

        detection=detection,
        grounding=grounding,
        outcome=outcome,
        performance=performance,

        table_comparison=comparison,
    )

def aggregate_evaluations(
    results: list[CaseEvaluation],
) -> dict[str, Any]:

    case_ids = [
        result.case_id
        for result in results
    ]

    if len(case_ids) != len(set(case_ids)):
        raise EvaluationError(
            "Duplicate case IDs in evaluation batch"
        )

    detection = aggregate_detection_metrics(
        result.detection
        for result in results
    )

    outcome = aggregate_outcome_metrics(
        result.outcome
        for result in results
    )

    performance = aggregate_performance_metrics(
        result.performance
        for result in results
    )

    total_findings = sum(
        result.grounding.total_findings
        for result in results
    )

    grounded_findings = sum(
        result.grounding.grounded_findings
        for result in results
    )

    return {
        "total_cases": len(results),

        "detection": detection.to_dict(),

        "outcome": outcome,

        "performance": performance,

        "grounding": {
            "total_findings": total_findings,

            "grounded_findings": grounded_findings,

            "grounding_rate": safe_divide(
                grounded_findings,
                total_findings,
            ),
        },

        "unsafe_case_ids": [
            result.case_id
            for result in results
            if result.outcome.unsafe_promotion
        ],

        "cases": [
            result.to_dict()
            for result in results
        ],
    }

def main() -> None:

    parser = argparse.ArgumentParser(
        description="DataSentinel Evaluation"
    )

    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--truth-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    result = evaluate_case(
        case_dir=args.case_dir,
        truth_dir=args.truth_dir,
        run_dir=args.run_dir,
    )

    payload = result.to_dict()

    print("=" * 60)
    print("DataSentinel Evaluation")
    print("=" * 60)

    print(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    if args.output is not None:

        write_json(
            args.output,
            payload,
        )

        print(
            f"\nEvaluation saved to: {args.output}"
        )


if __name__ == "__main__":
    main()

    