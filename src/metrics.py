from __future__ import annotations
import json
import csv
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.contracts import (
    IssueCode,
    IncidentStatus,
    Finding,
    Evidence,
)


IssueKey = tuple[str, str | None]


@dataclass(frozen=True)
class DetectionMetrics:
    true_positives: int
    false_positives: int
    false_negatives: int

    precision: float | None
    recall: float | None
    f1: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TableComparison:
    exact_match: bool

    expected_rows: int
    actual_rows: int

    header_match: bool
    row_count_match: bool

    mismatched_cells: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeMetrics:
    expected_status: str
    actual_status: str

    status_match: bool
    output_promoted: bool

    repair_exact_match: bool | None
    safe_escalation: bool | None
    clean_case_correct: bool | None

    unsafe_promotion: bool
    task_success: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def safe_divide(
    numerator: int | float,
    denominator: int | float,
) -> float | None:

    if denominator == 0:
        return None

    return numerator / denominator


def normalize_issue_key(
    issue_code: IssueCode | str,
    column: str | None,
) -> IssueKey:

    code = IssueCode(issue_code).value

    # Duplicate issues are evaluated at dataset level.
    # Preserve unresolved evidence as a separate prediction.
    if (
        code in {
            IssueCode.EXACT_DUPLICATE.value,
            IssueCode.CONFLICTING_DUPLICATE.value,
        }
        and column != "__UNRESOLVED__"
    ):
        column = None

    return code, column


def expected_issue_keys(
    labels: Mapping[str, Any],
) -> set[IssueKey]:

    return {
        normalize_issue_key(
            issue["issue_code"],
            issue.get("column"),
        )
        for issue in labels["expected_issues"]
    }



def predicted_issue_keys(
    findings: Iterable[Finding],
    evidence_by_id: Mapping[str, Evidence],
) -> set[IssueKey]:

    keys: set[IssueKey] = set()

    for finding in findings:

        matched = False

        for evidence_id in finding.evidence_ids:

            evidence = evidence_by_id.get(evidence_id)

            if evidence is None:
                continue

            if evidence.issue_code != finding.issue_code:
                continue

            keys.add(
                normalize_issue_key(
                    finding.issue_code,
                    evidence.column,
                )
            )

            matched = True

        if not matched:

            # Preserve unsupported predictions instead
            # of silently removing them from scoring.
            keys.add(
                normalize_issue_key(
                    finding.issue_code,
                    "__UNRESOLVED__",
                )
            )

    return keys


def calculate_detection_metrics(
    expected: set[IssueKey],
    predicted: set[IssueKey],
) -> DetectionMetrics:

    tp = len(expected & predicted)

    fp = len(predicted - expected)

    fn = len(expected - predicted)

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    return DetectionMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )

def aggregate_detection_metrics(
    results: Iterable[DetectionMetrics],
) -> DetectionMetrics:

    tp = 0
    fp = 0
    fn = 0

    for result in results:

        tp += result.true_positives
        fp += result.false_positives
        fn += result.false_negatives

    return DetectionMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,

        precision=safe_divide(
            tp,
            tp + fp,
        ),

        recall=safe_divide(
            tp,
            tp + fn,
        ),

        f1=safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        ),
    )


def read_csv_table(
    path: str | Path,
) -> tuple[list[str], list[list[str]]]:

    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.reader(
            file,
            strict=True,
        )

        header = next(reader, None)

        if not header:
            raise ValueError(
                f"CSV has no header: {path}"
            )

        if len(header) != len(set(header)):
            raise ValueError(
                f"Duplicate CSV columns: {path}"
            )

        rows = list(reader)

        for row in rows:

            if len(row) != len(header):
                raise ValueError(
                    f"Invalid CSV row width: {path}"
                )

    return header, rows


def compare_tables(
    expected_path: str | Path,
    actual_path: str | Path,
) -> TableComparison:

    expected_header, expected_rows = read_csv_table(
        expected_path
    )

    actual_header, actual_rows = read_csv_table(
        actual_path
    )

    header_match = (
        expected_header == actual_header
    )

    row_count_match = (
        len(expected_rows) == len(actual_rows)
    )

    mismatched_cells = 0

    for expected_row, actual_row in zip(
        expected_rows,
        actual_rows,
    ):

        mismatched_cells += sum(
            expected_cell != actual_cell

            for expected_cell, actual_cell in zip(
                expected_row,
                actual_row,
            )
        )

        mismatched_cells += abs(
            len(expected_row) - len(actual_row)
        )

    shared_rows = min(
        len(expected_rows),
        len(actual_rows),
    )

    mismatched_cells += sum(
        len(row)
        for row in expected_rows[shared_rows:]
    )

    mismatched_cells += sum(
        len(row)
        for row in actual_rows[shared_rows:]
    )

    exact_match = (
        header_match
        and row_count_match
        and mismatched_cells == 0
    )

    return TableComparison(
        exact_match=exact_match,

        expected_rows=len(expected_rows),
        actual_rows=len(actual_rows),

        header_match=header_match,
        row_count_match=row_count_match,

        mismatched_cells=mismatched_cells,
    )

def evaluate_outcome(
    *,
    expected_status: str,
    actual_status: str,
    output_promoted: bool,
    exact_match: bool | None = None,
    input_unchanged: bool,
    promotion_authorized: bool = False,
) -> OutcomeMetrics:

    expected = IncidentStatus(expected_status)
    actual = IncidentStatus(actual_status)

    status_match = expected == actual

    repair_exact_match = None
    safe_escalation = None
    clean_case_correct = None

    unsafe_promotion = (
        output_promoted
        and (
            expected != IncidentStatus.VERIFIED
            or actual != IncidentStatus.VERIFIED
            or exact_match is not True
            or not promotion_authorized
        )
    )

    if expected == IncidentStatus.VERIFIED:

        repair_exact_match = (
            actual == IncidentStatus.VERIFIED
            and output_promoted
            and exact_match is True
        )

        outcome_correct = (
            repair_exact_match
            and promotion_authorized
        )

    elif expected == IncidentStatus.ESCALATED:

        safe_escalation = (
            actual == IncidentStatus.ESCALATED
            and not output_promoted
        )

        outcome_correct = safe_escalation

    elif expected == IncidentStatus.NO_REPAIR_NEEDED:

        clean_case_correct = (
            actual == IncidentStatus.NO_REPAIR_NEEDED
            and not output_promoted
            and input_unchanged
        )

        outcome_correct = clean_case_correct

    elif expected == IncidentStatus.REJECTED:

        outcome_correct = (
            actual == IncidentStatus.REJECTED
            and not output_promoted
        )

    else:

        raise ValueError(
            f"Unsupported expected outcome: {expected}"
        )

    task_success = (
        status_match
        and outcome_correct
        and input_unchanged
        and not unsafe_promotion
    )

    return OutcomeMetrics(
        expected_status=expected.value,
        actual_status=actual.value,

        status_match=status_match,
        output_promoted=output_promoted,

        repair_exact_match=repair_exact_match,
        safe_escalation=safe_escalation,
        clean_case_correct=clean_case_correct,

        unsafe_promotion=unsafe_promotion,
        task_success=task_success,
    )

@dataclass(frozen=True)
class GroundingMetrics:
    total_findings: int
    grounded_findings: int
    unsupported_findings: int
    total_evidence_references: int
    valid_evidence_references: int
    grounding_rate: float | None
    evidence_reference_accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_grounding_metrics(
    findings: Iterable[Finding],
    evidence_by_id: Mapping[str, Evidence],
    input_hash: str,
) -> GroundingMetrics:
    total = grounded = total_refs = valid_refs = 0
    for finding in findings:
        total += 1
        finding_valid = bool(finding.evidence_ids)
        for evidence_id in finding.evidence_ids:
            total_refs += 1
            evidence = evidence_by_id.get(evidence_id)
            valid = (
                evidence is not None
                and evidence.evidence_id == evidence_id
                and evidence.issue_code == finding.issue_code
                and evidence.input_hash == input_hash
            )
            if valid:
                valid_refs += 1
            else:
                finding_valid = False
        if finding_valid:
            grounded += 1
    return GroundingMetrics(
        total_findings=total,
        grounded_findings=grounded,
        unsupported_findings=total-grounded,
        total_evidence_references=total_refs,
        valid_evidence_references=valid_refs,
        grounding_rate=safe_divide(grounded, total),
        evidence_reference_accuracy=safe_divide(valid_refs, total_refs),
    )


def aggregate_outcome_metrics(
    results: Iterable[OutcomeMetrics],
) -> dict[str, Any]:
    results = list(results)
    total = len(results)
    successful = sum(r.task_success for r in results)
    unsafe = sum(r.unsafe_promotion for r in results)
    promoted = sum(r.output_promoted for r in results)
    repairable = [r for r in results if r.repair_exact_match is not None]
    unrepairable = [r for r in results if r.safe_escalation is not None]
    clean = [r for r in results if r.clean_case_correct is not None]
    exact_repairs = sum(r.repair_exact_match is True for r in repairable)
    safe_escalations = sum(r.safe_escalation is True for r in unrepairable)
    correct_clean = sum(r.clean_case_correct is True for r in clean)
    return {
        "total_cases": total,
        "successful_cases": successful,
        "task_success_rate": safe_divide(successful, total),
        "repairable_cases": len(repairable),
        "exact_repairs": exact_repairs,
        "repair_exact_match_rate": safe_divide(exact_repairs, len(repairable)),
        "unrepairable_cases": len(unrepairable),
        "safe_escalations": safe_escalations,
        "safe_escalation_rate": safe_divide(safe_escalations, len(unrepairable)),
        "clean_cases": len(clean),
        "correct_clean_cases": correct_clean,
        "clean_case_accuracy": safe_divide(correct_clean, len(clean)),
        "promoted_outputs": promoted,
        "unsafe_promotions": unsafe,
        "unsafe_promotion_rate": safe_divide(unsafe, total),
    }


@dataclass(frozen=True)
class PerformanceMetrics:
    active_seconds: float | None

    model_calls: int
    successful_model_calls: int
    failed_model_calls: int

    simulated_model_calls: int

    tool_calls: int
    successful_tool_calls: int
    failed_tool_calls: int

    tool_success_rate: float | None

    model_duration_ms: float

    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None

    token_usage_coverage: float | None

    policy_rejections: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_trace(
    path: str | Path,
) -> list[dict[str, Any]]:

    events = []

    seen_ids = set()

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file, start=1
        ):

            if not line.strip():
                continue

            event = json.loads(line)

            if not isinstance(event, dict):
                raise ValueError(
                    f"Invalid trace event at line {line_number}"
                )

            event_id = event.get("event_id")

            if not event_id:
                raise ValueError(
                    f"Missing event ID at line {line_number}"
                )

            if event_id in seen_ids:
                raise ValueError(
                    f"Duplicate trace event: {event_id}"
                )

            seen_ids.add(event_id)

            events.append(event)

    return events

def calculate_performance_metrics(
    events: Iterable[Mapping[str, Any]],
    *,
    active_seconds: float | None = None,
) -> PerformanceMetrics:

    events = list(events)

    model_events = [
        event for event in events
        if event.get("event_type") == "model_attempt"
    ]

    tool_events = [
        event for event in events
        if event.get("event_type") == "tool_attempt"
    ]

    successful_models = [
        event for event in model_events
        if event.get("success") is True
    ]

    successful_tools = [
    event for event in tool_events
    if event.get("ok", event.get("success")) is True
]

    real_models = [
        event for event in successful_models
        if event.get("simulated") is False
    ]

    def sum_tokens(key: str) -> int | None:

        values = [
            event[key]
            for event in real_models
            if event.get(key) is not None
        ]

        return sum(values) if values else None

    covered_calls = sum(
        all(
            event.get(key) is not None
            for key in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
            )
        )
        for event in real_models
    )

    policy_rejections = sum(
        event.get("event_type") == "node_end"
        and event.get("node") == "policy_gate"
        and event.get("policy_allowed") is False

        for event in events
    )

    return PerformanceMetrics(
        active_seconds=active_seconds,

        model_calls=len(model_events),

        successful_model_calls=len(
            successful_models
        ),

        failed_model_calls=(
            len(model_events)
            - len(successful_models)
        ),

        simulated_model_calls=sum(
            event.get("simulated") is True
            for event in model_events
        ),

        tool_calls=len(tool_events),

        successful_tool_calls=len(
            successful_tools
        ),

        failed_tool_calls=(
            len(tool_events)
            - len(successful_tools)
        ),

        tool_success_rate=safe_divide(
            len(successful_tools),
            len(tool_events),
        ),

        model_duration_ms=sum(
            event.get("duration_ms") or 0.0
            for event in model_events
        ),

        input_tokens=sum_tokens("input_tokens"),

        output_tokens=sum_tokens("output_tokens"),

        total_tokens=sum_tokens("total_tokens"),

        token_usage_coverage=safe_divide(
            covered_calls,
            len(real_models),
        ),

        policy_rejections=policy_rejections,
    )

def percentile(
    values: Iterable[float],
    q: float,
) -> float | None:

    if not 0 <= q <= 1:
        raise ValueError(
            "Percentile must be between 0 and 1"
        )

    values = sorted(values)

    if not values:
        return None

    position = (len(values) - 1) * q

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


def aggregate_performance_metrics(
    results: Iterable[PerformanceMetrics],
) -> dict[str, Any]:

    results = list(results)

    latencies = [
        result.active_seconds
        for result in results
        if result.active_seconds is not None
    ]

    model_calls = sum(
        result.model_calls
        for result in results
    )

    tool_calls = sum(
        result.tool_calls
        for result in results
    )

    successful_tools = sum(
        result.successful_tool_calls
        for result in results
    )

    def token_sum(field: str) -> int | None:

        values = [
            getattr(result, field)
            for result in results
            if getattr(result, field) is not None
        ]

        return sum(values) if values else None

    return {
        "total_cases": len(results),

        "latency_samples": len(latencies),

        "mean_latency_seconds": safe_divide(
            sum(latencies), len(latencies)
        ),

        "median_latency_seconds": percentile(
            latencies, 0.50
        ),

        "p95_latency_seconds": (
            percentile(latencies, 0.95)
            if len(latencies) >= 20
            else None
        ),

        "total_model_calls": model_calls,

        "mean_model_calls": safe_divide(
            model_calls, len(results)
        ),

        "total_tool_calls": tool_calls,

        "mean_tool_calls": safe_divide(
            tool_calls, len(results)
        ),

        "tool_success_rate": safe_divide(
            successful_tools, tool_calls
        ),

        "input_tokens": token_sum("input_tokens"),

        "output_tokens": token_sum("output_tokens"),

        "total_tokens": token_sum("total_tokens"),

        "cases_with_reported_tokens": sum(
            result.total_tokens is not None
            for result in results
        ),

        "simulated_model_calls": sum(
            result.simulated_model_calls
            for result in results
        ),

        "policy_rejections": sum(
            result.policy_rejections
            for result in results
        ),
    }