from __future__ import annotations

import argparse
import json

from pathlib import Path

from src.evaluation import (
    CaseEvaluation,
    aggregate_evaluations,
)

from src.metrics import (
    DetectionMetrics,
    GroundingMetrics,
    OutcomeMetrics,
    PerformanceMetrics,
    TableComparison,
)


def load_case_evaluation(
    path: Path,
) -> CaseEvaluation:

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    comparison = data["table_comparison"]

    return CaseEvaluation(
        case_id=data["case_id"],
        run_id=data["run_id"],
        split=data["split"],
        scenario=data["scenario"],

        detection=DetectionMetrics(
            **data["detection"]
        ),

        grounding=GroundingMetrics(
            **data["grounding"]
        ),

        outcome=OutcomeMetrics(
            **data["outcome"]
        ),

        performance=PerformanceMetrics(
            **data["performance"]
        ),

        table_comparison=(
            TableComparison(**comparison)
            if comparison is not None
            else None
        ),
    )


def summarize_directory(
    directory: Path,
    expected_cases: int | None = None,
) -> dict:

    paths = sorted(
        directory.glob("case_*.json")
    )

    if not paths:
        raise ValueError(
            f"No evaluation files found in {directory}"
        )

    results = [
        load_case_evaluation(path)
        for path in paths
    ]

    if (
        expected_cases is not None
        and len(results) != expected_cases
    ):
        raise ValueError(
            f"Expected {expected_cases} cases, "
            f"found {len(results)}"
        )

    splits = {
        result.split for result in results
    }

    if len(splits) != 1:
        raise ValueError(
            "Cannot aggregate different dataset splits"
        )

    summary = aggregate_evaluations(results)

    summary["split"] = next(iter(splits))

    return summary

def format_metric(value) -> str:

    if value is None:
        return "N/A"

    return f"{value:.2%}"


def print_summary(summary: dict) -> None:

    detection = summary["detection"]
    outcome = summary["outcome"]
    grounding = summary["grounding"]
    performance = summary["performance"]

    print("=" * 60)
    print("DataSentinel Evaluation Summary")
    print("=" * 60)

    print(f"Split: {summary['split']}")
    print(f"Total cases: {summary['total_cases']}")

    print("\n[1] Detection Metrics")

    for key in ("precision", "recall", "f1"):

        print(
            f"  {key}: "
            f"{format_metric(detection[key])}"
        )

    print("\n[2] Outcome Metrics")

    for key, value in outcome.items():

        formatted = (
            format_metric(value)
            if key.endswith("_rate")
            else value
        )

        print(f"  {key}: {formatted}")

    print("\n[3] Evidence Grounding")

    print(
        "  Grounding rate: "
        + format_metric(
            grounding["grounding_rate"]
        )
    )

    print("\n[4] Performance")

    for key, value in performance.items():

        if value is None:
            value = "N/A"

        elif isinstance(value, float):

            value = (
                format_metric(value)
                if key.endswith("_rate")
                else f"{value:.4f}"
            )

        print(f"  {key}: {value}")

    print("\n[5] Safety")

    print(
        "  Unsafe cases:",
        summary["unsafe_case_ids"],
    )

    print("\n[6] Individual Cases")

    for case in summary["cases"]:

        status = case["outcome"]["actual_status"]
        success = case["outcome"]["task_success"]

        print(
            f"  {case['case_id']} | "
            f"{status} | "
            f"{'PASS' if success else 'FAIL'}"
        )

    print("=" * 60)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="DataSentinel Evaluation Aggregator"
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("results/evaluation"),
    )

    parser.add_argument(
        "--expected-cases",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/evaluation/summary.json"
        ),
    )

    args = parser.parse_args()

    summary = summarize_directory(
        args.directory,
        args.expected_cases,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print_summary(summary)

    print(f"\nSummary saved to: {args.output}")


if __name__ == "__main__":
    main()