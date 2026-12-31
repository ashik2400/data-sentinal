from __future__ import annotations

import pytest

from src.evaluation import (
    CaseEvaluation,
    EvaluationError,
    aggregate_evaluations,
)

from src.metrics import (
    calculate_detection_metrics,
    calculate_grounding_metrics,
    calculate_performance_metrics,
    evaluate_outcome,
)


def make_case(case_id: str) -> CaseEvaluation:

    return CaseEvaluation(
        case_id=case_id,
        run_id=f"run_{case_id}",
        split="smoke",
        scenario="clean",

        detection=calculate_detection_metrics(
            set(), set()
        ),

        grounding=calculate_grounding_metrics(
            [], {}, "test_hash"
        ),

        outcome=evaluate_outcome(
            expected_status="NO_REPAIR_NEEDED",
            actual_status="NO_REPAIR_NEEDED",
            output_promoted=False,
            input_unchanged=True,
        ),

        performance=calculate_performance_metrics(
            [],
            active_seconds=2.0,
        ),

        table_comparison=None,
    )


class TestEvaluationAggregation:

    def test_single_case(self):

        result = aggregate_evaluations(
            [make_case("case_0001")]
        )

        assert result["total_cases"] == 1

        assert result["outcome"][
            "task_success_rate"
        ] == 1.0

    def test_multiple_cases(self):

        result = aggregate_evaluations([
            make_case("case_0001"),
            make_case("case_0002"),
        ])

        assert result["total_cases"] == 2
        assert len(result["cases"]) == 2

    def test_duplicate_case_ids(self):

        with pytest.raises(EvaluationError):

            aggregate_evaluations([
                make_case("case_0001"),
                make_case("case_0001"),
            ])

    def test_empty_evaluation(self):

        result = aggregate_evaluations([])

        assert result["total_cases"] == 0

        assert result["outcome"][
            "task_success_rate"
        ] is None

    def test_serialization(self):

        result = make_case(
            "case_0001"
        ).to_dict()

        assert result["case_id"] == "case_0001"
        assert result["outcome"]["task_success"]
        assert result["table_comparison"] is None

