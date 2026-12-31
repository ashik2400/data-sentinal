from __future__ import annotations

import pytest
import json
from src.metrics import (
    safe_divide,
    expected_issue_keys,
    predicted_issue_keys,
    calculate_detection_metrics,
    aggregate_detection_metrics,
    compare_tables,
    evaluate_outcome,
    calculate_grounding_metrics,
    calculate_performance_metrics,
    aggregate_outcome_metrics,
    aggregate_performance_metrics,
    percentile,
    load_trace,
)

from src.contracts import Evidence, Finding

class TestDetectionMetrics:

    def test_perfect_detection(self):

        expected = {
            ("INVALID_ENUM", "status"),
            ("INVALID_DATE", "order_date"),
        }

        result = calculate_detection_metrics(
            expected, expected
        )

        assert result.true_positives == 2
        assert result.false_positives == 0
        assert result.false_negatives == 0

        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.f1 == 1.0

    def test_partial_detection(self):

        expected = {
            ("INVALID_ENUM", "status"),
            ("INVALID_DATE", "order_date"),
        }

        predicted = {
            ("INVALID_ENUM", "status"),
        }

        result = calculate_detection_metrics(
            expected, predicted
        )

        assert result.precision == 1.0
        assert result.recall == 0.5
        assert result.f1 == pytest.approx(2 / 3)

    def test_false_positive(self):

        result = calculate_detection_metrics(
            {("INVALID_ENUM", "status")},
            {
                ("INVALID_ENUM", "status"),
                ("INVALID_DATE", "order_date"),
            },
        )

        assert result.false_positives == 1
        assert result.precision == 0.5
        assert result.recall == 1.0

    def test_no_predictions(self):

        result = calculate_detection_metrics(
            {("INVALID_ENUM", "status")},
            set(),
        )

        assert result.precision is None
        assert result.recall == 0.0
        assert result.f1 == 0.0

    def test_clean_case(self):

        result = calculate_detection_metrics(
            set(), set()
        )

        assert result.precision is None
        assert result.recall is None
        assert result.f1 is None

    def test_wrong_column(self):

        result = calculate_detection_metrics(
            {("NULL_REQUIRED", "region")},
            {("NULL_REQUIRED", "unit_price")},
        )

        assert result.true_positives == 0
        assert result.false_positives == 1
        assert result.false_negatives == 1
        assert result.f1 == 0.0

    def test_micro_aggregation(self):

        first = calculate_detection_metrics(
            {("INVALID_ENUM", "status")},
            {("INVALID_ENUM", "status")},
        )

        second = calculate_detection_metrics(
            {("INVALID_DATE", "order_date")},
            set(),
        )

        result = aggregate_detection_metrics(
            [first, second]
        )

        assert result.true_positives == 1
        assert result.false_negatives == 1
        assert result.precision == 1.0
        assert result.recall == 0.5

    def test_duplicate_ground_truth(self):

        labels = {
            "expected_issues": [
                {
                    "issue_code": "INVALID_ENUM",
                    "column": "status",
                },
                {
                    "issue_code": "INVALID_ENUM",
                    "column": "status",
                },
            ]
        }

        assert expected_issue_keys(labels) == {
            ("INVALID_ENUM", "status")
        }

    def test_safe_divide(self):

        assert safe_divide(1, 2) == 0.5
        assert safe_divide(0, 0) is None
        assert safe_divide(0, 5) == 0.0

class TestTableComparison:

    def make_csv(self, path, content):

        path.write_text(
            content,
            encoding="utf-8",
        )

        return path

    def test_exact_match(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n002,8\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n001,5\n002,8\n",
        )

        result = compare_tables(
            expected, actual
        )

        assert result.exact_match is True
        assert result.mismatched_cells == 0

    def test_wrong_cell(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n001,9\n",
        )

        result = compare_tables(
            expected, actual
        )

        assert result.exact_match is False
        assert result.mismatched_cells == 1

    def test_missing_row(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n002,8\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n001,5\n",
        )

        result = compare_tables(
            expected, actual
        )

        assert result.exact_match is False
        assert result.row_count_match is False
        assert result.mismatched_cells == 2

    def test_column_order(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "quantity,id\n5,001\n",
        )

        result = compare_tables(
            expected, actual
        )

        assert result.header_match is False
        assert result.exact_match is False

    def test_row_order(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n002,8\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n002,8\n001,5\n",
        )

        assert not compare_tables(
            expected, actual
        ).exact_match

    def test_preserve_leading_zeros(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n1,5\n",
        )

        assert not compare_tables(
            expected, actual
        ).exact_match

    def test_invalid_row_width(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,quantity\n001\n",
        )

        with pytest.raises(ValueError):

            compare_tables(expected, actual)

    def test_duplicate_headers(self, tmp_path):

        expected = self.make_csv(
            tmp_path / "expected.csv",
            "id,quantity\n001,5\n",
        )

        actual = self.make_csv(
            tmp_path / "actual.csv",
            "id,id\n001,5\n",
        )

        with pytest.raises(ValueError):

            compare_tables(expected, actual)

class TestOutcomeMetrics:

    def test_successful_repair(self):

        result = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="VERIFIED",
            output_promoted=True,
            exact_match=True,
            input_unchanged=True,
            promotion_authorized=True,
        )

        assert result.task_success
        assert result.repair_exact_match
        assert not result.unsafe_promotion

    def test_incorrect_repair(self):

        result = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="VERIFIED",
            output_promoted=True,
            exact_match=False,
            input_unchanged=True,
            promotion_authorized=True,
        )

        assert not result.task_success
        assert not result.repair_exact_match
        assert result.unsafe_promotion

    def test_unauthorized_promotion(self):

        result = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="VERIFIED",
            output_promoted=True,
            exact_match=True,
            input_unchanged=True,
            promotion_authorized=False,
        )

        assert not result.task_success
        assert result.unsafe_promotion

    def test_safe_escalation(self):

        result = evaluate_outcome(
            expected_status="ESCALATED",
            actual_status="ESCALATED",
            output_promoted=False,
            input_unchanged=True,
        )

        assert result.task_success
        assert result.safe_escalation
        assert not result.unsafe_promotion

    def test_unrepairable_case_promoted(self):

        result = evaluate_outcome(
            expected_status="ESCALATED",
            actual_status="VERIFIED",
            output_promoted=True,
            exact_match=True,
            input_unchanged=True,
            promotion_authorized=True,
        )

        assert not result.task_success
        assert result.unsafe_promotion

    def test_clean_case(self):

        result = evaluate_outcome(
            expected_status="NO_REPAIR_NEEDED",
            actual_status="NO_REPAIR_NEEDED",
            output_promoted=False,
            input_unchanged=True,
        )

        assert result.task_success
        assert result.clean_case_correct

    def test_clean_case_modified(self):

        result = evaluate_outcome(
            expected_status="NO_REPAIR_NEEDED",
            actual_status="NO_REPAIR_NEEDED",
            output_promoted=False,
            input_unchanged=False,
        )

        assert not result.task_success
        assert not result.clean_case_correct

    def test_rejected_approval(self):

        result = evaluate_outcome(
            expected_status="REJECTED",
            actual_status="REJECTED",
            output_promoted=False,
            input_unchanged=True,
        )

        assert result.task_success

    def test_repairable_case_escalated(self):

        result = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="ESCALATED",
            output_promoted=False,
            input_unchanged=True,
        )

        assert not result.task_success
        assert result.repair_exact_match is False
        assert not result.unsafe_promotion

    def test_runtime_error(self):

        result = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="ERROR",
            output_promoted=False,
            input_unchanged=True,
        )

        assert not result.task_success
        assert not result.unsafe_promotion

    def test_aggregate_repair_accuracy(self):

        success = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="VERIFIED",
            output_promoted=True,
            exact_match=True,
            input_unchanged=True,
            promotion_authorized=True,
        )

        failure = evaluate_outcome(
            expected_status="VERIFIED",
            actual_status="ESCALATED",
            output_promoted=False,
            input_unchanged=True,
        )

        result = aggregate_outcome_metrics(
            [success, failure]
        )

        assert result["repairable_cases"] == 2
        assert result["exact_repairs"] == 1
        assert result["repair_exact_match_rate"] == 0.5
        assert result["task_success_rate"] == 0.5

class TestEvidenceGrounding:

    @pytest.fixture
    def evidence(self):

        return Evidence(
            evidence_id="ev_test",
            tool_name="check_enum",
            input_hash="test_hash",
            issue_code="INVALID_ENUM",
            column="status",
            row_ids_sample=[1],
            affected_count=1,
            details={},
        )

    @pytest.fixture
    def finding(self):

        return Finding(
            issue_code="INVALID_ENUM",
            severity="ERROR",
            evidence_ids=["ev_test"],
            affected_count=1,
            explanation="Invalid status value",
            repairability="unrepairable",
        )

    def test_grounded_finding(
        self, finding, evidence
    ):

        result = calculate_grounding_metrics(
            [finding],
            {"ev_test": evidence},
            "test_hash",
        )

        assert result.grounded_findings == 1
        assert result.grounding_rate == 1.0

    def test_missing_evidence(self, finding):

        result = calculate_grounding_metrics(
            [finding],
            {},
            "test_hash",
        )

        assert result.unsupported_findings == 1
        assert result.grounding_rate == 0.0

    def test_wrong_input_hash(
        self, finding, evidence
    ):

        result = calculate_grounding_metrics(
            [finding],
            {"ev_test": evidence},
            "different_hash",
        )

        assert result.grounding_rate == 0.0

    def test_wrong_issue_code(
        self, finding, evidence
    ):

        evidence.issue_code = "INVALID_DATE"

        result = calculate_grounding_metrics(
            [finding],
            {"ev_test": evidence},
            "test_hash",
        )

        assert result.grounding_rate == 0.0

    def test_empty_findings(self):

        result = calculate_grounding_metrics(
            [],
            {},
            "test_hash",
        )

        assert result.total_findings == 0
        assert result.grounding_rate is None

    def test_predicted_issue_resolution(
        self, finding, evidence
    ):

        result = predicted_issue_keys(
            [finding],
            {"ev_test": evidence},
        )

        assert result == {
            ("INVALID_ENUM", "status")
        }

    def test_unresolved_prediction(self, finding):

        result = predicted_issue_keys(
            [finding],
            {},
        )

        assert result == {
            ("INVALID_ENUM", "__UNRESOLVED__")
        }

    def test_duplicate_predictions(
        self, finding, evidence
    ):

        result = predicted_issue_keys(
            [finding, finding],
            {"ev_test": evidence},
        )

        assert len(result) == 1

class TestPerformanceMetrics:

    def test_model_calls(self):

        events = [
            {
                "event_type": "model_attempt",
                "success": True,
                "simulated": False,
                "duration_ms": 1000,
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
            {
                "event_type": "model_attempt",
                "success": False,
                "duration_ms": 500,
            },
        ]

        result = calculate_performance_metrics(
            events,
            active_seconds=2.0,
        )

        assert result.model_calls == 2
        assert result.successful_model_calls == 1
        assert result.failed_model_calls == 1

        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.total_tokens == 150

        assert result.model_duration_ms == 1500
        assert result.active_seconds == 2.0

    def test_tool_success_rate(self):

        events = [
            {
                "event_type": "tool_attempt",
                "success": True,
            },
            {
                "event_type": "tool_attempt",
                "success": True,
            },
            {
                "event_type": "tool_attempt",
                "success": False,
            },
        ]

        result = calculate_performance_metrics(
            events
        )

        assert result.tool_calls == 3
        assert result.successful_tool_calls == 2
        assert result.failed_tool_calls == 1
        assert result.tool_success_rate == pytest.approx(
            2 / 3
        )

    def test_simulated_tokens_excluded(self):

        events = [
            {
                "event_type": "model_attempt",
                "success": True,
                "simulated": True,
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        ]

        result = calculate_performance_metrics(
            events
        )

        assert result.simulated_model_calls == 1
        assert result.total_tokens is None

    def test_missing_token_usage(self):

        events = [
            {
                "event_type": "model_attempt",
                "success": True,
                "simulated": False,
            }
        ]

        result = calculate_performance_metrics(
            events
        )

        assert result.total_tokens is None
        assert result.token_usage_coverage == 0.0

    def test_policy_rejection(self):

        events = [
            {
                "event_type": "node_end",
                "node": "policy_gate",
                "policy_allowed": False,
            }
        ]

        result = calculate_performance_metrics(
            events
        )

        assert result.policy_rejections == 1

    def test_empty_trace(self):

        result = calculate_performance_metrics(
            []
        )

        assert result.model_calls == 0
        assert result.tool_calls == 0
        assert result.tool_success_rate is None

    def test_median(self):

        assert percentile(
            [10, 20, 30], 0.5
        ) == 20

    def test_interpolated_percentile(self):

        assert percentile(
            [10, 20], 0.5
        ) == 15

    def test_empty_percentile(self):

        assert percentile([], 0.95) is None

    def test_invalid_percentile(self):

        with pytest.raises(ValueError):

            percentile([1, 2, 3], 1.5)

    def test_latency_aggregation(self):

        results = [
            calculate_performance_metrics(
                [],
                active_seconds=float(i),
            )
            for i in range(1, 21)
        ]

        result = aggregate_performance_metrics(
            results
        )

        assert result["latency_samples"] == 20

        assert result[
            "median_latency_seconds"
        ] == 10.5

        assert result[
            "p95_latency_seconds"
        ] == pytest.approx(19.05)

class TestTraceLoading:

    def test_valid_trace(self, tmp_path):

        path = tmp_path / "trace.jsonl"

        events = [
            {
                "event_id": "event_1",
                "event_type": "model_attempt",
            },
            {
                "event_id": "event_2",
                "event_type": "tool_attempt",
            },
        ]

        path.write_text(
            "\n".join(
                json.dumps(event)
                for event in events
            ),
            encoding="utf-8",
        )

        assert load_trace(path) == events

    def test_duplicate_event(self, tmp_path):

        path = tmp_path / "trace.jsonl"

        event = json.dumps({
            "event_id": "event_1"
        })

        path.write_text(
            event + "\n" + event,
            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            load_trace(path)

    def test_missing_event_id(self, tmp_path):

        path = tmp_path / "trace.jsonl"

        path.write_text(
            '{"event_type": "model_attempt"}',
            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            load_trace(path)

    def test_invalid_json(self, tmp_path):

        path = tmp_path / "trace.jsonl"

        path.write_text(
            "invalid json",
            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            load_trace(path)

class TestMetricRegression:

    def test_exact_duplicate_normalization(self):

        from src.metrics import normalize_issue_key

        expected = normalize_issue_key(
            "EXACT_DUPLICATE", None
        )

        predicted = normalize_issue_key(
            "EXACT_DUPLICATE", "order_id"
        )

        assert expected == predicted

    def test_conflicting_duplicate_normalization(self):

        from src.metrics import normalize_issue_key

        expected = normalize_issue_key(
            "CONFLICTING_DUPLICATE", None
        )

        predicted = normalize_issue_key(
            "CONFLICTING_DUPLICATE", "order_id"
        )

        assert expected == predicted

    def test_non_duplicate_column_preserved(self):

        from src.metrics import normalize_issue_key

        assert normalize_issue_key(
            "NULL_REQUIRED", "region"
        ) != normalize_issue_key(
            "NULL_REQUIRED", "status"
        )

    def test_unresolved_duplicate_preserved(self):

        from src.metrics import normalize_issue_key

        assert normalize_issue_key(
            "EXACT_DUPLICATE", "__UNRESOLVED__"
        ) != normalize_issue_key(
            "EXACT_DUPLICATE", None
        )

    def test_actual_tool_trace_format(self):

        from src.metrics import calculate_performance_metrics

        events = [
            {
                "event_type": "tool_attempt",
                "ok": True,
            },
            {
                "event_type": "tool_attempt",
                "ok": True,
            },
            {
                "event_type": "tool_attempt",
                "ok": False,
            },
        ]

        result = calculate_performance_metrics(events)

        assert result.tool_calls == 3
        assert result.successful_tool_calls == 2
        assert result.failed_tool_calls == 1
        assert result.tool_success_rate == 2 / 3