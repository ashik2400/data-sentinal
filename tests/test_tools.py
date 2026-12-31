"""Agent tool boundary and evidence integrity tests; no network or LLM."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import DataConfig
from src.contracts import DatasetContract, IssueCode
from src.data_io import load_csv
from src.tools import RunContext, execute_tool


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        path = self.root / "input.csv"
        path.write_text("id,quantity\nA,1\nA,1\nB,-1\nC,2\n", encoding="utf-8")
        self.snapshot = load_csv(path)
        self.contract = DatasetContract.model_validate({
            "dataset_name": "demo", "primary_key": "id",
            "columns": {"id": {"type": "string"}, "quantity": {"type": "integer", "min": 1}},
        })
        self.ctx = RunContext("run_test", self.snapshot, self.contract,
                              config=DataConfig(evidence_sample_limit=2),
                              artifact_dir=self.root / "artifacts")

    def test_duplicate_tool_evidence(self):
        result = execute_tool(self.ctx, "check_duplicates")
        self.assertTrue(result["ok"])
        self.assertEqual(result["summary"]["exact_duplicate_extra_rows"], 1)
        ref = result["evidence_ids"][0]
        record = self.ctx.evidence.get(ref, issue_code=IssueCode.EXACT_DUPLICATE, column="id")
        self.assertEqual(record["content"]["issue"]["row_ids"], [2])
        self.assertTrue((self.root / "artifacts" / "evidence" / f"{ref}.json").is_file())

    def test_stable_retry_ids_and_scope(self):
        first = execute_tool(self.ctx, "check_duplicates")
        second = execute_tool(self.ctx, "check_duplicates", {})
        self.assertEqual(first["evidence_ids"], second["evidence_ids"])
        self.assertEqual(len(self.ctx.evidence), 1)
        other = RunContext("other_run", self.snapshot, self.contract)
        third = execute_tool(other, "check_duplicates")
        self.assertNotEqual(first["evidence_ids"], third["evidence_ids"])

    def test_fabricated_or_wrong_issue_id(self):
        ref = execute_tool(self.ctx, "check_duplicates")["evidence_ids"][0]
        with self.assertRaises(ValueError):
            self.ctx.evidence.get("ev_fake")
        with self.assertRaises(ValueError):
            self.ctx.evidence.get(ref, issue_code=IssueCode.NULL_REQUIRED)
        with self.assertRaises(ValueError):
            self.ctx.evidence.get(ref, column="quantity")

    def test_unknown_tool_and_path_arguments(self):
        self.assertEqual(execute_tool(self.ctx, "read_file", {"path": "truth/labels.json"})["error_code"],
                         "UNKNOWN_TOOL")
        self.assertEqual(execute_tool(self.ctx, "validate_schema", {"path": "truth/labels.json"})["error_code"],
                         "INVALID_ARGUMENTS")

    def test_bounded_samples_and_strict_indices(self):
        result = execute_tool(self.ctx, "sample_rows")
        self.assertEqual(len(result["samples"]), 2)
        for args in ({"limit": 3}, {"row_ids": [True]}, {"row_ids": [1, 1]},
                     {"row_ids": [99]}, {"limit": "1"}):
            self.assertEqual(execute_tool(self.ctx, "sample_rows", args)["error_code"],
                             "INVALID_ARGUMENTS")

    def test_filtered_profile(self):
        result = execute_tool(self.ctx, "profile_dataset", {"columns": ["quantity"]})
        self.assertTrue(result["ok"])
        self.assertEqual(list(result["summary"]["columns"]), ["quantity"])
        invalid = execute_tool(self.ctx, "profile_dataset", {"columns": ["missing"]})
        self.assertFalse(invalid["ok"])

    def test_non_numeric_outlier_argument(self):
        result = execute_tool(self.ctx, "detect_outliers", {"column": "id"})
        self.assertEqual(result["error_code"], "INVALID_ARGUMENTS")

    def test_hard_skip_not_reported_success(self):
        altered = self.contract.model_copy(deep=True)
        altered.columns["region"] = altered.columns["id"].model_copy()
        context = RunContext("missing", self.snapshot, altered)
        result = execute_tool(context, "validate_schema")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "INCOMPLETE_CHECK")
        self.assertTrue(result["skipped_checks"])
        self.assertTrue(result["evidence_ids"])

    def test_context_mutation_blocks_tool(self):
        self.ctx.contract.columns["quantity"].min = 2
        result = execute_tool(self.ctx, "check_business_rules")
        self.assertEqual(result["error_code"], "TOOL_EXECUTION_ERROR")

    def test_input_is_unchanged(self):
        original = self.snapshot.source_path.read_bytes()
        execute_tool(self.ctx, "check_business_rules")
        execute_tool(self.ctx, "sample_rows")
        self.assertEqual(self.snapshot.source_path.read_bytes(), original)

    def test_shared_budget_thread_safe(self):
        context = RunContext("budget", self.snapshot, self.contract, max_tool_calls=3)
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda _: execute_tool(context, "check_duplicates"), range(5)))
        self.assertEqual(sum(result["ok"] for result in results), 3)
        self.assertEqual(sum(result.get("error_code") == "BUDGET_EXHAUSTED"
                             for result in results), 2)
        self.assertEqual(len(context.attempts), 5)

    def test_registry_artifact_tampering_is_detected_on_retry(self):
        evidence_id = execute_tool(self.ctx, "check_duplicates")["evidence_ids"][0]
        path = self.root / "artifacts" / "evidence" / f"{evidence_id}.json"
        path.write_text("{}", encoding="utf-8")
        result = execute_tool(self.ctx, "check_duplicates")
        self.assertEqual(result["error_code"], "TOOL_EXECUTION_ERROR")


if __name__ == "__main__":
    unittest.main()
