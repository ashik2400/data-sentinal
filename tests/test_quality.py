"""Offline tests: uses only unittest so both unittest and pytest can run it."""
import csv
import tempfile
import unittest
from pathlib import Path

from src.contracts import DatasetContract, ColumnRule, IssueCode
from src.data_io import load_csv, load_reference
from src.quality import (
    canonical_date, canonical_numeric, check_business_rules,
    check_duplicates, check_reference, detect_outliers, profile_dataset,
    sample_rows, validate_all, validate_schema,
)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contract = DatasetContract.model_validate({
            "dataset_name": "orders", "primary_key": "order_id",
            "columns": {
                "order_id": {"type": "string"},
                "customer_id": {"type": "string", "aliases": ["customerId"]},
                "quantity": {"type": "integer", "min": 1, "max": 200},
                "price": {"type": "decimal", "min": 0},
                "status": {"type": "string", "enum": ["pending", "shipped"],
                           "enum_aliases": {"ship": "shipped"}, "case_insensitive": True},
                "date": {"type": "date", "canonical_format": "%Y-%m-%d",
                         "accepted_formats": ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"]},
                "region": {"type": "string", "null_tokens": ["N/A"]},
            },
            "references": [{"id": "customers", "local_key": "customer_id",
                            "reference_key": "customer_id", "field_map": {"region": "region"}}],
        })
        self.headers = list(self.contract.columns)
        path = self.write("customers.csv", ["customer_id", "region"], [["001", "South"]])
        self.refs = {"customers": load_reference(path, self.contract.references[0])}

    def write(self, filename, headers, rows):
        path = self.root / filename
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def row(self, **changes):
        base = dict(zip(self.headers, ["O001", "001", "3", "12.50", "pending",
                                       "2026-01-15", "South"]))
        base.update(changes)
        return [base[c] for c in self.headers]

    def dataset(self, *rows, headers=None):
        return load_csv(self.write("input.csv", headers or self.headers, rows))

    def codes(self, result):
        return {issue.code for issue in result.issues}

    def test_clean_dataset(self):
        result = validate_all(self.dataset(self.row()), self.contract, self.refs)
        self.assertTrue(result.clean)
        self.assertEqual(result.issues, [])
        self.assertTrue(result.optional_skips)

    def test_profile_counts_and_string_ids(self):
        snapshot = self.dataset(self.row(), self.row(order_id="O002", region="N/A", quantity="7"))
        profile = profile_dataset(snapshot, self.contract)
        self.assertEqual(profile.row_count, 2)
        self.assertEqual(profile.columns["region"].missing_count, 1)
        self.assertEqual(profile.columns["customer_id"].sample_values, ["001"])
        self.assertEqual(profile.columns["quantity"].numeric_summary.mean, 5)

    def test_profile_column_filter(self):
        profile = profile_dataset(self.dataset(self.row()), self.contract, ["region"])
        self.assertEqual(list(profile.columns), ["region"])

    def test_exact_duplicates_keep_earliest(self):
        snapshot = self.dataset(self.row(), self.row(), self.row())
        result = check_duplicates(snapshot, self.contract)
        self.assertEqual(result.summary["exact_duplicate_extra_rows"], 2)
        self.assertEqual(result.issues[0].row_ids, (2, 3))
        self.assertEqual(result.issues[0].details["groups"][0]["keep_row_id"], 1)

    def test_conflicting_group_not_partially_deduplicated(self):
        snapshot = self.dataset(self.row(), self.row(), self.row(quantity="4"))
        result = check_duplicates(snapshot, self.contract)
        self.assertEqual(self.codes(result), {IssueCode.CONFLICTING_DUPLICATE})
        self.assertEqual(result.summary["exact_duplicate_extra_rows"], 0)
        self.assertEqual(result.issues[0].row_ids, (1, 2, 3))

    def test_null_required_and_bounds(self):
        snapshot = self.dataset(self.row(region="N/A", quantity="-1", price=""))
        result = check_business_rules(snapshot, self.contract)
        self.assertEqual(self.codes(result), {IssueCode.NULL_REQUIRED, IssueCode.OUT_OF_RANGE})
        self.assertEqual({i.column for i in result.issues if i.code == IssueCode.NULL_REQUIRED},
                         {"region", "price"})

    def test_missing_primary_key_not_duplicate_group(self):
        snapshot = self.dataset(self.row(order_id=""), self.row(order_id=" "))
        result = check_duplicates(snapshot, self.contract)
        self.assertEqual(result.issues, [])
        self.assertIn(IssueCode.NULL_REQUIRED, self.codes(check_business_rules(snapshot, self.contract)))

    def test_enum_alias_and_unrecognized_enum(self):
        result = validate_schema(self.dataset(self.row(status="SHIP"), self.row(status="lost")),
                                 self.contract)
        self.assertEqual(self.codes(result), {IssueCode.NONCANONICAL_ENUM, IssueCode.INVALID_ENUM})

    def test_date_alias_and_ambiguity(self):
        result = validate_schema(self.dataset(self.row(date="15/01/2026"),
                                              self.row(date="02/03/2026"),
                                              self.row(date="2026-02-30")), self.contract)
        self.assertEqual(self.codes(result), {IssueCode.NONCANONICAL_DATE, IssueCode.INVALID_DATE})
        invalid = next(i for i in result.issues if i.code == IssueCode.INVALID_DATE)
        self.assertEqual(invalid.row_ids, (2, 3))
        self.assertEqual(canonical_date("15/01/2026", self.contract.columns["date"]), "2026-01-15")

    def test_non_lossy_numeric(self):
        rule = self.contract.columns["quantity"]
        self.assertEqual(canonical_numeric("2.0", rule), "2")
        for invalid in ["2.5", "NaN", "Infinity", "1_000", "1e999999999"]:
            self.assertIsNone(canonical_numeric(invalid, rule))
        self.assertEqual(canonical_numeric("12.50", self.contract.columns["price"]), "12.50")

    def test_invalid_numeric_and_lossless_candidate(self):
        result = validate_schema(self.dataset(self.row(quantity="2.5"),
                                              self.row(quantity="02"),
                                              self.row(quantity="NaN")), self.contract)
        issue = result.issues[0]
        self.assertEqual(issue.code, IssueCode.INVALID_TYPE)
        self.assertEqual(issue.affected_count, 3)
        self.assertEqual(issue.details["lossless_normalization_count"], 1)

    def test_structural_alias_is_not_clean(self):
        headers = ["customerId" if c == "customer_id" else c for c in self.headers]
        snapshot = self.dataset(self.row(), headers=headers)
        result = validate_all(snapshot, self.contract, self.refs)
        self.assertIn(IssueCode.MISSING_COLUMN, self.codes(result))
        self.assertIn(IssueCode.EXTRA_COLUMN, self.codes(result))
        self.assertTrue(result.skipped_checks)
        self.assertFalse(result.clean)

    def test_missing_primary_header_skips_duplicate_check(self):
        snapshot = self.dataset(self.row()[1:], headers=self.headers[1:])
        result = check_duplicates(snapshot, self.contract)
        self.assertTrue(result.skipped_checks)
        self.assertFalse(result.clean)

    def test_reference_fill_requires_unique_trusted_data(self):
        snapshot = self.dataset(self.row(region=""))
        result = check_reference(snapshot, self.contract, self.refs, "customers")
        self.assertEqual(result.summary["recoverable_missing_cells"], 1)
        self.assertEqual(result.issues[0].code, IssueCode.NULL_REQUIRED)
        self.assertEqual(result.issues[0].details["values"][0]["expected"], "South")

    def test_reference_mismatch_and_unresolved(self):
        snapshot = self.dataset(self.row(region="North"), self.row(customer_id="999"))
        result = check_reference(snapshot, self.contract, self.refs, "customers")
        self.assertEqual(self.codes(result), {IssueCode.REFERENCE_MISMATCH,
                                              IssueCode.REFERENCE_UNRESOLVED})

    def test_lookup_preserves_leading_zero_and_whitespace(self):
        result = check_reference(self.dataset(self.row(customer_id="1"),
                                               self.row(customer_id="001 ")),
                                 self.contract, self.refs, "customers")
        self.assertEqual(result.summary["unresolved_cells"], 2)

    def test_missing_reference_cannot_pass(self):
        result = validate_all(self.dataset(self.row()), self.contract, {})
        self.assertFalse(result.clean)
        self.assertTrue(result.skipped_checks)

    def test_aggregate_counts_reference_null_only_once(self):
        result = validate_all(self.dataset(self.row(region="")), self.contract, self.refs)
        self.assertEqual(result.summary["issue_counts"]["NULL_REQUIRED"], 1)

    def test_legitimate_outlier_is_warning_only(self):
        snapshot = self.dataset(*(self.row(order_id=f"O{i}", quantity=str(n))
                                  for i, n in enumerate([1, 2, 3, 4, 5, 6, 7, 100])))
        result = detect_outliers(snapshot, self.contract, "quantity")
        self.assertEqual(result.issues[0].row_ids, (8,))
        self.assertEqual(result.issues[0].code, IssueCode.STATISTICAL_OUTLIER)
        self.assertEqual(result.summary["q1"], "2.75")
        self.assertTrue(validate_all(snapshot, self.contract, self.refs).clean)

    def test_optional_outlier_skips(self):
        snapshot = self.dataset(*(self.row(order_id=f"O{i}") for i in range(8)))
        self.assertIn("zero_iqr", detect_outliers(snapshot, self.contract, "quantity").optional_skips[0])
        small = self.dataset(self.row())
        self.assertIn("insufficient_samples", detect_outliers(small, self.contract, "quantity").optional_skips[0])

    def test_sample_physical_ids(self):
        snapshot = self.dataset(self.row(), self.row(order_id="O002"))
        self.assertEqual(sample_rows(snapshot, [2], limit=1)[0]["values"]["order_id"], "O002")
        self.assertRaises(ValueError, sample_rows, snapshot, [3])


if __name__ == "__main__":
    unittest.main()
