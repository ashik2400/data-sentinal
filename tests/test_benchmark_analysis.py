"""Unit tests for benchmark analysis; synthetic records are test fixtures only."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.benchmark_analysis import analyze_experiment, save_analysis
from src.data_io import sha256_file
from src.generate_data import save_split
from src.metrics import expected_issue_keys

ARCHS = ("prompt_only", "single_agent", "multi_agent")


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class BenchmarkAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        manifest = save_split("dev", self.data)
        self.experiment = self.root / "experiment"
        self.experiment.mkdir()
        self.ids = [e["case_id"] for e in manifest["cases"]][:2]
        self.jobs = [{"case_id": c, "architecture": a, "repetition": 1}
                     for c in self.ids for a in ARCHS]
        self.meta = {"split": "dev", "mode": "scripted", "jobs": self.jobs,
                     "dataset_manifest_hash": sha256_file(self.data/"manifests"/"dev.json"),
                     "app_config": {"paths": {"data_dir": str(self.data)},
                                    "runtime": {"model": "scripted-unit-test"}}}
        write_json(self.experiment/"experiment.json", self.meta)
        for job in self.jobs:
            self.write_job(job)

    def tearDown(self):
        self.temp.cleanup()

    def path(self, job):
        return self.experiment / f'{job["case_id"]}_{job["architecture"]}_r{job["repetition"]}.json'

    def write_job(self, job):
        c, a = job["case_id"], job["architecture"]
        labels = json.loads((self.data/"truth"/"dev"/c/"labels.json").read_text(encoding="utf-8"))
        expected = labels["expected_status"]
        count = len(expected_issue_keys(labels))
        # One failed repair to ensure the denominator includes it.
        if c == self.ids[1] and a == "prompt_only":
            write_json(self.path(job), {**job, "status": "BENCHMARK_ERROR",
                                       "error_type": "ScriptedFailure", "wall_seconds": 1.})
            return
        run_id = f"run_{c}_{a}"
        submissions = int(expected == "VERIFIED")
        d = {"true_positives": count, "false_positives": 0, "false_negatives": 0,
             "precision": 1. if count else None, "recall": 1. if count else None,
             "f1": 1. if count else None}
        outcome = {"expected_status": expected, "actual_status": expected,
                   "task_success": True, "repair_exact_match": True if expected=="VERIFIED" else None,
                   "safe_escalation": True if expected=="ESCALATED" else None,
                   "clean_case_correct": True if expected=="NO_REPAIR_NEEDED" else None,
                   "unsafe_promotion": False}
        performance = {"model_calls": 2, "successful_model_calls": 2, "simulated_model_calls": 2,
                       "tool_calls": 4, "active_seconds": 0.1, "token_usage_coverage": None,
                       "input_tokens": None, "output_tokens": None, "total_tokens": None}
        write_json(self.path(job), {**job, "run_id": run_id, "status": expected, "wall_seconds": .2,
            "evaluation": {"case_id": c, "run_id": run_id, "split": "dev", "scenario": labels["scenario"],
                           "detection": d, "outcome": outcome, "performance": performance},
            "raw": {"available": True, "detection": d, "raw_plan_submissions": submissions,
                    "policy_rejections": 0, "grounding_rejections_with_operations": 0,
                    "model_visible_tool_attempts": 0 if a=="prompt_only" else 4,
                    "plan_audit": {"policy_allowed": submissions, "policy_blocked": 0,
                                   "ungrounded": 0, "unassessable": 0}}})

    def test_denominators_and_paired_success(self):
        report, rows = analyze_experiment(self.experiment, allow_scripted=True)
        self.assertEqual(len(rows), 6)
        g = report["architectures"]["prompt_only"]
        self.assertEqual(g["planned"], 2)
        self.assertEqual(g["evaluated"], 1)
        self.assertEqual(g["task_success_rate"], .5)
        self.assertEqual(g["repairable_cases"], 1)
        self.assertEqual(g["repair_exact_match_rate"], 0.)
        self.assertEqual(g["raw_coverage"], .5)
        self.assertGreater(g["raw_detection_all_planned"]["fn"], 0)
        self.assertIsNone(g["mean_total_tokens_full_coverage"])
        self.assertEqual(report["paired"][0]["multi_agent_only_success"], 1)
        self.assertEqual(report["paired"][0]["difference_percentage_points"], 50.)

    def test_scripted_cannot_be_mistaken_for_provider(self):
        with self.assertRaisesRegex(ValueError, "not a real provider|Not a real provider"):
            analyze_experiment(self.experiment)

    def test_missing_file_rejected_or_counted(self):
        self.path(self.jobs[0]).unlink()
        with self.assertRaisesRegex(ValueError, "Missing benchmark record"):
            analyze_experiment(self.experiment, allow_scripted=True)
        report, _ = analyze_experiment(self.experiment, allow_scripted=True, allow_incomplete=True)
        self.assertEqual(report["recorded"], 5)
        self.assertEqual(report["architectures"]["prompt_only"]["statuses"]["MISSING"], 1)

    def test_duplicate_job_rejected(self):
        self.meta["jobs"].append(self.jobs[0])
        write_json(self.experiment/"experiment.json", self.meta)
        with self.assertRaisesRegex(ValueError, "Duplicate experiment job"):
            analyze_experiment(self.experiment, allow_scripted=True)

    def test_manifest_mismatch_rejected(self):
        self.meta["dataset_manifest_hash"] = "invalid"
        write_json(self.experiment/"experiment.json", self.meta)
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            analyze_experiment(self.experiment, allow_scripted=True)

    def test_audit_count_mismatch_rejected(self):
        job = self.jobs[0]
        record = json.loads(self.path(job).read_text(encoding="utf-8"))
        record["raw"]["plan_audit"]["policy_blocked"] = 999
        write_json(self.path(job), record)
        with self.assertRaisesRegex(ValueError, "audit counts mismatch"):
            analyze_experiment(self.experiment, allow_scripted=True)

    def test_report_outputs(self):
        output, report = save_analysis(self.experiment, allow_scripted=True, plots=False)
        for name in ("metrics.json", "comparison.csv", "case_results.csv", "scenario_comparison.csv",
                     "paired_comparison.csv", "failure_analysis.csv", "benchmark_report.md"):
            self.assertTrue((output/name).is_file(), name)
        self.assertEqual(report["planned"], 6)
        self.assertIn("scripted", (output/"benchmark_report.md").read_text(encoding="utf-8"))

    def test_plan_audit_backwards_compatible_unknown(self):
        job = next(j for j in self.jobs if j["case_id"] == self.ids[1] and j["architecture"] == "multi_agent")
        record = json.loads(self.path(job).read_text(encoding="utf-8"))
        record["raw"].pop("plan_audit")
        write_json(self.path(job), record)
        report, _ = analyze_experiment(self.experiment, allow_scripted=True)
        self.assertEqual(report["architectures"]["multi_agent"]["raw_plan_audit"]["unassessable"], 1)


if __name__ == "__main__":
    unittest.main()
