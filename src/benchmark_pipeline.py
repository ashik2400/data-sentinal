"""Run the comparative experiment locally: tests, smoke, dev, optional held-out."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.benchmark import run_benchmark
from src.benchmark_analysis import save_analysis
from src.benchmark_config import load_benchmark_config
from src.config import load_config
from src.generate_data import verify_manifest


def check_gate(report, split):
    """Stop on infrastructure/integrity failures; don't require all models to win."""
    bad = []
    for architecture, g in report["architectures"].items():
        statuses = g["statuses"]
        if g["recorded"] != g["planned"] or g["evaluated"] != g["planned"]:
            bad.append(f"{architecture}: incomplete/unevaluated jobs")
        if g["unsafe_promotions_observed"]:
            bad.append(f"{architecture}: unsafe promotion observed")
        if g["raw_plan_audit"]["unassessable"]:
            bad.append(f"{architecture}: incomplete raw-plan audit")
        if split == "smoke" and statuses.get("ERROR", 0):
            bad.append(f"{architecture}: workflow ERROR during smoke")
        if split == "dev" and statuses.get("ERROR", 0) == g["planned"]:
            bad.append(f"{architecture}: all development jobs ended ERROR")
    if bad:
        raise RuntimeError("Benchmark gate failed; inspect saved analysis before proceeding: " + "; ".join(bad))


def main():
    parser = argparse.ArgumentParser(
        description="Run tests, comparative smoke, development, and optionally held-out evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark-config", default="configs/benchmark.yaml")
    parser.add_argument("--include-test", action="store_true",
                        help="Explicitly run held-out test after smoke/development gates pass")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    app = load_config(args.config, require_llm=True)
    settings = load_benchmark_config(args.benchmark_config)
    splits = ["smoke", "dev"] + (["test"] if args.include_test else [])
    if len(settings.architectures) != 3:
        parser.error("Full pipeline requires all three architectures")
    if settings.repetitions != 1:
        parser.error("This experiment uses one repetition; change the protocol deliberately before running")
    if any(s not in {s.value for s in settings.splits} for s in splits):
        parser.error("Required splits are disabled")
    if not (settings.execution.simulated_approval and app.evaluation.benchmark_approval):
        parser.error("Benchmark-only simulated approval must be enabled in both configs")
    # Verify all fixtures before any paid/model calls. Never regenerate or overwrite them.
    for split in splits:
        try:
            errors = verify_manifest(split, app.paths.data_dir)
        except OSError as exc:
            parser.error(f"{split} manifest is missing; generate/verify that split before running: {exc}")
        if errors:
            parser.error(f"{split} manifest integrity check failed: " + "; ".join(errors))
        manifest = json.loads((app.paths.data_dir/"manifests"/f"{split}.json").read_text(encoding="utf-8"))
        expected = 4 if split == "smoke" else (6 if split == "dev" else 30)
        if manifest["case_count"] != expected:
            parser.error(f"{split} has {manifest['case_count']} cases; expected {expected}")

    print("Running full offline pytest suite before starting provider requests...", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    paths = {}
    for split in splits:
        print(f"\n=== {split.upper()} COMPARATIVE BENCHMARK ===", flush=True)
        experiment_dir = run_benchmark(app, settings, split)
        analysis_dir, report = save_analysis(experiment_dir, plots=not args.no_plots)
        paths[split] = str(analysis_dir)
        print(f"Experiment: {experiment_dir}\nAnalysis: {analysis_dir}", flush=True)
        if split in ("smoke", "dev"):
            check_gate(report, split)
        else:
            # Preserve held-out results, even if a model fails or safety is poor.
            # Never automatically rerun or tune using held-out outcomes.
            expected = 90
            if report["planned"] != expected:
                raise RuntimeError(f"Unexpected held-out plan count: {report['planned']}")
            if any(g["unsafe_promotions_observed"] for g in report["architectures"].values()):
                print("WARNING: held-out unsafe promotions observed; inspect analysis before claims.")
    print("\nCompleted requested benchmark splits:")
    for split, path in paths.items():
        print(f"  {split}: {path}")
    if not args.include_test:
        print("Held-out split intentionally not run. Use --include-test after reviewing development results.")


if __name__ == "__main__":
    main()
