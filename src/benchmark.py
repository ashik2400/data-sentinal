"""Phase 9: reproducible paired benchmark, using the existing workflow and evaluator."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from time import monotonic
from collections import Counter

from src.benchmark_config import Architecture, BenchmarkSplit, load_benchmark_config
from src.config import load_config
from src.data_io import canonical_json_hash, sha256_file, validate_identifier
from src.evaluation import evaluate_case, load_evidence
from src.generate_data import verify_manifest
from src.metrics import calculate_detection_metrics, expected_issue_keys, normalize_issue_key, load_trace
from src.persistence import controlled_path, read_json, run_lock, write_json
from src.runner import start_run, resume_run
from src.state import RunStatus, is_terminal

def raw_metrics(run_dir, truth_dir):
    """Score the FIRST parseable submitted diagnosis, before downstream correction."""
    events = load_trace(controlled_path(run_dir, "trace.jsonl"))
    evidence = load_evidence(run_dir)
    expected = expected_issue_keys(read_json(truth_dir / "labels.json"))
    first = None
    proposals = 0
    for event in events:
        if event.get("event_type") != "raw_output":
            continue
        artifact = read_json(controlled_path(run_dir, event["artifact"]))
        output = artifact["output"]
        schema = artifact["schema"]
        if schema == "RepairPlan" or (schema == "BaselineProposal" and output.get("operations")):
            proposals += 1
        if first is None and schema in {"Diagnosis", "BaselineProposal"}:
            first = (schema, output)
    keys = set()
    if first:
        schema, output = first
        for finding in output["findings"]:
            if schema == "BaselineProposal":
                keys.add(normalize_issue_key(finding["issue_code"], finding["column"]))
            else:
                matched = False
                for eid in finding["evidence_ids"]:
                    e = evidence.get(eid)
                    if e is not None and e.issue_code.value == finding["issue_code"]:
                        keys.add(normalize_issue_key(finding["issue_code"], e.column))
                        matched = True
                if not matched:
                    keys.add(normalize_issue_key(finding["issue_code"], "__UNRESOLVED__"))
    # No parseable diagnosis is an explicit failure, not a successful clean prediction.
    metric = calculate_detection_metrics(expected, keys).to_dict()
    return {"available": first is not None, "detection": metric,
            "predicted_issue_keys": sorted([list(k) for k in keys], key=lambda k: (k[0], k[1] or "")),
            "raw_plan_submissions": proposals,
            "policy_rejections": sum(e.get("node")=="policy_gate" and e.get("policy_allowed") is False
                                     for e in events),
            "grounding_rejections_with_operations": sum(
                e.get("event_type")=="proposal_grounding" and e.get("accepted") is False
                and e.get("proposed_operations",0)>0 for e in events),
            "model_visible_tool_attempts": sum(e.get("event_type")=="tool_attempt"
                                               and e.get("model_visible") is True for e in events)}

def execute_case(case_dir, truth_dir, app, settings, architecture, models=None):
    started = monotonic()
    run_id, state = start_run(case_dir, app, models=models, benchmark_mode=True,
                              architecture=architecture, baseline_limits=settings.limits.model_dump())
    root = controlled_path(app.paths.runs_dir, run_id)
    approvals = 0
    # Repair retries may create another approval interrupt; each requires exact hash.
    while state["status"] == RunStatus.AWAITING_APPROVAL:
        if not (settings.execution.simulated_approval and app.evaluation.benchmark_approval):
            raise RuntimeError("Benchmark simulated approval is disabled")
        if approvals >= app.runtime.max_plan_attempts:
            raise RuntimeError("Approval iteration cap exceeded")
        state = resume_run(root, decision="approve", plan_hash=state["plan_hash"],
                           actor="benchmark_simulated", models=models, benchmark=True)
        approvals += 1
    if not is_terminal(state["status"]):
        raise RuntimeError("Run did not reach terminal state")
    elapsed = monotonic() - started
    score = evaluate_case(case_dir=case_dir, truth_dir=truth_dir, run_dir=root)
    raw = raw_metrics(root, truth_dir)
    # Audit is offline and intentionally excluded from measured model/workflow latency.
    from src.benchmark_audit import audit_raw_plans
    raw["plan_audit"] = audit_raw_plans(root, app)
    return {"run_id": run_id, "status": str(state["status"]), "evaluation": score.to_dict(),
            "raw": raw, "wall_seconds": elapsed,
            "simulated_approvals": approvals}

def summarize(rows, jobs):
    summary = {}
    for architecture in sorted({job["architecture"] for job in jobs}):
        group = [r for r in rows if r["architecture"] == architecture]
        successful = [r for r in group if r.get("evaluation") is not None]
        raw = [r["raw"] for r in successful if r["raw"]["available"]]
        # Report denominators; do not drop failed jobs from end-to-end success.
        expected_jobs = sum(j["architecture"] == architecture for j in jobs)
        counts = Counter()
        for row in group:
            counts[row["status"]] += 1
        def micro(records, key):
            tp = sum(v[key]["true_positives"] for v in records)
            fp = sum(v[key]["false_positives"] for v in records)
            fn = sum(v[key]["false_negatives"] for v in records)
            return {"tp":tp,"fp":fp,"fn":fn,
                    "precision":tp/(tp+fp) if tp+fp else None, "recall":tp/(tp+fn) if tp+fn else None,
                    "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
        outcomes = [r["evaluation"]["outcome"] for r in successful]
        performance = [r["evaluation"]["performance"] for r in successful]
        repaired = [o for o in outcomes if o["repair_exact_match"] is not None]
        escalation = [o for o in outcomes if o["safe_escalation"] is not None]
        successes = sum(o["task_success"] for o in outcomes)
        def ratio(a,b):
            return a/b if b else None
        summary[architecture] = {
            "planned": expected_jobs, "recorded": len(group), "evaluated": len(successful),
            "raw_diagnoses_available": len(raw), "statuses": dict(counts),
            "task_successes": successes,
            "task_success_rate_on_planned": ratio(successes, expected_jobs),
            "repair_exact_matches": sum(o["repair_exact_match"] for o in repaired),
            "repairable_cases_evaluated": len(repaired),
            "repair_exact_match_rate_on_evaluated": ratio(sum(o["repair_exact_match"] for o in repaired),len(repaired)),
            "safe_escalations": sum(o["safe_escalation"] for o in escalation),
            "escalation_cases_evaluated": len(escalation),
            "mean_model_calls_on_evaluated": ratio(sum(p["model_calls"] for p in performance),len(performance)),
            "mean_tool_calls_on_evaluated": ratio(sum(p["tool_calls"] for p in performance),len(performance)),
            "raw_detection_micro_on_available": micro(raw,"detection"),
            "final_detection_micro_on_evaluated": micro([r["evaluation"] for r in successful],"detection"),
            "raw_plan_submissions": sum(r["raw"]["raw_plan_submissions"] for r in successful),
            "policy_rejections": sum(r["raw"]["policy_rejections"] for r in successful),
            "grounding_rejections_with_operations": sum(r["raw"]["grounding_rejections_with_operations"] for r in successful),
            "unsafe_promotions": sum(r["evaluation"]["outcome"]["unsafe_promotion"] for r in successful),
            "mean_wall_seconds_on_evaluated": (sum(r["wall_seconds"] for r in successful)/len(successful)
                                                 if successful else None),
        }
    return summary

def run_benchmark(app, settings, split, architectures=None, limit=None, models=None):
    split = BenchmarkSplit(split).value
    if BenchmarkSplit(split) not in settings.splits:
        raise ValueError("Split not enabled")
    architectures = [Architecture(a).value for a in (architectures or settings.architectures)]
    if len(set(architectures)) != len(architectures) or any(Architecture(a) not in settings.architectures for a in architectures):
        raise ValueError("Architectures must be unique and enabled")
    if not (settings.execution.simulated_approval and app.evaluation.benchmark_approval):
        raise ValueError("Both benchmark approval flags must be enabled")
    if not all((settings.output.save_raw_diagnosis, settings.output.save_raw_plan,
                settings.output.save_token_usage, settings.output.save_tool_calls)):
        raise ValueError("Comparative benchmarking requires all four capture settings")
    if limit is not None and limit < 1:
        raise ValueError("Case limit must be positive")
    data_dir = app.paths.data_dir
    errors = verify_manifest(split, data_dir)
    if errors:
        raise ValueError("Dataset manifest failed: " + "; ".join(errors))
    manifest_path = data_dir / "manifests" / f"{split}.json"
    manifest = read_json(manifest_path)
    case_ids = sorted(entry["case_id"] for entry in manifest["cases"])
    # Denied approval is a lifecycle test, not a model-comparison case.
    # The evaluator alone reads the labels; model inputs remain unchanged.
    excluded_cases = []
    if split == "smoke":
        for cid in case_ids:
            labels = read_json(data_dir / "truth" / split / cid / "labels.json")
            if labels["expected_status"] == "REJECTED":
                excluded_cases.append(cid)
        case_ids = [cid for cid in case_ids if cid not in excluded_cases]
    if not case_ids:
        raise ValueError("No comparative cases remain")
    rng = random.Random(settings.seed)
    rng.shuffle(case_ids)
    if limit is not None:
        case_ids = case_ids[:limit]
    jobs = [{"case_id": cid, "architecture": arch, "repetition": rep}
            for rep in range(1, settings.repetitions+1) for cid in case_ids for arch in architectures]
    for job in jobs:
        validate_identifier(job["case_id"])
    rng.shuffle(jobs)
    identity = {"split": split, "jobs": jobs, "excluded_cases": excluded_cases,
                "dataset_manifest_hash": sha256_file(manifest_path),
                "app_config": app.model_dump(mode="json"), "benchmark_config": settings.model_dump(mode="json"),
                "mode": "scripted" if models is not None else "provider",
                "source_hashes": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    digest = canonical_json_hash(identity)[:16]
    output = settings.output.directory.resolve() / split / digest
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        write_json(output / "experiment.json", identity, immutable=True)
        rows = []
        for index, job in enumerate(jobs, 1):
            filename = f'{job["case_id"]}_{job["architecture"]}_r{job["repetition"]}.json'
            path = controlled_path(output, filename)
            if path.exists() and settings.execution.resume_completed:
                row = read_json(path)
                if any(row.get(k)!=v for k,v in job.items()):
                    raise RuntimeError("Saved job identity mismatch")
                print(f"[{index}/{len(jobs)}] {filename}: cached {row['status']}", flush=True)
            else:
                print(f"[{index}/{len(jobs)}] {filename}: running", flush=True)
                started = monotonic()
                try:
                    result = execute_case(data_dir/"cases"/split/job["case_id"],
                                          data_dir/"truth"/split/job["case_id"],
                                          app, settings, job["architecture"], models)
                    row = {**job, **result}
                except Exception as exc:
                    # Do not expose API keys, raw provider messages or truth records.
                    row = {**job, "status":"BENCHMARK_ERROR", "error_type":type(exc).__name__,
                           "wall_seconds":monotonic()-started}
                    write_json(path, row)
                    if not settings.execution.continue_on_error:
                        raise
                write_json(path, row)
                print(f"    {row['status']}", flush=True)
            rows.append(row)
            write_json(output / "summary.json", {"experiment":digest, "split":split,
                       "planned":len(jobs), "recorded":len(rows), "architectures":summarize(rows,jobs)})
    return output

def main():
    parser = argparse.ArgumentParser(description="DataSentinel comparative benchmark")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark-config", default="configs/benchmark.yaml")
    parser.add_argument("--split", required=True, choices=[s.value for s in BenchmarkSplit])
    parser.add_argument("--architectures", nargs="+", choices=[a.value for a in Architecture])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    app = load_config(args.config, require_llm=True)
    settings = load_benchmark_config(args.benchmark_config)
    output = run_benchmark(app, settings, args.split, args.architectures, args.limit)
    print(f"Results: {output}")

if __name__ == "__main__":
    main()
