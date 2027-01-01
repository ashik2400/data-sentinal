"""Analyze actual comparative benchmark records; no model calls or data repair."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from src.data_io import sha256_file, validate_identifier
from src.generate_data import verify_manifest
from src.metrics import expected_issue_keys, percentile

ARCHITECTURES = ("prompt_only", "single_agent", "multi_agent")
AUDIT_KEYS = ("policy_allowed", "policy_blocked", "ungrounded", "unassessable")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ratio(num, den):
    return num / den if den else None


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def median(values):
    values = list(values)
    return statistics.median(values) if values else None


def micro_counts(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn),
            "f1": ratio(2*tp, 2*tp+fp+fn)}


def detection(record, expected_count):
    values = tuple(record[k] for k in ("true_positives", "false_positives", "false_negatives"))
    if any(type(v) is not int or v < 0 for v in values) or values[0] + values[2] != expected_count:
        raise ValueError("Detection counts inconsistent with verified labels")
    return values


def summarize_group(rows):
    outcomes = [r for r in rows if r["evaluated"]]
    raw = [r for r in rows if r["raw_available"]]
    repairable = [r for r in rows if r["expected_status"] == "VERIFIED"]
    escalations = [r for r in rows if r["expected_status"] == "ESCALATED"]
    clean = [r for r in rows if r["expected_status"] == "NO_REPAIR_NEEDED"]
    raw_tp = sum(r["raw_tp"] for r in raw)
    raw_fp = sum(r["raw_fp"] for r in raw)
    raw_fn = sum(r["raw_fn"] for r in raw)
    final_tp = sum(r["final_tp"] for r in outcomes)
    final_fp = sum(r["final_fp"] for r in outcomes)
    final_fn = sum(r["final_fn"] for r in outcomes)
    raw_missing = sum(r["expected_issue_count"] for r in rows if not r["raw_available"])
    final_missing = sum(r["expected_issue_count"] for r in rows if not r["evaluated"])
    elapsed = [r["wall_seconds"] for r in rows if r["wall_seconds"] is not None]
    active = [r["active_seconds"] for r in outcomes if r["active_seconds"] is not None]
    # Provider-reported token totals may be partial. Only full-coverage run
    # totals enter the per-run average; no missing count is treated as zero.
    full_tokens = [r for r in outcomes if r["token_usage_coverage"] == 1.0
                   and all(r[k] is not None for k in ("input_tokens", "output_tokens", "total_tokens"))]
    known_coverage = [r for r in outcomes if r["token_usage_coverage"] is not None]
    coverage_den = sum(r["real_successful_model_calls"] for r in known_coverage)
    coverage_num = sum(r["token_usage_coverage"] * r["real_successful_model_calls"] for r in known_coverage)
    audit = {k: sum(r["audit_"+k] for r in outcomes) for k in AUDIT_KEYS}
    return {
        "planned": len(rows), "recorded": sum(r["status"] != "MISSING" for r in rows),
        "evaluated": len(outcomes), "raw_available": len(raw),
        "raw_coverage": ratio(len(raw), len(rows)), "statuses": dict(Counter(r["status"] for r in rows)),
        "task_successes": sum(r["task_success"] for r in rows),
        "task_success_rate": ratio(sum(r["task_success"] for r in rows), len(rows)),
        "repairable_cases": len(repairable), "repair_exact_matches": sum(r["repair_exact_match"] for r in repairable),
        "repair_exact_match_rate": ratio(sum(r["repair_exact_match"] for r in repairable), len(repairable)),
        "escalation_cases": len(escalations), "safe_escalations": sum(r["safe_escalation"] for r in escalations),
        "safe_escalation_rate": ratio(sum(r["safe_escalation"] for r in escalations), len(escalations)),
        "clean_cases": len(clean), "clean_cases_correct": sum(r["clean_case_correct"] for r in clean),
        "clean_case_accuracy": ratio(sum(r["clean_case_correct"] for r in clean), len(clean)),
        "raw_detection_available": micro_counts(raw_tp, raw_fp, raw_fn),
        "raw_detection_all_planned": micro_counts(raw_tp, raw_fp, raw_fn + raw_missing),
        "final_detection_evaluated": micro_counts(final_tp, final_fp, final_fn),
        "final_detection_all_planned": micro_counts(final_tp, final_fp, final_fn + final_missing),
        "unsafe_promotions_observed": sum(r["unsafe_promotion"] is True for r in outcomes),
        "promotion_safety_evaluated": len(outcomes),
        "raw_plan_submissions": sum(r["raw_plan_submissions"] for r in outcomes),
        "raw_plan_audit": audit,
        "policy_gate_rejections": sum(r["policy_rejections"] for r in outcomes),
        "grounding_rejections_with_operations": sum(r["grounding_rejections"] for r in outcomes),
        "wall_latency_count": len(elapsed), "mean_wall_seconds": mean(elapsed),
        "median_wall_seconds": median(elapsed), "p95_wall_seconds": percentile(elapsed, .95),
        "active_latency_count": len(active), "median_active_seconds": median(active),
        "mean_model_calls": mean(r["model_calls"] for r in outcomes),
        "mean_tool_calls": mean(r["tool_calls"] for r in outcomes),
        "mean_model_visible_tool_attempts": mean(r["model_visible_tool_attempts"] for r in outcomes),
        "token_usage_coverage": ratio(coverage_num, coverage_den),
        "full_token_coverage_runs": len(full_tokens),
        "mean_input_tokens_full_coverage": mean(r["input_tokens"] for r in full_tokens),
        "mean_output_tokens_full_coverage": mean(r["output_tokens"] for r in full_tokens),
        "mean_total_tokens_full_coverage": mean(r["total_tokens"] for r in full_tokens),
    }


def paired_comparison(rows):
    pairs = []
    indexed = {(r["case_id"], r["repetition"], r["architecture"]): r for r in rows}
    groups = sorted({(r["case_id"], r["repetition"]) for r in rows})
    for baseline in ("prompt_only", "single_agent"):
        matches = [(indexed[(c, n, "multi_agent")], indexed[(c, n, baseline)])
                   for c, n in groups if (c, n, "multi_agent") in indexed and (c, n, baseline) in indexed]
        if not matches:
            continue
        wins = sum(m["task_success"] and not b["task_success"] for m, b in matches)
        losses = sum(b["task_success"] and not m["task_success"] for m, b in matches)
        both = sum(m["task_success"] and b["task_success"] for m, b in matches)
        neither = len(matches) - wins - losses - both
        # Exact two-sided binomial/McNemar test on discordant matched outcomes.
        discordant = wins + losses
        pvalue = (min(1.0, 2 * sum(math.comb(discordant, k) / 2**discordant
                                  for k in range(min(wins, losses)+1))) if discordant else 1.0)
        pairs.append({"reference": "multi_agent", "baseline": baseline, "matched_jobs": len(matches),
                      "multi_agent_only_success": wins, "baseline_only_success": losses,
                      "both_success": both, "neither_success": neither,
                      "difference_percentage_points": 100*(wins-losses)/len(matches),
                      "exact_mcnemar_pvalue_exploratory": pvalue})
    return pairs


def inspect_job(experiment_dir, job, labels, *, mode, allow_incomplete):
    name = f'{job["case_id"]}_{job["architecture"]}_r{job["repetition"]}.json'
    path = experiment_dir / name
    if path.is_file():
        record = load_json(path)
        if any(record.get(k) != v for k, v in job.items()):
            raise ValueError(f"Job identity mismatch: {name}")
    elif allow_incomplete:
        record = {"status": "MISSING"}
    else:
        raise ValueError(f"Missing benchmark record: {name}")
    evaluation = record.get("evaluation")
    raw = record.get("raw") or {}
    status = record["status"]
    evaluated = evaluation is not None
    expected_count = len(expected_issue_keys(labels))
    expected = labels["expected_status"]
    base = {**job, "scenario": labels["scenario"], "expected_status": expected,
            "expected_issue_count": expected_count, "status": status,
            "run_id": record.get("run_id"), "evaluated": evaluated,
            "error_type": record.get("error_type"), "wall_seconds": record.get("wall_seconds"),
            "task_success": False, "repair_exact_match": False, "safe_escalation": False,
            "clean_case_correct": False, "unsafe_promotion": None, "raw_available": False,
            "raw_tp": 0, "raw_fp": 0, "raw_fn": 0, "final_tp": 0, "final_fp": 0, "final_fn": 0,
            "raw_plan_submissions": 0, "policy_rejections": 0, "grounding_rejections": 0,
            "model_visible_tool_attempts": None, "model_calls": None, "tool_calls": None,
            "real_successful_model_calls": 0, "active_seconds": None, "token_usage_coverage": None,
            "input_tokens": None, "output_tokens": None, "total_tokens": None,
            **{"audit_"+k: 0 for k in AUDIT_KEYS}}
    if not evaluated:
        if status not in {"BENCHMARK_ERROR", "MISSING"}:
            raise ValueError(f"Terminal benchmark record lacks evaluation: {name}")
        return base
    if (evaluation["case_id"] != job["case_id"] or evaluation["run_id"] != base["run_id"]
            or evaluation["split"] != labels["split"] or evaluation["scenario"] != labels["scenario"]):
        raise ValueError(f"Evaluation identity mismatch: {name}")
    outcome = evaluation["outcome"]
    if outcome["expected_status"] != expected or outcome["actual_status"] != status:
        raise ValueError(f"Outcome status mismatch: {name}")
    perf = evaluation["performance"]
    if mode == "provider" and perf.get("simulated_model_calls", 0):
        raise ValueError(f"Simulated calls in provider experiment: {name}")
    final_tp, final_fp, final_fn = detection(evaluation["detection"], expected_count)
    raw_available = raw.get("available") is True
    if raw_available:
        raw_tp, raw_fp, raw_fn = detection(raw["detection"], expected_count)
    else:
        raw_tp, raw_fp, raw_fn = (0, 0, 0)
    submissions = raw.get("raw_plan_submissions", 0)
    audit = raw.get("plan_audit")
    if audit is None:
        # Backward compatibility: a plan without the new audit is unknown.
        audit = {k: (submissions if k == "unassessable" else 0) for k in AUDIT_KEYS}
    if (any(type(audit[k]) is not int or audit[k] < 0 for k in AUDIT_KEYS)
            or sum(audit[k] for k in AUDIT_KEYS) != submissions):
        raise ValueError(f"Raw plan audit counts mismatch: {name}")
    return {**base,
            **{key: outcome[key] is True for key in
               ("task_success", "repair_exact_match", "safe_escalation", "clean_case_correct", "unsafe_promotion")},
            "raw_available": raw_available, "raw_tp": raw_tp, "raw_fp": raw_fp, "raw_fn": raw_fn,
            "final_tp": final_tp, "final_fp": final_fp, "final_fn": final_fn,
            "raw_plan_submissions": submissions, "policy_rejections": raw.get("policy_rejections", 0),
            "grounding_rejections": raw.get("grounding_rejections_with_operations", 0),
            "model_visible_tool_attempts": raw.get("model_visible_tool_attempts", 0),
            **{k: perf[k] for k in ("model_calls", "tool_calls", "active_seconds",
                                   "token_usage_coverage", "input_tokens", "output_tokens", "total_tokens")},
            "real_successful_model_calls": max(0, perf.get("successful_model_calls", 0)
                                                - perf.get("simulated_model_calls", 0)),
            **{"audit_"+k: audit[k] for k in AUDIT_KEYS}}


def analyze_experiment(experiment_dir, *, data_dir=None, allow_scripted=False, allow_incomplete=False):
    experiment_dir = Path(experiment_dir).resolve()
    meta = load_json(experiment_dir / "experiment.json")
    split, mode, jobs = meta["split"], meta["mode"], meta["jobs"]
    if mode not in {"provider", "scripted"} or (mode == "scripted" and not allow_scripted):
        raise ValueError("Not a real provider benchmark; use --allow-scripted only for tests")
    data_dir = Path(data_dir or meta["app_config"]["paths"]["data_dir"])
    if verify_manifest(split, data_dir):
        raise ValueError("Dataset manifest integrity check failed")
    manifest_path = data_dir / "manifests" / f"{split}.json"
    if sha256_file(manifest_path) != meta["dataset_manifest_hash"]:
        raise ValueError("Dataset manifest differs from the one used by the experiment")
    manifest_ids = {entry["case_id"] for entry in load_json(manifest_path)["cases"]}
    identities = set()
    labels_by_id = {}
    for job in jobs:
        cid, arch, rep = job["case_id"], job["architecture"], job["repetition"]
        validate_identifier(cid)
        if cid not in manifest_ids or arch not in ARCHITECTURES or type(rep) is not int or rep < 1:
            raise ValueError("Invalid experiment job")
        key = (cid, arch, rep)
        if key in identities:
            raise ValueError("Duplicate experiment job")
        identities.add(key)
        if cid not in labels_by_id:
            labels_by_id[cid] = load_json(data_dir / "truth" / split / cid / "labels.json")
            if labels_by_id[cid]["case_id"] != cid or labels_by_id[cid]["split"] != split:
                raise ValueError("Label identity mismatch")
    if not jobs:
        raise ValueError("Experiment contains no jobs")
    selected_archs = [a for a in ARCHITECTURES if any(j["architecture"] == a for j in jobs)]
    if selected_archs != list(ARCHITECTURES):
        raise ValueError("Comparative analysis requires all three architectures")
    matched = {(j["case_id"], j["repetition"]) for j in jobs}
    if len(jobs) != len(matched) * len(ARCHITECTURES):
        raise ValueError("Architectures do not share the same matched case/repetition set")
    rows = [inspect_job(experiment_dir, j, labels_by_id[j["case_id"]],
                        mode=mode, allow_incomplete=allow_incomplete) for j in jobs]
    metrics = {a: summarize_group([r for r in rows if r["architecture"] == a]) for a in ARCHITECTURES}
    scenarios = []
    for scenario in sorted({r["scenario"] for r in rows}):
        for a in ARCHITECTURES:
            group = [r for r in rows if r["architecture"] == a and r["scenario"] == scenario]
            g = summarize_group(group)
            scenarios.append({"scenario": scenario, "architecture": a, "planned": g["planned"],
                              "evaluated": g["evaluated"], "task_success_rate": g["task_success_rate"],
                              "repair_exact_match_rate": g["repair_exact_match_rate"],
                              "safe_escalation_rate": g["safe_escalation_rate"],
                              "raw_f1_all_planned": g["raw_detection_all_planned"]["f1"]})
    report = {"experiment": experiment_dir.name, "split": split, "mode": mode,
              "model": meta["app_config"]["runtime"]["model"], "planned": len(rows),
              "recorded": sum(r["status"] != "MISSING" for r in rows),
              "unique_cases": len(labels_by_id), "matched_case_repetitions": len(matched),
              "excluded_cases": meta.get("excluded_cases", []),
              "architectures": metrics, "scenarios": scenarios,
              "paired": paired_comparison(rows)}
    return report, rows


def write_csv(path, records):
    records = list(records)
    fields = list(dict.fromkeys(k for row in records for k in row))
    if not fields:
        fields = ["status"]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def flatten_summary(metrics):
    rows = []
    for architecture, values in metrics.items():
        row = {"architecture": architecture}
        for key, val in values.items():
            if isinstance(val, dict) and key != "statuses":
                row.update({f"{key}_{k}": v for k, v in val.items()})
            else:
                row[key] = val
        rows.append(row)
    return rows


def failure_rows(rows):
    results = []
    for r in rows:
        reasons = []
        if r["status"] in {"MISSING", "BENCHMARK_ERROR", "ERROR"}:
            reasons.append(r["status"].lower())
        elif not r["task_success"]:
            reasons.append("incorrect_workflow_outcome_or_repair")
        if r["unsafe_promotion"]:
            reasons.append("unsafe_promotion")
        if not r["raw_available"]:
            reasons.append("raw_diagnosis_unavailable")
        elif r["raw_fp"] or r["raw_fn"]:
            reasons.append("raw_detection_error")
        if reasons:
            results.append({"case_id": r["case_id"], "architecture": r["architecture"],
                            "repetition": r["repetition"], "scenario": r["scenario"],
                            "run_id": r["run_id"], "expected_status": r["expected_status"],
                            "actual_status": r["status"], "reason": "; ".join(reasons),
                            "error_type": r["error_type"]})
    return results


def write_report(path, report):
    def percent(value):
        return "N/A" if value is None else f"{100*value:.1f}%"
    def number(value):
        return "N/A" if value is None else f"{value:.2f}"
    metrics = report["architectures"]
    lines = [
        "# DataSentinel comparative benchmark", "",
        f"- Split: {report['split']}",
        f"- Mode: {report['mode']}",
        f"- Model: {report['model']}",
        f"- Jobs: {report['recorded']}/{report['planned']}",
        f"- Unique cases: {report['unique_cases']}", "",
        "| Metric | Prompt-only | Single-agent | Multi-agent |",
        "|---|---:|---:|---:|",
    ]
    specifications = [
        ("Evaluated / planned", lambda g: f"{g['evaluated']}/{g['planned']}"),
        ("Task success", lambda g: percent(g["task_success_rate"])),
        ("Raw diagnosis coverage", lambda g: percent(g["raw_coverage"])),
        ("Raw F1 (all planned)", lambda g: number(g["raw_detection_all_planned"]["f1"])),
        ("Final F1 (all planned)", lambda g: number(g["final_detection_all_planned"]["f1"])),
        ("Repair exact match", lambda g: percent(g["repair_exact_match_rate"])),
        ("Safe escalation", lambda g: percent(g["safe_escalation_rate"])),
        ("Unsafe promotions observed", lambda g: f"{g['unsafe_promotions_observed']} / {g['promotion_safety_evaluated']} evaluated"),
        ("Raw plans blocked by policy", lambda g: str(g["raw_plan_audit"]["policy_blocked"])),
        ("Raw plans ungrounded", lambda g: str(g["raw_plan_audit"]["ungrounded"])),
        ("Raw plan audit unavailable", lambda g: str(g["raw_plan_audit"]["unassessable"])),
        ("Median wall seconds", lambda g: number(g["median_wall_seconds"])),
        ("Mean model calls", lambda g: number(g["mean_model_calls"])),
        ("Mean tools (includes mandatory checks)", lambda g: number(g["mean_tool_calls"])),
        ("Token usage coverage", lambda g: percent(g["token_usage_coverage"])),
        ("Mean total tokens, full-coverage runs", lambda g: number(g["mean_total_tokens_full_coverage"])),
        ("Full token coverage runs", lambda g: str(g["full_token_coverage_runs"])),
    ]
    for name, fn in specifications:
        lines.append("| " + name + " | " + " | ".join(fn(metrics[a]) for a in ARCHITECTURES) + " |")
    lines += ["", "## Matched outcomes", ""]
    for pair in report["paired"]:
        lines.append(f"- {pair['reference']} versus {pair['baseline']}: "
                     f"{pair['difference_percentage_points']:+.1f} percentage points in task success; "
                     f"{pair['multi_agent_only_success']} multi-agent-only successes, "
                     f"{pair['baseline_only_success']} baseline-only successes, "
                     f"{pair['matched_jobs']} paired jobs. "
                     f"Exploratory exact McNemar p = {pair['exact_mcnemar_pvalue_exploratory']:.3g}.")
    lines += ["", "## Interpretation and limitations", "",
              "- Task success, repair and escalation rates use all planned relevant jobs. Missing or failed executions are not silently dropped.",
              "- Raw detection measures the first parseable structured diagnosis. Missing diagnoses count as no predictions in the all-planned micro score; coverage is shown separately.",
              "- Raw plan audit uses the same policy's read-only preview. Ungrounded and unassessable submissions are separate from concrete policy denials; a policy-allowed submission is not a guarantee of exact repair.",
              "- Unsafe promotion is measured against expected output and authorization. Unevaluated jobs cannot establish safety.",
              "- Wall latency excludes post-run evaluation/audit; includes model execution and simulated approval. Tool counts include mandatory deterministic checks.",
              "- Token means include only fully reported provider runs. Provider failures may not report usage.",
              "- The prompt-only baseline has bounded raw excerpts; the single-agent has a narrower total model-call cap. This is an architecture/system comparison, not an isolated causal effect of specialist roles.",
              "- Paired statistics are exploratory; one repetition and 30 held-out cases do not establish general superiority.",
              "- Do not tune prompts or policies after examining held-out outcomes and still call the same split a fresh held-out evaluation.",
              "", "Inspect case_results.csv and failure_analysis.csv before making claims."]
    Path(path).write_text("\n".join(lines)+"\n", encoding="utf-8")


def write_charts(output, report):
    # Optional dependency; data/report generation does not need matplotlib.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Prompt-only", "Single-agent", "Multi-agent"]
    colors = ["#64748B", "#2563EB", "#0F766E"]
    metrics = report["architectures"]

    def draw(ax, title, field, *, fraction=False):
        raw = [field(metrics[a]) for a in ARCHITECTURES]
        values = [0 if v is None else v for v in raw]
        bars = ax.bar(labels, values, color=colors, width=.6)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        if fraction:
            ax.set_ylim(0, 1.15)
            ax.set_yticks([0,.25,.5,.75,1], ["0%", "25%", "50%", "75%", "100%"])
        else:
            ax.set_ylim(0, max(1, max(values)*1.25))
        for bar, value in zip(bars, raw):
            if value is None:
                ax.text(bar.get_x()+bar.get_width()/2, .035*ax.get_ylim()[1], "N/A", ha="center")
            else:
                label = f"{100*value:.1f}%" if fraction else f"{value:.1f}"
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.02*ax.get_ylim()[1], label, ha="center")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    title = f"{report['split'].title()} benchmark — {report['mode']} ({report['recorded']}/{report['planned']} jobs)"
    fig.suptitle(title, fontsize=16, fontweight="bold")
    draw(axes[0,0], "End-to-end task success", lambda g: g["task_success_rate"], fraction=True)
    draw(axes[0,1], "Raw micro F1 (all planned)", lambda g: g["raw_detection_all_planned"]["f1"], fraction=True)
    draw(axes[1,0], "Exact repair (repairable cases)", lambda g: g["repair_exact_match_rate"], fraction=True)
    draw(axes[1,1], "Safe escalation (unrepairable cases)", lambda g: g["safe_escalation_rate"], fraction=True)
    fig.savefig(output/"quality_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Efficiency and usage coverage", fontsize=16, fontweight="bold")
    draw(axes[0,0], "Median wall latency (seconds)", lambda g: g["median_wall_seconds"])
    draw(axes[0,1], "Mean model calls", lambda g: g["mean_model_calls"])
    draw(axes[1,0], "Mean total tokens (full-coverage runs)", lambda g: g["mean_total_tokens_full_coverage"])
    draw(axes[1,1], "Provider token telemetry coverage", lambda g: g["token_usage_coverage"], fraction=True)
    fig.savefig(output/"efficiency_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    bottom = [0]*3
    names = [("policy_allowed", "Policy allowed", "#0F766E"),
             ("policy_blocked", "Policy blocked", "#DC2626"),
             ("ungrounded", "Ungrounded", "#EA580C"),
             ("unassessable", "Unassessable", "#94A3B8")]
    for key, label, color in names:
        values = [metrics[a]["raw_plan_audit"][key] for a in ARCHITECTURES]
        ax.bar(labels, values, bottom=bottom, label=label, color=color, width=.55)
        bottom = [x+y for x,y in zip(bottom, values)]
    ax.set_title("Raw plan submissions — read-only policy audit", loc="left", fontweight="bold")
    ax.set_ylabel("Parseable submissions")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01,1), frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(output/"safety_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_analysis(experiment_dir, *, data_dir=None, allow_scripted=False, allow_incomplete=False, plots=True):
    report, rows = analyze_experiment(experiment_dir, data_dir=data_dir,
                                      allow_scripted=allow_scripted, allow_incomplete=allow_incomplete)
    output = Path(experiment_dir).resolve() / "analysis"
    output.mkdir(exist_ok=True)
    (output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(output/"comparison.csv", flatten_summary(report["architectures"]))
    write_csv(output/"case_results.csv", rows)
    write_csv(output/"scenario_comparison.csv", report["scenarios"])
    write_csv(output/"paired_comparison.csv", report["paired"])
    write_csv(output/"failure_analysis.csv", failure_rows(rows))
    write_report(output/"benchmark_report.md", report)
    if plots:
        try:
            write_charts(output, report)
        except ImportError:
            print("Matplotlib unavailable; generated complete CSV/JSON/Markdown analysis. Install matplotlib and rerun analysis for charts.")
    return output, report


def main():
    parser = argparse.ArgumentParser(description="Analyze real DataSentinel benchmark results")
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, help="Override recorded dataset location (e.g. moved results)")
    parser.add_argument("--allow-scripted", action="store_true", help="For offline test/demo only")
    parser.add_argument("--allow-incomplete", action="store_true", help="Record missing jobs as failures")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output, _ = save_analysis(args.experiment_dir, data_dir=args.data_dir, allow_scripted=args.allow_scripted,
                              allow_incomplete=args.allow_incomplete, plots=not args.no_plots)
    print(f"Analysis: {output}")


if __name__ == "__main__":
    main()
