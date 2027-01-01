"""Phase 7 CLI: start, inspect, approve/reject and recover a local run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from langgraph.types import Command

from src.config import AppConfig, load_config, resolve_path
from src.data_io import freeze_inputs, load_contract, validate_identifier
from src.graph import IncidentWorkflow, graph_config, initial_state
from src.model import GroqModelAdapter
from src.persistence import (
    PersistenceError, controlled_path, load_frozen, open_checkpointer,
    read_json, run_lock, write_json,
)
from src.state import RunStatus

DEFAULT_CONFIG = "configs/default.yaml"


def model_factory(config: AppConfig):
    # Model creation is lazy: status and approval/rejection generally need no API.
    if not config.runtime.enable_langsmith:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    def create(role):
        return GroqModelAdapter(config.runtime.model, config.runtime.temperature,
                                config.runtime.request_timeout_s)
    return create


def validate_limits(frozen, config: AppConfig) -> None:
    for snapshot in (frozen.dataset, *(r.snapshot for r in frozen.references.values())):
        if (snapshot.row_count > config.data.max_rows
                or snapshot.column_count > config.data.max_columns
                or snapshot.source_path.stat().st_size > config.data.max_file_bytes):
            raise PersistenceError("Frozen CSV exceeds configured data limits")


def start_run(case_dir: Path, config: AppConfig, *, models=None,
              benchmark_mode: bool = False, architecture: str = "multi_agent",
              baseline_limits=None) -> tuple[str, dict]:
    from src.benchmark_config import Architecture, BenchmarkLimits
    architecture = Architecture(architecture).value
    baseline_limits = BenchmarkLimits.model_validate(baseline_limits or {}).model_dump(mode="json")
    if architecture != "multi_agent" and not benchmark_mode:
        raise ValueError("Baselines are benchmark-only")
    case_dir = Path(case_dir)
    incident_path = case_dir / "incident.json"
    incident = read_json(incident_path) if incident_path.exists() else {}
    case_id = incident.get("case_id", case_dir.name)
    description = incident.get("description", incident.get("incident_description", "Investigate data quality."))
    if not isinstance(case_id, str) or not isinstance(description, str):
        raise ValueError("Incident metadata must contain text")
    validate_identifier(case_id)
    contract_path = case_dir / "contract.json"
    contract = load_contract(contract_path)
    refs = {}
    for rule in contract.references:
        validate_identifier(rule.id)
        refs[rule.id] = case_dir / f"{rule.id}.csv"
    # Only explicitly declared case files are read, never evaluator truth files.
    for file in (case_dir / "input.csv", contract_path, *refs.values()):
        if file.stat().st_size > config.data.max_file_bytes:
            raise PersistenceError("Case file exceeds configured data limits")
    frozen = freeze_inputs(case_dir / "input.csv", contract_path, refs,
                           base_dir=config.paths.runs_dir)
    validate_limits(frozen, config)
    root = frozen.paths.root
    run_id = frozen.manifest.run_id
    with run_lock(root):
        write_json(controlled_path(root, "settings.json"),
                   {"config": config.model_dump(mode="json"), "benchmark_mode": benchmark_mode,
                    "architecture": architecture, "baseline_limits": baseline_limits},
                   immutable=True)
        workflow = IncidentWorkflow(frozen, config, models or model_factory(config),
                                    benchmark_mode=benchmark_mode, architecture=architecture,
                                    baseline_limits=baseline_limits)
        with open_checkpointer(root) as saver:
            graph = workflow.compile(saver)
            cfg = graph_config(run_id, config)
            result = graph.invoke(initial_state(frozen, case_id, description, config,
                                                benchmark_mode=benchmark_mode, architecture=architecture,
                                                baseline_limits=baseline_limits), cfg)
            return run_id, result


def open_run(root: Path, models=None):
    """Construct a fresh workflow from the same immutable run inputs and settings."""
    stored = read_json(controlled_path(root, "settings.json"))
    config = AppConfig.model_validate(stored["config"])
    frozen = load_frozen(root)
    validate_limits(frozen, config)
    workflow = IncidentWorkflow(frozen, config, models or model_factory(config),
                                benchmark_mode=stored["benchmark_mode"],
                                architecture=stored.get("architecture", "multi_agent"),
                                baseline_limits=stored.get("baseline_limits"))
    return workflow, graph_config(frozen.manifest.run_id, config)


def status_run(root: Path) -> dict[str, Any]:
    with run_lock(root):
        workflow, cfg = open_run(root)
        with open_checkpointer(root) as saver:
            snapshot = workflow.compile(saver).get_state(cfg)
            if not snapshot.values:
                raise PersistenceError("No checkpoint exists for this run")
            workflow.check_identity(snapshot.values)
            state = snapshot.values
            return {"run_id": state["run_id"], "case_id": state["case_id"],
                    "status": state["status"], "next_nodes": list(snapshot.next),
                    "report": state.get("report"), "plan_hash": state.get("plan_hash"),
                    "policy": state.get("policy"), "plan": state.get("plan"),
                    "approval": state.get("approval"), "verification": state.get("verification")}


def resume_run(root: Path, *, decision: str, plan_hash: str, actor: str,
               models=None, benchmark: bool = False) -> dict:
    with run_lock(root):
        workflow, cfg = open_run(root, models)
        with open_checkpointer(root) as saver:
            graph = workflow.compile(saver)
            snapshot = graph.get_state(cfg)
            state = snapshot.values
            if (not state or state["status"] != RunStatus.AWAITING_APPROVAL
                    or tuple(snapshot.next) != ("approval_gate",)
                    or not any(task.interrupts for task in snapshot.tasks)):
                raise PersistenceError("Run is not paused at approval")
            if state["plan_hash"] != plan_hash:
                raise PersistenceError("Stale or incorrect plan hash")
            if not isinstance(actor, str) or not actor.strip() or decision not in {"approve", "reject"}:
                raise PersistenceError("Invalid approval decision or actor")
            if benchmark and (not workflow.benchmark_mode or decision != "approve"):
                raise PersistenceError("Benchmark approval is not permitted")
            workflow.restore(state)
            payload = {"run_id": state["run_id"], "plan_hash": plan_hash,
                       "candidate_hash": state["policy"]["candidate_hash"],
                       "actor": actor,
                       "decision": "benchmark_approve" if benchmark else decision}
            return graph.invoke(Command(resume=payload), cfg)


def recover_run(root: Path, *, models=None) -> dict:
    """Recover a checkpoint after approval during deterministic execution.

    Earlier interrupted LLM work is not automatically replayed: usage in an
    unfinished parallel superstep is not fully checkpointed.
    """
    with run_lock(root):
        workflow, cfg = open_run(root, models)
        with open_checkpointer(root) as saver:
            graph = workflow.compile(saver)
            snapshot = graph.get_state(cfg)
            if (not snapshot.values or not snapshot.next or
                    not set(snapshot.next).issubset({"execute", "verify", "finalize"})):
                raise PersistenceError("No recoverable deterministic checkpoint")
            workflow.restore(snapshot.values)
            return graph.invoke(None, cfg)


def print_result(result: dict) -> None:
    public = {k: result.get(k) for k in ("run_id", "case_id", "status", "next_nodes", "plan_hash",
                                        "plan", "policy", "approval", "verification", "report")
              if result.get(k) is not None}
    print(json.dumps(public, ensure_ascii=False, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="DataSentinel multi-agent runner")
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start", help="Start a new incident")
    start.add_argument("--case-dir", required=True, type=Path)
    start.add_argument("--config", default=DEFAULT_CONFIG)
    start.add_argument("--mode", choices=["multi_agent"], default="multi_agent")

    for action in ("status", "resume", "recover"):
        sub = commands.add_parser(action)
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--runs-dir", type=Path, default=None)
        sub.add_argument("--config", default=DEFAULT_CONFIG,
                         help="Only used to locate runs when --runs-dir is omitted")
        if action == "resume":
            sub.add_argument("--decision", choices=["approve", "reject"], required=True)
            sub.add_argument("--plan-hash", required=True)
            sub.add_argument("--actor", default="local_operator")

    args = parser.parse_args()
    try:
        if args.action == "start":
            config = load_config(args.config, require_llm=True)
            _, result = start_run(args.case_dir, config)
        else:
            validate_identifier(args.run_id)
            base = resolve_path(args.runs_dir) if args.runs_dir else load_config(args.config).paths.runs_dir
            root = controlled_path(base, args.run_id)
            if not root.is_dir():
                raise PersistenceError("Run does not exist")
            if args.action == "status":
                result = status_run(root)
            elif args.action == "resume":
                result = resume_run(root, decision=args.decision,
                                    plan_hash=args.plan_hash, actor=args.actor)
            else:
                result = recover_run(root)
        print_result(result)
    except Exception as exc:
        # Avoid printing provider internals or raw inputs on command failure.
        safe = str(exc) if isinstance(exc, PersistenceError) else type(exc).__name__
        parser.exit(1, f"Runner error: {safe}\n")


if __name__ == "__main__":
    main()
