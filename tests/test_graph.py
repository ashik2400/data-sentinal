"""Offline integration tests using real Phase 6 agents and scripted outputs."""
import json
from pathlib import Path

import pytest

from src import repair
from src.config import AppConfig
from src.contracts import DiagnosisRoute
from src.data_io import sha256_file
from src.model import FakeModelAdapter
from src.persistence import PersistenceError
from src.prompts import AgentRole
from src.runner import recover_run, resume_run, start_run, status_run


class ScriptedAdapter:
    """Scripted responses adapt to actual deterministic evidence IDs.

    This tests wiring, not LLM quality. It is never available in the real CLI.
    """
    def __init__(self, role, factory):
        self.role = role
        self.factory = factory

    def invoke(self, messages, tools=None):
        return FakeModelAdapter(["No additional tools needed"]).invoke(messages, tools)

    def invoke_structured(self, messages, schema):
        context_text = messages[1].content
        start = context_text.index("{")
        public, _ = json.JSONDecoder().raw_decode(context_text[start:])
        self.factory.structured_calls.append(self.role)
        if self.role in {AgentRole.PROFILING, AgentRole.SCHEMA}:
            findings = []
            for result in public["mandatory_check_results"]:
                for evidence in result.get("evidence", []):
                    findings.append({
                        "issue_code": evidence["issue_code"],
                        "severity": evidence["details"]["severity"],
                        "evidence_ids": [evidence["evidence_id"]],
                        "affected_count": evidence["affected_count"],
                        "explanation": "Observed deterministic issue.",
                        "repairability": "repairable",
                    })
            output = {"findings": findings, "summary": "Scripted investigation"}
        elif self.role == AgentRole.SUPERVISOR:
            findings = public["merged_findings"]
            route = "plan_repair" if findings else "no_repair_needed"
            output = {"findings": findings, "recommended_route": route,
                      "skipped_checks": public["skipped_checks"]}
        elif self.role == AgentRole.PLANNER:
            finding = next(f for f in public["diagnosis"]["findings"]
                           if f["issue_code"] == "NONCANONICAL_ENUM")
            output = {"source_hash": public["source_hash"],
                      "contract_hash": public["contract_hash"],
                      "reference_hashes": public["reference_hashes"],
                      "operations": [{"operation_id": "op1", "kind": "normalize_enum",
                                      "column": "status", "evidence_ids": finding["evidence_ids"]}],
                      "rationale": "Use only declared status alias."}
        else:
            revise = self.factory.revise and self.factory.structured_calls.count(AgentRole.REVIEWER) == 1
            output = {"verdict": "revise", "requested_changes": ["Recheck alias."]} if revise else {"verdict": "accepted"}
        return FakeModelAdapter([output]).invoke_structured(messages, schema)


class Models:
    def __init__(self, revise=False):
        self.structured_calls = []
        self.revise = revise

    def __call__(self, role):
        return ScriptedAdapter(role, self)


def fixture(tmp_path, kind="repairable"):
    case = tmp_path / "case_0001"
    case.mkdir()
    source = "id,status\n1,ship\n2,shipped\n3,shipped\n4,shipped\n"
    if kind == "clean":
        source = source.replace("1,ship\n", "1,shipped\n")
    elif kind == "conflict":
        source = "id,status\n1,shipped\n1,pending\n2,shipped\n3,shipped\n"
    (case / "input.csv").write_text(source, encoding="utf-8")
    (case / "contract.json").write_text(json.dumps({
        "dataset_name": "orders", "primary_key": "id",
        "columns": {"id": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "shipped"],
                               "enum_aliases": {"ship": "shipped"}}}
    }), encoding="utf-8")
    (case / "incident.json").write_text(json.dumps({
        "case_id": "case_0001", "description": "Check orders."}), encoding="utf-8")
    config = AppConfig()
    config.paths.runs_dir = tmp_path / "runs"
    return case, config


def run_case(tmp_path, kind="repairable", *, revise=False):
    case, config = fixture(tmp_path, kind)
    models = Models(revise)
    run_id, state = start_run(case, config, models=models)
    root = config.paths.runs_dir / run_id
    return case, root, state, models


def ensure_no_output(root):
    assert not (root / "outputs/verified.csv").exists()


def fresh_approval(root, state, **kwargs):
    return resume_run(root, decision="approve", plan_hash=state["plan_hash"],
                      actor="test_operator", models=Models(), **kwargs)


def test_clean_join(tmp_path):
    case, root, state, models = run_case(tmp_path, "clean")
    assert state["status"] == "NO_REPAIR_NEEDED"
    assert models.structured_calls.count(AgentRole.SUPERVISOR) == 1
    assert set(state["branch_results"]) == {"1:profiling", "1:schema"}
    assert state["report"]["status"] == "NO_REPAIR_NEEDED"
    ensure_no_output(root)


def test_conflict_escalates(tmp_path):
    _, root, state, models = run_case(tmp_path, "conflict")
    assert state["status"] == "ESCALATED"
    assert AgentRole.PLANNER not in models.structured_calls
    ensure_no_output(root)


def test_restart_approve_and_replay(tmp_path):
    case, root, state, models = run_case(tmp_path)
    assert state["status"] == "AWAITING_APPROVAL"
    ensure_no_output(root)
    original_hash = sha256_file(case / "input.csv")
    assert status_run(root)["next_nodes"] == ["approval_gate"]
    # start_run's SQLite connection and workflow have already closed.
    verified = fresh_approval(root, state)
    assert verified["status"] == "VERIFIED"
    assert verified["run_id"] == state["run_id"]
    assert verified["verification"]["passed"]
    output = root / "outputs/verified.csv"
    assert output.exists()
    assert sha256_file(output) == verified["approval"]["preview_hash"]
    assert sha256_file(case / "input.csv") == original_hash
    assert sha256_file(root / "inputs/dataset.csv") == original_hash
    assert verified["budget"] == state["budget"]
    with pytest.raises(PersistenceError, match="not paused"):
        fresh_approval(root, state)
    assert sha256_file(output) == verified["verification"]["output_hash"]


def test_reject(tmp_path):
    _, root, state, _ = run_case(tmp_path)
    rejected = resume_run(root, decision="reject", plan_hash=state["plan_hash"],
                          actor="test_operator", models=Models())
    assert rejected["status"] == "REJECTED"
    assert rejected["approval"]["status"] == "rejected"
    ensure_no_output(root)


def test_stale_hash_does_not_consume_interrupt(tmp_path):
    _, root, state, _ = run_case(tmp_path)
    with pytest.raises(PersistenceError, match="plan hash"):
        resume_run(root, decision="approve", plan_hash="stale",
                   actor="test_operator", models=Models())
    assert status_run(root)["status"] == "AWAITING_APPROVAL"
    ensure_no_output(root)
    assert fresh_approval(root, state)["status"] == "VERIFIED"


def test_revision_is_bounded(tmp_path):
    _, root, state, model = run_case(tmp_path, revise=True)
    assert state["status"] == "AWAITING_APPROVAL"
    assert state["plan_attempts"] == 2
    assert len(state["review_history"]) == 2
    assert model.structured_calls.count(AgentRole.REVIEWER) == 2
    assert (root / "artifacts/plans/attempt_1.json").exists()
    ensure_no_output(root)


def test_frozen_tamper_blocks_resume(tmp_path):
    _, root, state, _ = run_case(tmp_path)
    (root / "inputs/dataset.csv").write_text("id,status\n1,pending\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        fresh_approval(root, state)
    ensure_no_output(root)


def test_evidence_tamper_blocks_resume(tmp_path):
    _, root, state, _ = run_case(tmp_path)
    artifact = next((root / "artifacts/evidence").glob("*.json"))
    value = json.loads(artifact.read_text(encoding="utf-8"))
    value["evidence"]["affected_count"] += 1
    artifact.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(PersistenceError, match="checkpoint"):
        fresh_approval(root, state)
    ensure_no_output(root)


def test_verification_failure_not_promoted(tmp_path, monkeypatch):
    case, config = fixture(tmp_path)
    config.runtime.max_verification_retries = 0
    run_id, state = start_run(case, config, models=Models())
    root = config.paths.runs_dir / run_id
    def fail(*args, **kwargs):
        raise repair.RepairVerificationError("Injected verifier failure")
    monkeypatch.setattr(repair, "execute_approved_plan", fail)
    out = fresh_approval(root, state)
    assert out["status"] == "ESCALATED"
    assert out["approval"] is None
    ensure_no_output(root)


def test_benchmark_not_implicitly_enabled(tmp_path):
    _, root, state, _ = run_case(tmp_path)
    with pytest.raises(PersistenceError, match="Benchmark"):
        fresh_approval(root, state, benchmark=True)
    assert status_run(root)["status"] == "AWAITING_APPROVAL"
    ensure_no_output(root)


def test_budget_exhaustion_not_clean(tmp_path):
    case, config = fixture(tmp_path, "clean")
    config.runtime.max_model_calls = 1
    run_id, state = start_run(case, config, models=Models())
    assert state["status"] in {"ERROR", "ESCALATED"}
    assert state["budget"]["model_calls"] == 1
    ensure_no_output(config.paths.runs_dir / run_id)


def test_recover_after_publish_before_checkpoint(tmp_path, monkeypatch):
    # Simulate process failure after the atomic output write but before the
    # verify node returns its checkpoint update.
    import src.graph as graph_module
    _, root, state, _ = run_case(tmp_path)
    real_atomic = graph_module.atomic_bytes

    def crash(path, data, **kwargs):
        real_atomic(path, data, **kwargs)
        if path.name == "verified.csv":
            raise KeyboardInterrupt("simulated abrupt termination")

    monkeypatch.setattr(graph_module, "atomic_bytes", crash)
    with pytest.raises((KeyboardInterrupt, Exception)):
        fresh_approval(root, state)
    output = root / "outputs/verified.csv"
    assert output.exists()
    expected_hash = sha256_file(output)
    monkeypatch.setattr(graph_module, "atomic_bytes", real_atomic)
    recovered = recover_run(root, models=Models())
    assert recovered["status"] == "VERIFIED"
    assert sha256_file(output) == expected_hash


def test_exact_duplicate_ledger_roundtrip(tmp_path, monkeypatch):
    case, config = fixture(tmp_path)
    with (case / "input.csv").open("a", encoding="utf-8") as handle:
        handle.write("1,ship\n")

    original = ScriptedAdapter.invoke_structured

    def structured(self, messages, schema):
        result = original(self, messages, schema)
        if self.role == AgentRole.PLANNER:
            context_text = messages[1].content
            public, _ = json.JSONDecoder().raw_decode(
                context_text[context_text.index("{"):]
            )
            finding = next(
                f for f in public["diagnosis"]["findings"]
                if f["issue_code"] == "EXACT_DUPLICATE"
            )
            plan = result.parsed.model_dump(mode="json")
            plan["operations"].insert(0, {
                "operation_id": "op_dedup",
                "kind": "drop_exact_duplicates",
                "primary_key": "id",
                "evidence_ids": finding["evidence_ids"],
            })
            return FakeModelAdapter([plan]).invoke_structured(messages, schema)
        return result

    monkeypatch.setattr(ScriptedAdapter, "invoke_structured", structured)

    run_id, state = start_run(case, config, models=Models())
    root = config.paths.runs_dir / run_id
    assert state["status"] == "AWAITING_APPROVAL"

    final = fresh_approval(root, state)
    assert final["status"] == "VERIFIED"
    assert final["verification"]["change_counts"]["removed_rows"] == 1
    assert (root / "outputs/verified.csv").exists()


def test_clean_overrides_unjustified_escalation(tmp_path, monkeypatch):
    original = ScriptedAdapter.invoke_structured

    def structured(self, messages, schema):
        result = original(self, messages, schema)
        if self.role == AgentRole.SUPERVISOR:
            diagnosis = result.parsed.model_dump(mode="json")
            diagnosis["recommended_route"] = "escalate"
            return FakeModelAdapter([diagnosis]).invoke_structured(
                messages, schema
            )
        return result

    monkeypatch.setattr(ScriptedAdapter, "invoke_structured", structured)

    _, root, state, _ = run_case(tmp_path, "clean")
    assert state["status"] == "NO_REPAIR_NEEDED"
    ensure_no_output(root)
