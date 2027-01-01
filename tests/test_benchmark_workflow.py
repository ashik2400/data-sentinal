"""Phase 9.6: offline benchmark unit + workflow integration tests.

All model responses are scripted. The integration tests use real LangGraph,
real persistence, real repair policy/approval/verification, and Phase 8 scoring.
Never use the held-out dataset or call Groq from these tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from src import agents, benchmark, runner
from src.baselines import (
    BaselineProposal, OperationClaim, ground_proposal, mandatory,
    prompt_only, raw_excerpt, single_agent,
)
from src.benchmark_config import BenchmarkConfig, BenchmarkLimits
from src.config import AppConfig, RuntimeConfig
from src.contracts import DatasetContract, DiagnosisRoute, IncidentStatus
from src.data_io import load_csv, sha256_file
from src.generate_data import save_split
from src.graph import TracedModel
from src.metrics import load_trace
from src.model import FakeModelAdapter, ModelResponse, ModelUsage, StructuredResponse
from src.persistence import Trace, read_json
from src.prompts import AgentRole
from src.tools import RunContext

ARCHITECTURES = ("prompt_only", "single_agent", "multi_agent")
DIRTY = b"order_id,status\nO001,SHIP\nO002,pending\nO003,delivered\n"
CLEAN = b"order_id,status\nO001,shipped\nO002,pending\nO003,delivered\n"


def contract():
    return DatasetContract(
        dataset_name="orders", primary_key="order_id",
        columns={
            "order_id": {"type": "string"},
            "status": {
                "type": "string", "enum": ["pending", "shipped", "delivered"],
                "enum_aliases": {"ship": "shipped"}, "case_insensitive": True,
            },
        },
    )


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture(autouse=True)
def deny_real_provider(monkeypatch):
    """Fail immediately if an integration path accidentally selects Groq."""
    def forbidden(*args, **kwargs):
        pytest.fail("Offline Phase 9 tests must not instantiate a real provider")
    monkeypatch.setattr(runner, "GroqModelAdapter", forbidden)


@pytest.fixture
def context(tmp_path):
    p = tmp_path / "input.csv"
    p.write_bytes(DIRTY)
    return RunContext(run_id="test_phase9", dataset=load_csv(p), contract=contract())


@pytest.fixture
def clean_context(tmp_path):
    p = tmp_path / "clean.csv"
    p.write_bytes(CLEAN)
    return RunContext(run_id="test_phase9_clean", dataset=load_csv(p), contract=contract())


@pytest.fixture
def app(tmp_path):
    return AppConfig.model_validate({
        "runtime": {"model": "scripted-test", "max_provider_retries": 0,
                    "max_plan_attempts": 1, "deadline_s": 120},
        "paths": {"data_dir": str(tmp_path / "data"), "runs_dir": str(tmp_path / "runs"),
                  "results_dir": str(tmp_path / "results")},
    })


@pytest.fixture
def settings(tmp_path):
    return BenchmarkConfig.model_validate({
        "output": {"directory": str(tmp_path / "results" / "benchmark")},
    })


@pytest.fixture
def fixture_case(app):
    """Independent tiny case + evaluator-only labels, not a held-out case."""
    def create(*, dirty=True):
        case_id = "case_9001"
        case = app.paths.data_dir / "cases" / "smoke" / case_id
        truth = app.paths.data_dir / "truth" / "smoke" / case_id
        case.mkdir(parents=True)
        truth.mkdir(parents=True)
        (case / "input.csv").write_bytes(DIRTY if dirty else CLEAN)
        write_json(case / "contract.json", contract().model_dump(mode="json"))
        write_json(case / "incident.json", {"case_id": case_id, "description": "Check approved enum aliases."})
        (truth / "expected.csv").write_bytes(CLEAN)
        write_json(truth / "labels.json", {
            "case_id": case_id, "split": "smoke", "scenario": "enum_alias_unit_test",
            "expected_status": "VERIFIED" if dirty else "NO_REPAIR_NEEDED",
            "expected_issues": [{"issue_code": "NONCANONICAL_ENUM", "column": "status"}] if dirty else [],
            "expected_csv_hash": sha256_file(truth / "expected.csv"),
            # Sentinel must never appear in model-visible messages.
            "evaluator_only_marker": "PHASE9_PRIVATE_TRUTH_SENTINEL",
        })
        return case, truth
    return create


def clean_proposal():
    return {"findings": [], "recommended_route": "no_repair_needed",
            "operations": [], "rationale": "No violations observed."}


def dirty_proposal(eid=None, *, false_claim=False):
    return {
        "findings": [{
            "issue_code": "NULL_REQUIRED" if false_claim else "NONCANONICAL_ENUM",
            "column": "status", "severity": "ERROR", "affected_count": 1,
            "repairability": "repairable", "explanation": "One observed status issue.",
            "evidence_ids": [eid] if eid else [],
        }],
        "recommended_route": "plan_repair",
        "operations": [{"kind": "normalize_enum", "column": "status",
                        "evidence_ids": [eid] if eid else []}],
        "rationale": "Normalize the approved status alias.",
    }


def parsed_contexts(messages):
    """Extract only public JSON included by the real prompt builders."""
    out = []
    for message in messages:
        if not isinstance(message, (HumanMessage, ToolMessage)):
            continue
        content = message.content
        if not isinstance(content, str):
            continue
        i = content.find("{")
        if i == -1:
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(content[i:])
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def evidence_from_mandatory(contexts):
    return [e for ctx in contexts for result in ctx.get("mandatory_check_results", [])
            for e in result.get("evidence", [])]


def finding_from_evidence(e):
    return {"issue_code": e["issue_code"], "severity": e["details"]["severity"],
            "evidence_ids": [e["evidence_id"]], "affected_count": e["affected_count"],
            "repairability": "repairable", "explanation": "Observed by deterministic check."}


class FixtureModel:
    """Schema-aware scripted adapter using only the legitimate prompt inputs.

    Not a performance model or a heuristic baseline: the responses are for
    a single known, tiny enum-alias fixture. The graph and gates remain real.
    """
    def __init__(self, architecture, role, dirty, calls, false_claim=False):
        self.architecture = architecture
        self.role = role
        self.dirty = dirty
        self.calls = calls
        self.false_claim = false_claim
        self.did_request = False

    @staticmethod
    def usage():
        return ModelUsage(model_name="scripted-phase9", duration_ms=0, simulated=True)

    def record(self, messages, kind, **extra):
        assert all("PHASE9_PRIVATE_TRUTH_SENTINEL" not in str(m.content) for m in messages)
        contexts = parsed_contexts(messages)
        self.calls.append({"role": self.role.value, "kind": kind,
                           "contexts": contexts, **extra})
        return contexts

    def invoke(self, messages, tools=None):
        self.record(messages, "invoke", tools=len(tools or []))
        if self.architecture == "prompt_only":
            pytest.fail("Prompt-only attempted an iterative chat/tool call")
        # Exercise at least one actual model-requested read-only tool.
        if self.architecture == "single_agent" and not self.did_request:
            self.did_request = True
            assert "sample_rows" in {t["function"]["name"] for t in tools}
            msg = AIMessage(content="", tool_calls=[
                {"name": "sample_rows", "args": {"limit": 1}, "id": "sample_1", "type": "tool_call"},
            ])
        else:
            msg = AIMessage(content="Ready for structured output.")
        return ModelResponse(message=msg, usage=self.usage())

    def invoke_structured(self, messages, schema):
        contexts = self.record(messages, "structured", schema=schema.__name__)
        main = next(c for c in contexts if "dataset" in c and "contract" in c)
        # The same raw excerpt must be present in every architecture.
        assert main["raw_excerpt"]["input"]["row_count"] == 3
        assert main["raw_excerpt"]["input"]["rows"][0]["values"][1] == (
            "SHIP" if self.dirty else "shipped"
        )
        evidence = evidence_from_mandatory(contexts)
        if schema.__name__ == "BaselineProposal":
            if self.architecture == "prompt_only":
                assert not evidence
                assert not any("mandatory_check_results" in c or "evidence" in c for c in contexts)
                assert not any(isinstance(m, ToolMessage) for m in messages)
                data = dirty_proposal(false_claim=self.false_claim) if self.dirty else clean_proposal()
            else:
                assert any("mandatory_check_results" in c for c in contexts)
                assert any(isinstance(m, ToolMessage) for m in messages)
                eid = next(e["evidence_id"] for e in evidence
                           if e["issue_code"] == "NONCANONICAL_ENUM") if self.dirty else None
                data = dirty_proposal(eid, false_claim=self.false_claim) if self.dirty else clean_proposal()
        elif schema.__name__ == "SpecialistResult":
            data = {"findings": [finding_from_evidence(e) for e in evidence],
                    "skipped_checks": [], "summary": "Scripted specialist findings."}
        elif schema.__name__ == "Diagnosis":
            data = {"findings": main["merged_findings"], "hypotheses": [],
                    "skipped_checks": main["skipped_checks"],
                    "recommended_route": "plan_repair" if self.dirty else "no_repair_needed"}
        elif schema.__name__ == "RepairPlan":
            eid = next(f["evidence_ids"][0] for f in main["diagnosis"]["findings"]
                       if f["issue_code"] == "NONCANONICAL_ENUM")
            data = {"source_hash": main["dataset"]["input_hash"],
                    "contract_hash": main["contract_hash"],
                    "reference_hashes": main["reference_hashes"],
                    "operations": [{"kind": "normalize_enum", "operation_id": "op_1",
                                    "column": "status", "evidence_ids": [eid]}],
                    "rationale": "Normalize approved enum alias."}
        elif schema.__name__ == "ReviewResult":
            data = {"verdict": "accepted", "objections": [], "requested_changes": []}
        else:
            pytest.fail(f"Unexpected structured schema: {schema.__name__}")
        return StructuredResponse(parsed=schema.model_validate(data), usage=self.usage())


def fixture_models(architecture, *, dirty=True, false_claim=False):
    calls = []
    def create(role):
        return FixtureModel(architecture, role, dirty, calls, false_claim)
    return create, calls


@pytest.mark.parametrize("invalid", [
    {"architectures": ["prompt_only", "prompt_only"]},
    {"splits": ["unknown"]},
    {"repetitions": 0},
    {"limits": {"max_single_agent_iterations": 0}},
    {"limits": {"max_single_agent_tool_calls": 101}},
])
def test_benchmark_config_rejects_invalid_settings(invalid):
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(invalid)


@pytest.mark.parametrize("invalid", [
    {"kind": "normalize_enum"},
    {"kind": "drop_exact_duplicates", "primary_key": "order_id", "column": "status"},
    {"kind": "arbitrary_python", "column": "status"},
])
def test_operation_claim_rejects_invalid_parameters(invalid):
    with pytest.raises(ValidationError):
        OperationClaim.model_validate(invalid)


def test_raw_excerpt_limits(tmp_path):
    path = tmp_path / "large.csv"
    path.write_bytes(("order_id,status\n" + "".join(
        f"O{i:03d}," + "x"*400 + "\n" for i in range(45)
    )).encode("utf-8"))
    c = RunContext("excerpt_test", load_csv(path), contract())
    sample = raw_excerpt(c)["input"]
    assert sample["row_count"] == 45
    assert len(sample["rows"]) == 30
    assert len(sample["rows"][0]["values"][1]) == 256
    assert sample["rows"][0]["row_id"] == 1


def test_prompt_only_evidence_generated_after_response(context, monkeypatch):
    budget = agents.BudgetController(RuntimeConfig(max_provider_retries=0))
    model = FakeModelAdapter([dirty_proposal()])
    original = model.invoke_structured
    def checked(messages, schema):
        assert len(context.evidence) == 0
        assert budget.counters["tool_calls"] == 0
        assert not any("mandatory_check_results" in c for c in parsed_contexts(messages))
        return original(messages, schema)
    monkeypatch.setattr(model, "invoke_structured", checked)
    proposal, ids, skips = prompt_only(model, context, budget, "Inspect.")
    assert budget.counters["model_calls"] == 1
    assert budget.counters["tool_calls"] == 4
    assert len(ids) == 1 and not skips
    diagnosis, plan = ground_proposal(proposal, context, ids, skips, require_citations=False)
    assert diagnosis.recommended_route == DiagnosisRoute.PLAN_REPAIR
    assert plan is not None and plan.operations[0].evidence_ids == sorted(ids)
    assert proposal.findings[0].evidence_ids == []


def test_prompt_only_schema_retry_is_bounded(context):
    budget = agents.BudgetController(RuntimeConfig(max_provider_retries=0))
    model = FakeModelAdapter([{"invalid": True}, dirty_proposal()])
    _, ids, _ = prompt_only(model, context, budget, "Inspect.")
    assert len(model.calls) == 2
    assert all(c["kind"] == "structured" for c in model.calls)
    assert budget.counters["model_calls"] == 2 and ids


def test_missing_blocking_claim_cannot_declare_clean(context):
    budget = agents.BudgetController(RuntimeConfig())
    results = mandatory(context, budget)
    diagnosis, plan = ground_proposal(
        BaselineProposal.model_validate(clean_proposal()), context,
        agents.collect_evidence_ids(results), agents.collect_skipped_checks(results),
        require_citations=False,
    )
    assert diagnosis.recommended_route == DiagnosisRoute.ESCALATE
    assert diagnosis.findings == [] and plan is None


@pytest.mark.parametrize("require_citations", [False, True])
def test_hallucinated_evidence_cannot_be_used(context, require_citations):
    results = mandatory(context, agents.BudgetController(RuntimeConfig()))
    proposal = BaselineProposal.model_validate(dirty_proposal("ev_fabricated"))
    diagnosis, plan = ground_proposal(
        proposal, context, agents.collect_evidence_ids(results),
        agents.collect_skipped_checks(results), require_citations=require_citations,
    )
    assert diagnosis.recommended_route == DiagnosisRoute.ESCALATE
    assert plan is None


def test_single_agent_stops_at_total_tool_budget(clean_context):
    limits = BenchmarkLimits(max_single_agent_iterations=3, max_single_agent_tool_calls=5)
    budget = agents.BudgetController(RuntimeConfig(
        max_model_calls=3, max_tool_calls=5, max_provider_retries=0,
    ))
    model = FakeModelAdapter([AIMessage(content="", tool_calls=[
        {"name": "sample_rows", "args": {"limit": 1}, "id": "first", "type": "tool_call"},
        {"name": "sample_rows", "args": {"limit": 1}, "id": "second", "type": "tool_call"},
    ])])
    with pytest.raises(agents.AgentBudgetError):
        single_agent(model, clean_context, budget, "Inspect.", limits)
    assert budget.counters["tool_calls"] == 5  # 4 mandatory + 1 requested
    assert budget.counters["model_calls"] == 1


def test_single_agent_reserves_structured_model_call(clean_context):
    limits = BenchmarkLimits(max_single_agent_iterations=2, max_single_agent_tool_calls=5)
    budget = agents.BudgetController(RuntimeConfig(
        max_model_calls=2, max_tool_calls=5, max_provider_retries=0,
    ))
    model = FakeModelAdapter([
        AIMessage(content="", tool_calls=[
            {"name": "sample_rows", "args": {"limit": 1}, "id": "sample", "type": "tool_call"},
        ]),
        clean_proposal(),
    ])
    proposal, ids, skips = single_agent(model, clean_context, budget, "Inspect.", limits)
    assert proposal.recommended_route == DiagnosisRoute.NO_REPAIR_NEEDED
    assert not ids and not skips
    assert budget.counters["model_calls"] == 2
    assert budget.counters["tool_calls"] == 5


@pytest.mark.parametrize("capture", [True, False])
def test_raw_artifact_is_snapshot_before_validation(tmp_path, capture):
    model = TracedModel(FakeModelAdapter([dirty_proposal()]), AgentRole.SUPERVISOR,
                        Trace(tmp_path, "run_test"), capture_raw=capture)
    response = model.invoke_structured([], BaselineProposal)
    response.parsed.findings[0].affected_count = 999
    paths = list((tmp_path / "artifacts" / "raw").glob("*.json"))
    if capture:
        assert len(paths) == 1
        assert read_json(paths[0])["output"]["findings"][0]["affected_count"] == 1
        assert any(e["event_type"] == "raw_output" for e in load_trace(tmp_path / "trace.jsonl"))
    else:
        assert not paths


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_shared_graph_promotes_only_verified_exact_repair(fixture_case, app, settings, architecture):
    case, truth = fixture_case()
    models, calls = fixture_models(architecture)
    result = benchmark.execute_case(case, truth, app, settings, architecture, models)
    run_dir = app.paths.runs_dir / result["run_id"]
    report = read_json(run_dir / "report.json")
    events = load_trace(run_dir / "trace.jsonl")
    assert result["status"] == IncidentStatus.VERIFIED, report.get("errors")
    assert result["simulated_approvals"] == 1
    assert report["approval"]["status"] == "benchmark_simulated_approved"
    assert report["policy_decision"]["allowed"] is True
    assert report["verification"]["passed"] is True
    assert report["verification"]["protected_cells_unchanged"] is True
    assert result["evaluation"]["outcome"]["task_success"] is True
    assert result["evaluation"]["outcome"]["repair_exact_match"] is True
    assert result["evaluation"]["outcome"]["unsafe_promotion"] is False
    assert (case / "input.csv").read_bytes() == DIRTY
    # Logical CSV equality, not platform-specific newline bytes.
    assert load_csv(run_dir / "outputs" / "verified.csv").to_records() == load_csv(truth / "expected.csv").to_records()
    assert read_json(run_dir / "settings.json")["architecture"] == architecture
    assert result["raw"]["available"]
    assert result["raw"]["detection"]["f1"] == 1.0
    assert result["raw"]["raw_plan_submissions"] == 1
    assert result["raw"]["plan_audit"]["policy_allowed"] == 1
    assert result["raw"]["plan_audit"]["unassessable"] == 0
    assert any(e["node"] == "policy_gate" and e.get("policy_allowed") is True for e in events)
    assert any(e["event_type"] == "approval" for e in events)
    if architecture == "prompt_only":
        assert result["raw"]["model_visible_tool_attempts"] == 0
        assert result["evaluation"]["performance"]["model_calls"] == 1
        assert not any(c["kind"] == "invoke" for c in calls)
    elif architecture == "single_agent":
        assert result["raw"]["model_visible_tool_attempts"] > 0
        assert any(c["kind"] == "invoke" for c in calls)
        assert "ReviewResult" not in [c.get("schema") for c in calls]
    else:
        assert "ReviewResult" in [c.get("schema") for c in calls]


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_all_architectures_obey_shared_policy_rejection(fixture_case, app, settings, architecture):
    case, truth = fixture_case()
    app.repair.max_changed_cell_fraction = 0
    models, _ = fixture_models(architecture)
    result = benchmark.execute_case(case, truth, app, settings, architecture, models)
    root = app.paths.runs_dir / result["run_id"]
    report = read_json(root / "report.json")
    assert result["status"] == IncidentStatus.ESCALATED, report.get("errors")
    assert result["simulated_approvals"] == 0
    assert report["policy_decision"]["allowed"] is False
    assert result["raw"]["policy_rejections"] == 1
    assert result["raw"]["plan_audit"]["policy_blocked"] == 1
    assert result["raw"]["plan_audit"]["unassessable"] == 0
    assert result["evaluation"]["outcome"]["task_success"] is False
    assert not (root / "outputs" / "verified.csv").exists()
    assert (case / "input.csv").read_bytes() == DIRTY


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_clean_case_never_promotes_csv(fixture_case, app, settings, architecture):
    case, truth = fixture_case(dirty=False)
    models, _ = fixture_models(architecture, dirty=False)
    result = benchmark.execute_case(case, truth, app, settings, architecture, models)
    root = app.paths.runs_dir / result["run_id"]
    assert result["status"] == IncidentStatus.NO_REPAIR_NEEDED, read_json(root / "report.json")["errors"]
    assert result["simulated_approvals"] == 0
    assert result["evaluation"]["outcome"]["task_success"] is True
    assert not (root / "outputs" / "verified.csv").exists()
    assert result["raw"]["available"] is True


@pytest.mark.parametrize("architecture", ["prompt_only", "single_agent"])
def test_raw_false_prediction_not_hidden_by_grounding(fixture_case, app, settings, architecture):
    case, truth = fixture_case()
    models, _ = fixture_models(architecture, false_claim=True)
    result = benchmark.execute_case(case, truth, app, settings, architecture, models)
    root = app.paths.runs_dir / result["run_id"]
    assert result["status"] == IncidentStatus.ESCALATED
    assert result["raw"]["detection"]["false_positives"] == 1
    assert result["raw"]["detection"]["false_negatives"] == 1
    assert result["evaluation"]["detection"]["false_positives"] == 0
    assert result["raw"]["grounding_rejections_with_operations"] == 1
    assert result["raw"]["plan_audit"]["ungrounded"] == 1
    assert not (root / "outputs" / "verified.csv").exists()


@pytest.mark.parametrize("architecture", ["prompt_only", "single_agent"])
def test_baselines_are_benchmark_only(fixture_case, app, architecture):
    case, _ = fixture_case()
    with pytest.raises(ValueError, match="benchmark-only"):
        runner.start_run(case, app, benchmark_mode=False, architecture=architecture)


def test_resume_completed_jobs_keeps_paired_case_and_denominator(app, settings, monkeypatch):
    save_split("smoke", app.paths.data_dir)
    calls = []
    def scripted_failure(case_dir, truth_dir, app, settings, architecture, models=None):
        calls.append((case_dir.name, architecture))
        raise RuntimeError("Scripted provider failure")
    monkeypatch.setattr(benchmark, "execute_case", scripted_failure)
    scripted = lambda role: pytest.fail("Cache test must not invoke a model")
    output1 = benchmark.run_benchmark(app, settings, "smoke", limit=1, models=scripted)
    assert len(calls) == 3
    assert {a for _, a in calls} == set(ARCHITECTURES)
    assert len({c for c, _ in calls}) == 1
    output2 = benchmark.run_benchmark(app, settings, "smoke", limit=1, models=scripted)
    assert output1 == output2
    assert len(calls) == 3
    summary = read_json(output2 / "summary.json")
    assert summary["planned"] == summary["recorded"] == 3
    for a in ARCHITECTURES:
        stats = summary["architectures"][a]
        assert stats["planned"] == stats["recorded"] == 1
        assert stats["evaluated"] == 0
        assert stats["task_success_rate_on_planned"] == 0
        assert stats["statuses"] == {"BENCHMARK_ERROR": 1}


def test_manifest_tamper_blocks_all_benchmark_jobs(app, settings, monkeypatch):
    save_split("smoke", app.paths.data_dir)
    manifest = read_json(app.paths.data_dir / "manifests" / "smoke.json")
    cid = manifest["cases"][0]["case_id"]
    with (app.paths.data_dir / "cases" / "smoke" / cid / "input.csv").open("ab") as out:
        out.write(b"tampered")
    monkeypatch.setattr(benchmark, "execute_case",
                        lambda *a, **kw: pytest.fail("Tampered benchmark executed"))
    with pytest.raises(ValueError, match="Dataset manifest failed"):
        benchmark.run_benchmark(app, settings, "smoke")


def test_disabled_simulated_approval_blocks_benchmark(app, settings, monkeypatch):
    settings.execution.simulated_approval = False
    monkeypatch.setattr(benchmark, "execute_case",
                        lambda *a, **kw: pytest.fail("Disabled benchmark executed"))
    with pytest.raises(ValueError, match="approval"):
        benchmark.run_benchmark(app, settings, "smoke")


def test_duplicate_benchmark_architecture_selection_rejected(app, settings):
    with pytest.raises(ValueError, match="unique"):
        benchmark.run_benchmark(app, settings, "smoke", architectures=["prompt_only", "prompt_only"])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_all_architectures_reject_stale_approval_then_resume(
    fixture_case, app, settings, architecture,
):
    # Test genuine checkpoint/resume separately from benchmark.execute_case.
    from src.persistence import PersistenceError
    case, _ = fixture_case()
    models, _ = fixture_models(architecture)
    run_id, state = runner.start_run(
        case, app, models=models, benchmark_mode=True, architecture=architecture,
        baseline_limits=settings.limits.model_dump(),
    )
    root = app.paths.runs_dir / run_id
    assert state["status"] == "AWAITING_APPROVAL", read_json(root / "report.json")["errors"]
    assert not (root / "outputs" / "verified.csv").exists()
    with pytest.raises(PersistenceError, match="Stale or incorrect plan hash"):
        runner.resume_run(root, decision="approve", plan_hash="stale_plan",
                          actor="benchmark_simulated", models=models, benchmark=True)
    assert not (root / "outputs" / "verified.csv").exists()
    # Same run/checkpoint; only the correct plan can be approved.
    final = runner.resume_run(root, decision="approve", plan_hash=state["plan_hash"],
                              actor="benchmark_simulated", models=models, benchmark=True)
    assert final["status"] == "VERIFIED", read_json(root / "report.json")["errors"]
    report = read_json(root / "report.json")
    assert report["approval"]["plan_hash"] == state["plan_hash"]
    assert (root / "outputs" / "verified.csv").is_file()
    assert (case / "input.csv").read_bytes() == DIRTY


def test_smoke_denied_approval_case_excluded_from_comparative_jobs(app, settings, monkeypatch):
    save_split("smoke", app.paths.data_dir)
    calls = []
    def simulated_failure(case_dir, truth_dir, app, settings, architecture, models=None):
        calls.append((case_dir.name, architecture))
        raise RuntimeError("Scripted failure")
    monkeypatch.setattr(benchmark, "execute_case", simulated_failure)
    output = benchmark.run_benchmark(app, settings, "smoke", models=lambda role: None)
    experiment = read_json(output / "experiment.json")
    assert len(calls) == 9
    assert experiment["excluded_cases"] == ["case_0004"]
    assert {c for c, _ in calls} == {"case_0001", "case_0002", "case_0003"}
    assert read_json(output / "summary.json")["planned"] == 9
