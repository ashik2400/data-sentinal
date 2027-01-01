"""Offline regressions for specialist output coverage and validation diagnostics."""
from __future__ import annotations

import json

import pytest

from src import agents
from src.config import RuntimeConfig
from src.contracts import Finding
from src.data_io import freeze_inputs
from src.generate_data import save_split
from src.graph import TracedModel
from src.metrics import load_trace
from src.model import FakeModelAdapter
from src.persistence import Trace
from src.prompts import AgentRole
from src.tools import RunContext


class RecordingModel(FakeModelAdapter):
    def __init__(self, responses):
        super().__init__(responses)
        self.structured_prompts = []

    def invoke_structured(self, messages, schema):
        self.structured_prompts.append([message.content for message in messages])
        return super().invoke_structured(messages, schema)


@pytest.fixture
def observed(tmp_path):
    data = tmp_path / "data"
    save_split("smoke", data)
    case = data / "cases" / "smoke" / "case_0002"
    frozen = freeze_inputs(case / "input.csv", case / "contract.json",
                           {"customers": case / "customers.csv"},
                           base_dir=tmp_path / "runs")
    context = RunContext.from_frozen(frozen)
    budget = agents.BudgetController(RuntimeConfig(max_provider_retries=0))
    results = agents.run_mandatory_checks(AgentRole.SCHEMA, context, budget)
    assert all(result["ok"] for result in results)
    ids = agents.collect_evidence_ids(results)
    ledger = agents.specialist_evidence_ledger(context.evidence, ids)
    assert len(ledger) == 4
    overlapping = [entry for entry in ledger
                   if entry["issue_code"] == "NULL_REQUIRED"
                   and entry["column"] == "region"]
    assert len(overlapping) == 2
    assert {entry["tool_name"] for entry in overlapping} == {
        "check_business_rules", "check_reference"
    }
    findings = [
        Finding(issue_code=entry["issue_code"], severity=entry["severity"],
                evidence_ids=[entry["evidence_id"]],
                affected_count=entry["affected_count"],
                explanation="Observed by the listed deterministic check.",
                repairability="uncertain")
        for entry in ledger
    ]
    complete = agents.SpecialistResult(findings=findings, summary="All evidence.")
    missing_id = overlapping[0]["evidence_id"]
    incomplete = complete.model_copy(update={
        "findings": [f for f in findings if f.evidence_ids != [missing_id]]
    })
    return context, budget, results, ids, ledger, complete, incomplete, missing_id, frozen.paths.root


def invoke(observed, responses, model_cls=RecordingModel):
    context, budget, results, ids, _, _, _, _, root = observed
    scripted = model_cls(["Ready for structured output.", *responses])
    traced = TracedModel(scripted, AgentRole.SCHEMA,
                         Trace(root, context.run_id), capture_raw=True,
                         evidence_scope=lambda: sorted(ids))
    public = agents.build_public_context(context)
    public["mandatory_check_results"] = results

    def run():
        return agents.run_agent(
            role=AgentRole.SCHEMA, model=traced, context=context, budget=budget,
            public_context=public, output_schema=agents.SpecialistResult,
            initial_evidence_ids=ids,
            output_validator=lambda output, allowed: agents.validate_specialist_result(
                output, context.evidence, allowed),
        )
    return run, scripted


def test_specialist_ledger_retries_omitted_overlapping_evidence(observed):
    context, budget, _, ids, ledger, complete, incomplete, missing_id, root = observed
    run, model = invoke(observed, [incomplete, complete])
    result = run()
    assert result.output == complete
    assert set(result.evidence_ids) == ids
    first_prompt = model.structured_prompts[0][-1]
    assert "Do not merge or omit distinct evidence IDs" in first_prompt
    assert json.loads(first_prompt.split("Required evidence ledger: ", 1)[1]) == ledger
    correction = model.structured_prompts[1][-1]
    assert missing_id in correction
    assert "missing_evidence_ids" in correction
    events = load_trace(root / "trace.jsonl")
    failures = [event for event in events if event["event_type"] == "agent_validation_failure"]
    assert len(failures) == 1
    assert failures[0]["role"] == AgentRole.SCHEMA.value
    assert failures[0]["attempt"] == 1
    assert failures[0]["error_type"] == "EvidenceValidationError"
    assert failures[0]["discrepancies"]["missing_evidence_ids"] == [missing_id]
    raw = [event for event in events if event["event_type"] == "raw_output"]
    assert len(raw) == 2
    assert all(event["schema"] == "SpecialistResult" for event in raw)
    assert json.loads((root / raw[0]["artifact"]).read_text(encoding="utf-8"))["output"] == incomplete.model_dump(mode="json")
    assert budget.snapshot()["model_calls"] == 3
    assert budget.snapshot()["failed_model_calls"] == 0


def test_incomplete_specialist_still_fails_after_two_attempts(observed):
    _, budget, _, _, _, _, incomplete, missing_id, root = observed
    run, model = invoke(observed, [incomplete, incomplete])
    with pytest.raises(agents.AgentOutputError) as exc:
        run()
    assert isinstance(exc.value.__cause__, agents.EvidenceValidationError)
    failures = [event for event in load_trace(root / "trace.jsonl")
                if event["event_type"] == "agent_validation_failure"]
    assert [event["attempt"] for event in failures] == [1, 2]
    assert all(event["discrepancies"]["missing_evidence_ids"] == [missing_id]
               for event in failures)
    assert budget.snapshot()["model_calls"] == 3
    assert budget.snapshot()["failed_model_calls"] == 0
    assert model.remaining_responses == 0


def test_discrepancies_use_trusted_metadata_not_untrusted_ids(observed):
    context, _, _, ids, ledger, complete, _, _, _ = observed
    first, second, third, fourth = complete.findings
    wrong = first.model_copy(update={"affected_count": first.affected_count + 10})
    unknown = second.model_copy(update={"evidence_ids": ["untrusted_id"]})
    merged = third.model_copy(update={"evidence_ids": third.evidence_ids + fourth.evidence_ids})
    invalid = agents.SpecialistResult(
        findings=[wrong, wrong, unknown, merged], summary="Invalid result")
    diff = agents.specialist_discrepancies(invalid, ledger)
    assert diff["duplicate_evidence_ids"] == first.evidence_ids
    assert diff["missing_evidence_ids"] == sorted(ids - set(first.evidence_ids))
    assert diff["invalid_finding_positions"] == [3, 4]
    assert all(item["required"] == {"affected_count": first.affected_count}
               for item in diff["metadata_mismatches"])
    assert "untrusted_id" not in json.dumps(diff)
    with pytest.raises(agents.EvidenceValidationError):
        agents.validate_specialist_result(invalid, context.evidence, ids)
