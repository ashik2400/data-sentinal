import pytest
from src.contracts import DatasetContract, RepairPlan, NormalizeEnum, DropExactDuplicates, ApprovalStatus
from src.config import RepairConfig
from src.data_io import load_csv, contract_hash
from src.tools import RunContext, execute_tool
from src.repair import (WorkingDataset, ChangeLedger, CellChange, calculate_impact, preview_plan, create_approval, validate_approval, verify_repair, RepairPolicyError, RepairVerificationError, verify_operation_semantics)

@pytest.fixture
def repair_context(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("order_id,status\nO001,SHIP\nO002,pending\nO003,delivered\nO003,delivered\n", encoding="utf-8")
    contract = DatasetContract(dataset_name="orders", primary_key="order_id", columns={"order_id": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "shipped", "delivered"], "enum_aliases": {"ship": "shipped"}, "case_insensitive": True}})
    return RunContext(run_id="repair_test", dataset=load_csv(path), contract=contract)

@pytest.fixture
def valid_repair_plan(repair_context):
    duplicates = execute_tool(repair_context, "check_duplicates")
    schema = execute_tool(repair_context, "validate_schema")
    return RepairPlan(source_hash=repair_context.dataset.source_hash, contract_hash=contract_hash(repair_context.contract), operations=[DropExactDuplicates(kind="drop_exact_duplicates", operation_id="op_001", evidence_ids=duplicates["evidence_ids"], primary_key="order_id"), NormalizeEnum(kind="normalize_enum", operation_id="op_002", evidence_ids=schema["evidence_ids"], column="status")], rationale="Remove exact duplicates and normalize status.")

@pytest.fixture
def approved_preview(
    repair_context,
    valid_repair_plan,
):

    preview = preview_plan(
        valid_repair_plan,
        repair_context,
    )

    assert preview.decision.allowed, (
        preview.decision.violations
    )

    approval = create_approval(
        valid_repair_plan,
        preview,
        actor="test_user",
        status=ApprovalStatus.APPROVED,
    )

    return preview, approval

def test_valid_approval(
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    validate_approval(
        approval,
        valid_repair_plan,
        preview,
    )

    assert approval.preview_hash == (
        preview.decision.candidate_hash
    )

def test_rejected_approval(
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    rejected = approval.model_copy(
        update={
            "status": ApprovalStatus.REJECTED
        }
    )

    with pytest.raises(RepairPolicyError):

        validate_approval(
            rejected,
            valid_repair_plan,
            preview,
        )

def test_modified_plan_after_approval(
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    modified_plan = valid_repair_plan.model_copy(
        update={
            "rationale": "Modified after approval"
        }
    )

    with pytest.raises(RepairPolicyError):

        validate_approval(
            approval,
            modified_plan,
            preview,
        )

@pytest.mark.parametrize(
    "field,value",
    [
        ("plan_hash", "invalid"),
        ("source_hash", "invalid"),
        ("contract_hash", "invalid"),
        ("preview_hash", "invalid"),
        ("reference_hashes", {"fake": "invalid"}),
    ],
)
def test_approval_hash_tampering(
    field,
    value,
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    tampered = approval.model_copy(
        update={field: value}
    )

    with pytest.raises(RepairPolicyError):

        validate_approval(
            tampered,
            valid_repair_plan,
            preview,
        )

def test_simulated_approval_blocked(
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    simulated = approval.model_copy(
        update={
            "status": (
                ApprovalStatus
                .BENCHMARK_SIMULATED_APPROVED
            )
        }
    )

    with pytest.raises(RepairPolicyError):

        validate_approval(
            simulated,
            valid_repair_plan,
            preview,
        )


def test_simulated_approval_benchmark(
    valid_repair_plan,
    approved_preview,
):

    preview, approval = approved_preview

    simulated = approval.model_copy(
        update={
            "status": (
                ApprovalStatus
                .BENCHMARK_SIMULATED_APPROVED
            )
        }
    )

    validate_approval(
        simulated,
        valid_repair_plan,
        preview,
        benchmark_mode=True,
    )

def test_independent_verification(
    repair_context,
    valid_repair_plan,
    approved_preview,
):

    preview, _ = approved_preview

    result = verify_repair(
        valid_repair_plan,
        repair_context,
        preview.candidate,
        preview.ledger,
    )

    assert result.passed, result.reason

    assert result.protected_cells_unchanged

    assert result.output_hash == (
        preview.decision.candidate_hash
    )

from dataclasses import replace
from copy import deepcopy


def test_unauthorized_enum_change(
    repair_context,
    valid_repair_plan,
    approved_preview,
):

    preview, _ = approved_preview

    working = WorkingDataset.from_snapshot(
        preview.candidate
    )

    ledger = deepcopy(preview.ledger)

    # Replace the correct value with another
    # valid but unauthorized enum value.
    working.rows[1]["status"] = "delivered"

    ledger.cell_changes[0] = replace(
        ledger.cell_changes[0],
        new_value="delivered",
    )

    candidate = working.to_snapshot()

    with pytest.raises(RepairVerificationError):

        verify_operation_semantics(
            valid_repair_plan,
            repair_context,
            candidate,
            ledger,
        )

def test_primary_key_tampering(
    repair_context,
    valid_repair_plan,
    approved_preview,
):

    preview, _ = approved_preview

    working = WorkingDataset.from_snapshot(
        preview.candidate
    )

    working.rows[1]["order_id"] = "O999"

    result = verify_repair(
        valid_repair_plan,
        repair_context,
        working.to_snapshot(),
        preview.ledger,
    )

    assert not result.passed

    assert not result.protected_cells_unchanged

def test_source_changed_after_preview(
    repair_context,
    valid_repair_plan,
    approved_preview,
):

    path = repair_context.dataset.source_path

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write("O999,pending\n")

    result = preview_plan(
        valid_repair_plan,
        repair_context,
    )

    assert not result.decision.allowed

    assert result.candidate is None
