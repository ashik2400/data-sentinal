from datetime import datetime, timezone

import pytest

from pydantic import TypeAdapter, ValidationError

from src.contracts import (
    Approval,
    ColumnRule,
    DatasetContract,
    DatasetProfile,
    Evidence,
    Finding,
    IncidentReport,
    PolicyDecision,
    PreviewChanges,
    ReferenceRule,
    RepairOperation,
    RepairPlan,
    RepairPolicy,
    ReviewResult,
    VerificationResult,
)

@pytest.fixture
def contract_data():
    return {
        "dataset_name": "orders",
        "primary_key": "order_id",
        "columns": {
            "order_id": {
                "type": "string",
                "nullable": False,
            },
            "customer_id": {
                "type": "string",
                "aliases": ["customerId"],
            },
            "quantity": {
                "type": "integer",
                "min": 1,
            },
            "region": {
                "type": "string",
            },
        },
        "references": [
            {
                "id": "customers",
                "local_key": "customer_id",
                "reference_key": "customer_id",
                "field_map": {
                    "region": "region",
                },
            }
        ],
    }


@pytest.fixture
def plan_data():
    return {
        "source_hash": "source_abc",
        "contract_hash": "contract_xyz",
        "reference_hashes": {},
        "operations": [
            {
                "kind": "normalize_date",
                "operation_id": "op1",
                "column": "order_date",
                "evidence_ids": ["ev1"],
            }
        ],
        "rationale": "Normalize noncanonical dates",
    }


@pytest.fixture
def preview():
    return PreviewChanges(
        original_row_count=100,
        original_column_count=5,
        candidate_row_count=90,
        removed_rows=10,
        changed_cells=50,
        renamed_columns=1,
    )

def test_valid_integer_rule():
    rule = ColumnRule(
        type="integer",
        min=1,
        max=100,
    )

    assert rule.min == 1
    assert rule.max == 100


@pytest.mark.parametrize(
    "data",
    [
        {
            "type": "integer",
            "min": 100,
            "max": 1,
        },
        {
            "type": "string",
            "min": 1,
        },
        {
            "type": "unknown",
        },
        {
            "type": "string",
            "aliases": ["id", "id"],
        },
        {
            "type": "string",
            "enum": [],
        },
        {
            "type": "string",
            "enum": ["ship", "SHIP"],
            "case_insensitive": True,
        },
        {
            "type": "string",
            "enum": ["pending", "shipped"],
            "enum_aliases": {
                "ship": "unknown",
            },
        },
        {
            "type": "date",
        },
        {
            "type": "date",
            "canonical_format": "%Y-%m-%d",
            "accepted_formats": ["%d/%m/%Y"],
        },
        {
            "type": "string",
            "unexpected_field": True,
        },
    ],
)
def test_invalid_column_rules(data):

    with pytest.raises(ValidationError):
        ColumnRule.model_validate(data)


def test_valid_date_rule():

    rule = ColumnRule(
        type="date",
        canonical_format="%Y-%m-%d",
        accepted_formats=[
            "%Y-%m-%d",
            "%d/%m/%Y",
        ],
    )

    assert rule.canonical_format == "%Y-%m-%d"

def test_valid_dataset_contract(contract_data):

    contract = DatasetContract.model_validate(
        contract_data
    )

    assert contract.dataset_name == "orders"
    assert contract.primary_key == "order_id"
    assert len(contract.columns) == 4
    assert len(contract.references) == 1


def test_missing_primary_key(contract_data):

    contract_data["primary_key"] = "unknown"

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_nullable_primary_key(contract_data):

    contract_data["columns"]["order_id"]["nullable"] = True

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_numeric_primary_key(contract_data):

    contract_data["columns"]["order_id"]["type"] = "integer"

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_ambiguous_column_alias(contract_data):

    contract_data["columns"]["region"]["aliases"] = [
        "customerId"
    ]

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_alias_conflicts_with_column(contract_data):

    contract_data["columns"]["region"]["aliases"] = [
        "order_id"
    ]

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_duplicate_reference_id(contract_data):

    contract_data["references"].append(
        contract_data["references"][0].copy()
    )

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_unknown_reference_key(contract_data):

    contract_data["references"][0]["local_key"] = "unknown"

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_reference_modifies_primary_key(contract_data):

    contract_data["references"][0]["field_map"] = {
        "order_id": "customer_id"
    }

    with pytest.raises(ValidationError):
        DatasetContract.model_validate(contract_data)


def test_reference_modifies_lookup_key():

    with pytest.raises(ValidationError):
        ReferenceRule(
            id="customers",
            local_key="customer_id",
            reference_key="customer_id",
            field_map={
                "customer_id": "replacement_id"
            },
        )


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.1, 2.0],
)
def test_invalid_repair_policy(fraction):

    with pytest.raises(ValidationError):
        RepairPolicy(
            max_drop_fraction=fraction
        )

def test_valid_evidence():

    evidence = Evidence(
        evidence_id="ev1",
        tool_name="check_duplicates",
        input_hash="abc",
        issue_code="EXACT_DUPLICATE",
        column="order_id",
        row_ids_sample=[1, 2],
        affected_count=2,
    )

    assert evidence.affected_count == 2


@pytest.mark.parametrize(
    "row_ids,count",
    [
        ([0], 1),
        ([-1], 1),
        ([1, 1], 2),
        ([1, 2, 3], 2),
    ],
)
def test_invalid_evidence_rows(row_ids, count):

    with pytest.raises(ValidationError):

        Evidence(
            evidence_id="ev1",
            tool_name="check_duplicates",
            input_hash="abc",
            issue_code="EXACT_DUPLICATE",
            row_ids_sample=row_ids,
            affected_count=count,
        )


def test_finding_requires_evidence():

    with pytest.raises(ValidationError):

        Finding(
            issue_code="INVALID_TYPE",
            severity="ERROR",
            evidence_ids=[],
            affected_count=1,
            explanation="Invalid integer",
            repairability="unrepairable",
        )


def test_inconsistent_dataset_profile():

    with pytest.raises(ValidationError):

        DatasetProfile(
            dataset_name="orders",
            input_hash="abc",
            row_count=100,
            column_count=2,
            columns={},
        )

@pytest.mark.parametrize(
    "kind,fields",
    [
        (
            "rename_column",
            {"source": "customerId", "target": "customer_id"},
        ),
        (
            "drop_exact_duplicates",
            {"primary_key": "order_id"},
        ),
        (
            "normalize_date",
            {"column": "order_date"},
        ),
        (
            "normalize_enum",
            {"column": "status"},
        ),
        (
            "normalize_numeric",
            {"column": "quantity"},
        ),
        (
            "fill_from_reference",
            {"reference_id": "customers", "column": "region"},
        ),
    ],
)
def test_supported_repair_operations(kind, fields):

    adapter = TypeAdapter(RepairOperation)

    operation = adapter.validate_python(
        {
            "kind": kind,
            "operation_id": "op1",
            "evidence_ids": ["ev1"],
            **fields,
        }
    )

    assert operation.kind == kind


def test_unsupported_repair_operation():

    adapter = TypeAdapter(RepairOperation)

    with pytest.raises(ValidationError):

        adapter.validate_python(
            {
                "kind": "delete_all_rows",
                "operation_id": "op1",
                "evidence_ids": ["ev1"],
            }
        )


def test_repair_operation_extra_fields():

    adapter = TypeAdapter(RepairOperation)

    with pytest.raises(ValidationError):

        adapter.validate_python(
            {
                "kind": "normalize_date",
                "operation_id": "op1",
                "evidence_ids": ["ev1"],
                "column": "order_date",
                "python_code": "arbitrary code",
            }
        )


def test_valid_repair_plan(plan_data):

    plan = RepairPlan.model_validate(plan_data)

    assert len(plan.operations) == 1
    assert len(plan.plan_hash) == 64


def test_plan_hash_deterministic(plan_data):

    first = RepairPlan.model_validate(plan_data)
    second = RepairPlan.model_validate(plan_data)

    assert first.plan_hash == second.plan_hash


def test_plan_hash_changes_after_modification(plan_data):

    plan = RepairPlan.model_validate(plan_data)

    original_hash = plan.plan_hash

    plan.rationale = "Modified repair rationale"

    assert plan.plan_hash != original_hash


def test_duplicate_operation_id(plan_data):

    plan_data["operations"].append(
        {
            "kind": "normalize_enum",
            "operation_id": "op1",
            "column": "status",
            "evidence_ids": ["ev2"],
        }
    )

    with pytest.raises(ValidationError):
        RepairPlan.model_validate(plan_data)


def test_invalid_operation_order(plan_data):

    plan_data["operations"].append(
        {
            "kind": "drop_exact_duplicates",
            "operation_id": "op2",
            "primary_key": "order_id",
            "evidence_ids": ["ev2"],
        }
    )

    with pytest.raises(ValidationError):
        RepairPlan.model_validate(plan_data)

def test_accepted_review():

    review = ReviewResult(
        verdict="accepted"
    )

    assert review.verdict == "accepted"


def test_revision_requires_changes():

    with pytest.raises(ValidationError):
        ReviewResult(verdict="revise")


def test_escalation_requires_objections():

    with pytest.raises(ValidationError):
        ReviewResult(verdict="escalate")


def test_preview_fractions(preview):

    assert preview.drop_fraction == pytest.approx(0.1)

    assert preview.changed_cell_fraction == pytest.approx(
        0.1
    )


def test_invalid_preview():

    with pytest.raises(ValidationError):

        PreviewChanges(
            original_row_count=100,
            original_column_count=5,
            candidate_row_count=90,
            removed_rows=5,
            changed_cells=0,
            renamed_columns=0,
        )


def test_allowed_policy_decision(preview):

    decision = PolicyDecision(
        allowed=True,
        preview_changes=preview,
        plan_hash="abc",
        candidate_hash="xyz",
    )

    assert decision.allowed is True


def test_allowed_policy_requires_preview():

    with pytest.raises(ValidationError):

        PolicyDecision(
            allowed=True,
            plan_hash="abc",
        )


def test_rejected_policy_requires_violations():

    with pytest.raises(ValidationError):

        PolicyDecision(
            allowed=False,
            plan_hash="abc",
        )


def test_valid_approval():

    approval = Approval(
        status="approved",
        plan_hash="abc",
        source_hash="source",
        contract_hash="contract",
        preview_hash="preview",
        timestamp=datetime.now(timezone.utc),
        actor="human",
    )

    assert approval.status == "approved"


def test_approval_requires_timezone():

    with pytest.raises(ValidationError):

        Approval(
            status="approved",
            plan_hash="abc",
            source_hash="source",
            contract_hash="contract",
            preview_hash="preview",
            timestamp=datetime(2026, 1, 1),
            actor="human",
        )

def test_successful_verification(preview):

    result = VerificationResult(
        passed=True,
        violations_before={
            "EXACT_DUPLICATE": 10
        },
        violations_after={
            "EXACT_DUPLICATE": 0
        },
        change_counts=preview,
        protected_cells_unchanged=True,
        output_hash="xyz",
        reason="Verification passed",
    )

    assert result.passed is True


def test_protected_cell_violation(preview):

    with pytest.raises(ValidationError):

        VerificationResult(
            passed=True,
            change_counts=preview,
            protected_cells_unchanged=False,
            output_hash="xyz",
            reason="Invalid verification",
        )


def test_no_repair_incident():

    report = IncidentReport(
        run_id="run1",
        case_id="case1",
        status="NO_REPAIR_NEEDED",
    )

    assert report.status == "NO_REPAIR_NEEDED"


def test_verified_incident_requires_plan():

    with pytest.raises(ValidationError):

        IncidentReport(
            run_id="run1",
            case_id="case1",
            status="VERIFIED",
        )


def test_error_incident_requires_details():

    with pytest.raises(ValidationError):

        IncidentReport(
            run_id="run1",
            case_id="case1",
            status="ERROR",
        )


def test_verified_incident_hash_binding(plan_data, preview):

    plan = RepairPlan.model_validate(plan_data)

    policy = PolicyDecision(
        allowed=True,
        preview_changes=preview,
        plan_hash=plan.plan_hash,
        candidate_hash="candidate",
    )

    approval = Approval(
        status="approved",
        plan_hash=plan.plan_hash,
        source_hash=plan.source_hash,
        contract_hash=plan.contract_hash,
        reference_hashes=plan.reference_hashes,
        preview_hash="candidate",
        timestamp=datetime.now(timezone.utc),
        actor="human",
    )

    verification = VerificationResult(
        passed=True,
        change_counts=preview,
        protected_cells_unchanged=True,
        output_hash="candidate",
        reason="All checks passed",
    )

    report_data = {
        "run_id": "run1",
        "case_id": "case1",
        "status": "VERIFIED",
        "plan": plan,
        "policy_decision": policy,
        "approval": approval,
        "verification": verification,
    }

    report = IncidentReport(**report_data)

    assert report.status == "VERIFIED"

    approval.preview_hash = "modified_candidate"

    with pytest.raises(ValidationError):
        IncidentReport(**report_data)

