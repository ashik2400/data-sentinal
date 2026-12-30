from __future__ import annotations

import hashlib
import json

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

class ColumnType(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    DECIMAL = "decimal"
    DATE = "date"

class IssueCode(StrEnum):
    MISSING_COLUMN = "MISSING_COLUMN"
    EXTRA_COLUMN = "EXTRA_COLUMN"

    NULL_REQUIRED = "NULL_REQUIRED"

    EXACT_DUPLICATE = "EXACT_DUPLICATE"
    CONFLICTING_DUPLICATE = "CONFLICTING_DUPLICATE"

    INVALID_TYPE = "INVALID_TYPE"

    NONCANONICAL_DATE = "NONCANONICAL_DATE"
    INVALID_DATE = "INVALID_DATE"

    NONCANONICAL_ENUM = "NONCANONICAL_ENUM"
    INVALID_ENUM = "INVALID_ENUM"

    OUT_OF_RANGE = "OUT_OF_RANGE"

    REFERENCE_MISMATCH = "REFERENCE_MISMATCH"
    REFERENCE_UNRESOLVED = "REFERENCE_UNRESOLVED"

    STATISTICAL_OUTLIER = "STATISTICAL_OUTLIER"

class Severity(StrEnum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class Repairability(StrEnum):
    REPAIRABLE = "repairable"
    UNREPAIRABLE = "unrepairable"
    UNCERTAIN = "uncertain"

class IncidentStatus(StrEnum):
    NO_REPAIR_NEEDED = "NO_REPAIR_NEEDED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    VERIFIED = "VERIFIED"
    ESCALATED = "ESCALATED"
    REJECTED = "REJECTED"
    ERROR = "ERROR"

class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )

class ColumnRule(StrictModel):
    type: ColumnType
    nullable: bool = False

    aliases: list[str] = Field(default_factory=list)
    null_tokens: list[str] = Field(default_factory=list)

    min: Decimal | None = None
    max: Decimal | None = None

    enum: list[str] | None = None
    enum_aliases: dict[str, str] = Field(
        default_factory=dict
    )
    case_insensitive: bool = False

    canonical_format: str | None = None
    accepted_formats: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_rule(self) -> ColumnRule:

        # Numeric bounds
        if self.min is not None or self.max is not None:
            if self.type not in (
                ColumnType.INTEGER,
                ColumnType.DECIMAL,
            ):
                raise ValueError(
                    "Numeric bounds require a numeric column"
                )

        if self.min is not None and self.max is not None:
            if self.min > self.max:
                raise ValueError(
                    "Minimum cannot exceed maximum"
                )

        # Column aliases
        if len(self.aliases) != len(set(self.aliases)):
            raise ValueError("Duplicate column aliases")

        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("Column aliases cannot be empty")

        # Enum rules
        if self.enum is not None:
            if self.type != ColumnType.STRING:
                raise ValueError(
                    "Enum rules require a string column"
                )

            if not self.enum:
                raise ValueError("Enum cannot be empty")

            normalized = [
                value.casefold()
                if self.case_insensitive
                else value
                for value in self.enum
            ]

            if len(normalized) != len(set(normalized)):
                raise ValueError("Duplicate enum values")

        if self.enum_aliases and self.enum is None:
            raise ValueError("Enum aliases require an enum")

        seen_aliases: dict[str, str] = {}

        for alias, target in self.enum_aliases.items():
            if target not in (self.enum or []):
                raise ValueError(
                    f"Invalid enum alias target: {target}"
                )

            key = (
                alias.casefold()
                if self.case_insensitive
                else alias
            )

            if key in seen_aliases:
                raise ValueError(
                    f"Duplicate enum alias: {alias}"
                )

            seen_aliases[key] = target

            for canonical in self.enum or []:
                canonical_key = (
                    canonical.casefold()
                    if self.case_insensitive
                    else canonical
                )

                if key == canonical_key and target != canonical:
                    raise ValueError(
                        f"Ambiguous enum alias: {alias}"
                    )

        # Date rules
        if self.type == ColumnType.DATE:
            if not self.canonical_format:
                raise ValueError(
                    "Date columns require a canonical format"
                )

            if self.canonical_format not in self.accepted_formats:
                raise ValueError(
                    "Canonical format must be an accepted format"
                )

        elif self.canonical_format or self.accepted_formats:
            raise ValueError(
                "Date formats require a date column"
            )

        return self


status_rule = ColumnRule(
    type="string",
    nullable=False,
    enum=[
        "pending",
        "shipped",
        "delivered",
        "cancelled",
    ],
    enum_aliases={
        "ship": "shipped",
    },
    case_insensitive=True,
)

date_rule = ColumnRule(
    type="date",
    nullable=False,
    canonical_format="%Y-%m-%d",
    accepted_formats=[
        "%Y-%m-%d",
        "%d/%m/%Y",
    ],
)

class ReferenceRule(StrictModel):
    id: str = Field(min_length=1)

    local_key: str = Field(min_length=1)
    reference_key: str = Field(min_length=1)

    field_map: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_reference(self) -> ReferenceRule:

        names = [
            self.id,
            self.local_key,
            self.reference_key,
            *self.field_map.keys(),
            *self.field_map.values(),
        ]

        if any(not name.strip() for name in names):
            raise ValueError(
                "Reference identifiers cannot be blank"
            )

        if self.local_key in self.field_map:
            raise ValueError(
                "Reference mapping cannot modify its lookup key"
            )

        return self

class RepairPolicy(StrictModel):
    allow_exact_deduplication: bool = True
    allow_reference_fill: bool = True

    max_drop_fraction: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
    )

    max_changed_cell_fraction: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

class DatasetContract(StrictModel):
    contract_version: Literal["1"] = "1"

    dataset_name: str = Field(min_length=1)
    primary_key: str = Field(min_length=1)

    allow_extra_columns: bool = False

    columns: dict[str, ColumnRule] = Field(
        min_length=1
    )

    references: list[ReferenceRule] = Field(
        default_factory=list
    )

    repair_policy: RepairPolicy = Field(
        default_factory=RepairPolicy
    )

    @model_validator(mode="after")
    def validate_contract(self) -> DatasetContract:

        # 1. Validate dataset and column names
        if not self.dataset_name.strip():
            raise ValueError("Dataset name cannot be blank")

        if any(not name.strip() for name in self.columns):
            raise ValueError("Column names cannot be blank")

        # 2. Validate primary key
        if self.primary_key not in self.columns:
            raise ValueError(
                "Primary key must exist in columns"
            )

        primary_rule = self.columns[self.primary_key]

        if primary_rule.nullable:
            raise ValueError(
                "Primary key cannot be nullable"
            )

        if primary_rule.type != ColumnType.STRING:
            raise ValueError(
                "Primary key must be a string column"
            )

        # 3. Validate column aliases
        alias_owners: dict[str, str] = {}

        for column_name, rule in self.columns.items():

            for alias in rule.aliases:

                if alias in self.columns:
                    raise ValueError(
                        f"Alias '{alias}' conflicts with "
                        "a declared column"
                    )

                if alias in alias_owners:
                    raise ValueError(
                        f"Alias '{alias}' is assigned to "
                        "multiple columns"
                    )

                alias_owners[alias] = column_name

        # 4. Validate references
        reference_ids: set[str] = set()
        mapped_columns: set[str] = set()

        for reference in self.references:

            if reference.id in reference_ids:
                raise ValueError(
                    f"Duplicate reference ID: {reference.id}"
                )

            reference_ids.add(reference.id)

            if reference.local_key not in self.columns:
                raise ValueError(
                    f"Unknown local reference key: "
                    f"{reference.local_key}"
                )

            for local_column in reference.field_map:

                if local_column not in self.columns:
                    raise ValueError(
                        f"Unknown reference target: "
                        f"{local_column}"
                    )

                if local_column == self.primary_key:
                    raise ValueError(
                        "Reference cannot modify primary key"
                    )

                if local_column in mapped_columns:
                    raise ValueError(
                        f"Multiple references map to "
                        f"'{local_column}'"
                    )

                mapped_columns.add(local_column)

        return self


class NumericSummary(StrictModel):
    minimum: Decimal | None = None
    maximum: Decimal | None = None
    mean: Decimal | None = None
    median: Decimal | None = None
    std: Decimal | None = None


class ColumnProfile(StrictModel):
    column: str

    total_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    non_missing_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)

    type_parse_counts: dict[str, int] = Field(
        default_factory=dict
    )

    numeric_summary: NumericSummary | None = None

    sample_values: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    @model_validator(mode="after")
    def validate_counts(self) -> ColumnProfile:

        if self.missing_count + self.non_missing_count != self.total_count:
            raise ValueError("Inconsistent column counts")

        if self.unique_count > self.non_missing_count:
            raise ValueError("Invalid unique count")

        if any(count < 0 for count in self.type_parse_counts.values()):
            raise ValueError("Parse counts cannot be negative")

        return self


class DatasetProfile(StrictModel):
    dataset_name: str
    input_hash: str

    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)

    columns: dict[str, ColumnProfile]

    @model_validator(mode="after")
    def validate_profile(self) -> DatasetProfile:

        if self.column_count != len(self.columns):
            raise ValueError("Inconsistent column count")

        for name, profile in self.columns.items():

            if profile.column != name:
                raise ValueError("Column profile name mismatch")

            if profile.total_count != self.row_count:
                raise ValueError(
                    f"Inconsistent row count for {name}"
                )

        return self

class Evidence(StrictModel):
    evidence_id: str = Field(min_length=1)

    tool_name: str = Field(min_length=1)
    input_hash: str = Field(min_length=1)

    issue_code: IssueCode

    column: str | None = None

    row_ids_sample: list[
        Annotated[int, Field(ge=1)]
    ] = Field(
        default_factory=list,
        max_length=20,
    )

    affected_count: int = Field(ge=0)

    details: dict[str, Any] = Field(
        default_factory=dict
    )

    artifact_ref: str | None = None

    @model_validator(mode="after")
    def validate_evidence(self) -> Evidence:

        if len(self.row_ids_sample) != len(
            set(self.row_ids_sample)
        ):
            raise ValueError("Duplicate evidence row IDs")

        if len(self.row_ids_sample) > self.affected_count:
            raise ValueError(
                "Sample size exceeds affected count"
            )

        return self

class Finding(StrictModel):
    issue_code: IssueCode
    severity: Severity

    evidence_ids: list[str] = Field(
        min_length=1
    )

    affected_count: int = Field(ge=0)

    explanation: str = Field(
        min_length=1,
        max_length=1000,
    )

    repairability: Repairability

    @model_validator(mode="after")
    def validate_finding(self) -> Finding:

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("Duplicate evidence IDs")

        return self

class Hypothesis(StrictModel):
    explanation: str = Field(
        min_length=1,
        max_length=1000,
    )

    evidence_ids: list[str] = Field(
        min_length=1
    )

    uncertainty: Literal[
        "low",
        "medium",
        "high",
    ]


class DiagnosisRoute(StrEnum):
    NO_REPAIR_NEEDED = "no_repair_needed"
    PLAN_REPAIR = "plan_repair"
    ESCALATE = "escalate"


class Diagnosis(StrictModel):
    findings: list[Finding] = Field(
        default_factory=list
    )

    hypotheses: list[Hypothesis] = Field(
        default_factory=list
    )

    skipped_checks: list[str] = Field(
        default_factory=list
    )

    recommended_route: DiagnosisRoute

class BaseRepairOperation(StrictModel):
    operation_id: str = Field(min_length=1)

    evidence_ids: list[str] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_operation(self):

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("Duplicate evidence IDs")

        return self

class RenameColumn(BaseRepairOperation):
    kind: Literal["rename_column"]

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rename(self) -> RenameColumn:

        if self.source == self.target:
            raise ValueError(
                "Source and target cannot be identical"
            )

        return self


class DropExactDuplicates(BaseRepairOperation):
    kind: Literal["drop_exact_duplicates"]

    primary_key: str = Field(min_length=1)


class NormalizeDate(BaseRepairOperation):
    kind: Literal["normalize_date"]

    column: str = Field(min_length=1)


class NormalizeEnum(BaseRepairOperation):
    kind: Literal["normalize_enum"]

    column: str = Field(min_length=1)


class NormalizeNumeric(BaseRepairOperation):
    kind: Literal["normalize_numeric"]

    column: str = Field(min_length=1)


class FillFromReference(BaseRepairOperation):
    kind: Literal["fill_from_reference"]

    reference_id: str = Field(min_length=1)
    column: str = Field(min_length=1)   

RepairOperation = Annotated[
    RenameColumn
    | DropExactDuplicates
    | NormalizeDate
    | NormalizeEnum
    | NormalizeNumeric
    | FillFromReference,
    Field(discriminator="kind"),
]

class RepairPlan(StrictModel):
    version: Literal[1] = 1

    source_hash: str = Field(min_length=1)
    contract_hash: str = Field(min_length=1)

    reference_hashes: dict[str, str] = Field(
        default_factory=dict
    )

    operations: list[RepairOperation] = Field(
        min_length=1
    )

    rationale: str = Field(
        min_length=1,
        max_length=2000,
    )

    unresolved_findings: list[Finding] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_plan(self) -> RepairPlan:

        operation_ids: set[str] = set()
        operation_signatures: set[str] = set()

        for operation in self.operations:

            if operation.operation_id in operation_ids:
                raise ValueError(
                    "Duplicate operation ID"
                )

            operation_ids.add(operation.operation_id)

            signature = json.dumps(
                operation.model_dump(
                    mode="json",
                    exclude={
                        "operation_id",
                        "evidence_ids",
                    },
                ),
                sort_keys=True,
                separators=(",", ":"),
            )

            if signature in operation_signatures:
                raise ValueError(
                    "Redundant repair operation"
                )

            operation_signatures.add(signature)

        # Renaming must happen before deduplication,
        # and deduplication before value modifications.
        priorities = {
            "rename_column": 0,
            "drop_exact_duplicates": 1,
            "normalize_date": 2,
            "normalize_enum": 2,
            "normalize_numeric": 2,
            "fill_from_reference": 2,
        }

        operation_order = [
            priorities[operation.kind]
            for operation in self.operations
        ]

        if operation_order != sorted(operation_order):
            raise ValueError(
                "Invalid repair operation ordering"
            )

        return self

    @property
    def plan_hash(self) -> str:

        canonical_json = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        return hashlib.sha256(
            canonical_json.encode("utf-8")
        ).hexdigest()

class ReviewVerdict(StrEnum):
    ACCEPTED = "accepted"
    REVISE = "revise"
    ESCALATE = "escalate"


class ReviewObjection(StrictModel):
    explanation: str = Field(
        min_length=1,
        max_length=1000,
    )

    operation_id: str | None = None

    evidence_ids: list[str] = Field(
        min_length=1
    )


class ReviewResult(StrictModel):
    verdict: ReviewVerdict

    objections: list[ReviewObjection] = Field(
        default_factory=list
    )

    requested_changes: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_review(self) -> ReviewResult:

        if self.verdict == ReviewVerdict.ACCEPTED:

            if self.objections or self.requested_changes:
                raise ValueError(
                    "Accepted review cannot contain "
                    "unresolved objections or changes"
                )

        elif self.verdict == ReviewVerdict.REVISE:

            if not self.requested_changes:
                raise ValueError(
                    "Revision requires requested changes"
                )

        elif self.verdict == ReviewVerdict.ESCALATE:

            if not self.objections:
                raise ValueError(
                    "Escalation requires objections"
                )

        return self

class PreviewChanges(StrictModel):
    original_row_count: int = Field(ge=1)
    original_column_count: int = Field(ge=1)

    candidate_row_count: int = Field(ge=0)

    removed_rows: int = Field(ge=0)
    changed_cells: int = Field(ge=0)
    renamed_columns: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_preview(self) -> PreviewChanges:

        if self.candidate_row_count > self.original_row_count:
            raise ValueError("Row additions are not permitted")

        if self.removed_rows != (
            self.original_row_count
            - self.candidate_row_count
        ):
            raise ValueError("Inconsistent removed row count")

        if self.changed_cells > (
            self.original_row_count
            * self.original_column_count
        ):
            raise ValueError("Invalid changed cell count")

        if self.renamed_columns > self.original_column_count:
            raise ValueError("Invalid renamed column count")

        return self

    @property
    def drop_fraction(self) -> float:

        return (
            self.removed_rows
            / self.original_row_count
        )

    @property
    def changed_cell_fraction(self) -> float:

        return self.changed_cells / (
            self.original_row_count
            * self.original_column_count
        )

class PolicyDecision(StrictModel):
    allowed: bool

    violations: list[str] = Field(
        default_factory=list
    )

    preview_changes: PreviewChanges | None = None

    plan_hash: str = Field(min_length=1)

    candidate_hash: str | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> PolicyDecision:

        if self.allowed:

            if self.violations:
                raise ValueError(
                    "Allowed decision cannot have violations"
                )

            if self.preview_changes is None:
                raise ValueError(
                    "Allowed decision requires a preview"
                )

            if not self.candidate_hash:
                raise ValueError(
                    "Allowed decision requires candidate hash"
                )

        elif not self.violations:
            raise ValueError(
                "Rejected decision requires violations"
            )

        return self

class ApprovalStatus(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"

    BENCHMARK_SIMULATED_APPROVED = (
        "benchmark_simulated_approved"
    )


class Approval(StrictModel):
    status: ApprovalStatus

    plan_hash: str = Field(min_length=1)
    source_hash: str = Field(min_length=1)
    contract_hash: str = Field(min_length=1)

    reference_hashes: dict[str, str] = Field(
        default_factory=dict
    )

    preview_hash: str = Field(min_length=1)

    timestamp: datetime
    actor: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_approval(self) -> Approval:

        if self.timestamp.utcoffset() is None:
            raise ValueError(
                "Approval timestamp must be timezone-aware"
            )

        if not self.actor.strip():
            raise ValueError(
                "Approval actor cannot be blank"
            )

        return self

class VerificationResult(StrictModel):
    passed: bool

    violations_before: dict[IssueCode, int] = Field(
        default_factory=dict
    )

    violations_after: dict[IssueCode, int] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    change_counts: PreviewChanges

    protected_cells_unchanged: bool

    output_hash: str | None = None

    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_verification(self) -> VerificationResult:

        for counts in (
            self.violations_before,
            self.violations_after,
        ):
            if any(count < 0 for count in counts.values()):
                raise ValueError(
                    "Violation counts cannot be negative"
                )

        if self.passed:

            if not self.protected_cells_unchanged:
                raise ValueError(
                    "Verification cannot pass when "
                    "protected cells were modified"
                )

            if not self.output_hash:
                raise ValueError(
                    "Successful verification requires "
                    "an output hash"
                )

        return self

class IncidentReport(StrictModel):
    run_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)

    status: IncidentStatus

    diagnosis: Diagnosis | None = None

    plan: RepairPlan | None = None

    review_history: list[ReviewResult] = Field(
        default_factory=list
    )

    policy_decision: PolicyDecision | None = None

    approval: Approval | None = None

    verification: VerificationResult | None = None

    findings: list[Finding] = Field(
        default_factory=list
    )

    artifacts: dict[str, str] = Field(
        default_factory=dict
    )

    timings: dict[str, float] = Field(
        default_factory=dict
    )

    counters: dict[str, int] = Field(
        default_factory=dict
    )

    errors: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_report(self) -> IncidentReport:

        if any(value < 0 for value in self.timings.values()):
            raise ValueError("Timings cannot be negative")

        if any(value < 0 for value in self.counters.values()):
            raise ValueError("Counters cannot be negative")

        if self.status == IncidentStatus.VERIFIED:

            if self.plan is None:
                raise ValueError(
                    "Verified incident requires a repair plan"
                )

            if self.verification is None:
                raise ValueError(
                    "Verified incident requires verification"
                )

            if not self.verification.passed:
                raise ValueError(
                    "Verified incident requires passed verification"
                )

            if self.approval is None:
                raise ValueError(
                    "Verified incident requires approval"
                )

            if self.approval.status not in (
                ApprovalStatus.APPROVED,
                ApprovalStatus.BENCHMARK_SIMULATED_APPROVED,
            ):
                raise ValueError(
                    "Verified incident requires positive approval"
                )

            if (
                self.policy_decision is None
                or not self.policy_decision.allowed
            ):
                raise ValueError(
                    "Verified incident requires policy approval"
                )

            if (
                self.approval.plan_hash != self.plan.plan_hash
                or self.policy_decision.plan_hash != self.plan.plan_hash
                or self.approval.source_hash != self.plan.source_hash
                or self.approval.contract_hash != self.plan.contract_hash
                or self.approval.reference_hashes != self.plan.reference_hashes
            ):
                raise ValueError(
                    "Verified incident contains mismatched hashes"
                )

            if (
                self.approval.preview_hash
                != self.policy_decision.candidate_hash
                or self.verification.output_hash
                != self.approval.preview_hash
            ):
                raise ValueError(
                    "Verified output differs from approved candidate"
                )

        if self.status == IncidentStatus.AWAITING_APPROVAL:

            if self.plan is None:
                raise ValueError(
                    "Awaiting approval requires a repair plan"
                )

            if (
                self.policy_decision is None
                or not self.policy_decision.allowed
            ):
                raise ValueError(
                    "Awaiting approval requires passed policy checks"
                )

            if self.policy_decision.plan_hash != self.plan.plan_hash:
                raise ValueError("Policy plan hash mismatch")

            if self.approval is not None:
                raise ValueError(
                    "Awaiting approval cannot contain a decision"
                )

        if self.status == IncidentStatus.ERROR:

            if not self.errors:
                raise ValueError(
                    "Error status requires error details"
                )

        return self

