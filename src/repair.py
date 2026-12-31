"""Deterministic repair engine for DataSentinel."""
from __future__ import annotations
from datetime import datetime, timezone

from src.contracts import (
    Approval,
    ApprovalStatus,
    VerificationResult,
)

from src.data_io import (
    FrozenInputs,
    verify_frozen_inputs,
)


import csv
import io

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.contracts import (
    ColumnType,
    DatasetContract,
    IssueCode,
)

from src.data_io import (
    DataRow,
    DatasetSnapshot,
    ReferenceDataset,
    is_missing,
    sha256_bytes,
    canonical_json_hash,
)

from src.tools import RunContext
from src import quality


class RepairError(ValueError):
    """Base exception for repair failures."""


class RepairPolicyError(RepairError):
    """Raised when a repair violates policy."""


class RepairVerificationError(RepairError):
    """Raised when a candidate fails verification."""



@dataclass
class WorkingDataset:

    headers: list[str]

    rows: dict[int, dict[str, str]]

    original_hash: str

    source_path: Path

    @classmethod
    def from_snapshot(
        cls,
        snapshot: DatasetSnapshot,
    ) -> WorkingDataset:

        return cls(
            headers=list(snapshot.headers),

            rows={
                row.row_id: dict(
                    zip(snapshot.headers, row.values)
                )
                for row in snapshot.rows
            },

            original_hash=snapshot.source_hash,

            source_path=snapshot.source_path,
        )

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)

    def require_column(self, column: str) -> None:

        if column not in self.headers:
            raise RepairError(
                f"Unknown column: {column}"
            )

    def to_csv_bytes(self) -> bytes:

        buffer = io.StringIO(newline="")

        writer = csv.writer(
            buffer,
            lineterminator="\n",
        )

        writer.writerow(self.headers)

        for row in self.rows.values():

            writer.writerow(
                [row[column] for column in self.headers]
            )

        return buffer.getvalue().encode("utf-8")

    def to_snapshot(self) -> DatasetSnapshot:

        return DatasetSnapshot(
            source_path=self.source_path,

            source_hash=sha256_bytes(
                self.to_csv_bytes()
            ),

            headers=tuple(self.headers),

            rows=tuple(
                DataRow(
                    row_id=row_id,
                    values=tuple(
                        row[column]
                        for column in self.headers
                    ),
                )
                for row_id, row in self.rows.items()
            ),
        )

@dataclass(frozen=True)
class CellChange:

    operation_id: str
    row_id: int
    column: str
    old_value: str
    new_value: str


@dataclass(frozen=True)
class RowDeletion:

    operation_id: str
    row_id: int
    kept_row_id: int
    original_values: tuple[str, ...]


@dataclass(frozen=True)
class ColumnRename:

    operation_id: str
    old_name: str
    new_name: str


@dataclass
class ChangeLedger:

    cell_changes: list[CellChange] = field(
        default_factory=list
    )

    row_deletions: list[RowDeletion] = field(
        default_factory=list
    )

    column_renames: list[ColumnRename] = field(
        default_factory=list
    )

    @property
    def deleted_row_ids(self) -> set[int]:

        return {
            change.row_id
            for change in self.row_deletions
        }

    @property
    def rows_removed(self) -> int:

        return len(self.deleted_row_ids)

    @property
    def cells_changed(self) -> int:

        deleted = self.deleted_row_ids

        return len({
            (change.row_id, change.column)
            for change in self.cell_changes
            if change.row_id not in deleted
        })

    @property
    def columns_renamed(self) -> int:

        return len(self.column_renames)

    def to_dict(self) -> dict[str, Any]:

        from dataclasses import asdict

        return {
            "cell_changes": [
                asdict(change)
                for change in self.cell_changes
            ],

            "row_deletions": [
                asdict(change)
                for change in self.row_deletions
            ],

            "column_renames": [
                asdict(change)
                for change in self.column_renames
            ],

            "rows_removed": self.rows_removed,
            "cells_changed": self.cells_changed,
            "columns_renamed": self.columns_renamed,
        }

@dataclass(frozen=True)
class RepairImpact:

    original_rows: int
    original_columns: int
    candidate_rows: int

    rows_removed: int
    cells_changed: int
    columns_renamed: int

    @property
    def drop_fraction(self) -> float:

        return (
            self.rows_removed
            / self.original_rows
        )

    @property
    def changed_cell_fraction(self) -> float:

        return (
            self.cells_changed
            / (
                self.original_rows
                * self.original_columns
            )
        )


def calculate_impact(
    original: DatasetSnapshot,
    working: WorkingDataset,
    ledger: ChangeLedger,
) -> RepairImpact:

    expected_rows = (
        original.row_count
        - ledger.rows_removed
    )

    if working.row_count != expected_rows:

        raise RepairVerificationError(
            "Row count does not match change ledger"
        )

    return RepairImpact(
        original_rows=original.row_count,
        original_columns=original.column_count,
        candidate_rows=working.row_count,
        rows_removed=ledger.rows_removed,
        cells_changed=ledger.cells_changed,
        columns_renamed=ledger.columns_renamed,
    )


from src.contracts import (
    RenameColumn,
    DropExactDuplicates,
    NormalizeDate,
    NormalizeEnum,
    NormalizeNumeric,
    FillFromReference,
    RepairOperation,
    RepairPlan,
    PreviewChanges,
    PolicyDecision,
    Severity,
)

from src.config import RepairConfig

from src.data_io import (
    contract_hash,
    get_reference_hashes,
    validate_reference_dataset,
    load_csv,
    sha256_file,
)


def rename_column(
    working: WorkingDataset,
    operation: RenameColumn,
    contract: DatasetContract,
    ledger: ChangeLedger,
) -> None:

    source = operation.source
    target = operation.target

    working.require_column(source)

    if target not in contract.columns:
        raise RepairPolicyError(
            f"Undeclared target column: {target}"
        )

    if target in working.headers:
        raise RepairPolicyError(
            f"Target column already exists: {target}"
        )

    rule = contract.columns[target]

    if source not in rule.aliases:
        raise RepairPolicyError(
            f"Unapproved alias: {source} -> {target}"
        )

    present_aliases = [
        alias for alias in rule.aliases
        if alias in working.headers
    ]

    if len(present_aliases) != 1:
        raise RepairPolicyError(
            "Ambiguous column aliases"
        )

    index = working.headers.index(source)

    working.headers[index] = target

    for row in working.rows.values():
        row[target] = row.pop(source)

    ledger.column_renames.append(
        ColumnRename(
            operation_id=operation.operation_id,
            old_name=source,
            new_name=target,
        )
    )

def drop_exact_duplicates(
    working: WorkingDataset,
    operation: DropExactDuplicates,
    contract: DatasetContract,
    ledger: ChangeLedger,
) -> None:

    if not contract.repair_policy.allow_exact_deduplication:
        raise RepairPolicyError(
            "Deduplication is disabled"
        )

    key = operation.primary_key

    if key != contract.primary_key:
        raise RepairPolicyError(
            "Invalid deduplication key"
        )

    working.require_column(key)

    groups = defaultdict(list)

    for row_id, row in working.rows.items():

        value = row[key]

        if not is_missing(value, contract.columns[key]):
            groups[value].append(row_id)

    pending_deletions = []

    for key_value, row_ids in groups.items():

        if len(row_ids) < 2:
            continue

        signatures = {
            tuple(
                working.rows[row_id][column]
                for column in working.headers
            )
            for row_id in row_ids
        }

        if len(signatures) != 1:
            raise RepairPolicyError(
                "Conflicting duplicate group detected"
            )

        kept_row_id = row_ids[0]

        for row_id in row_ids[1:]:

            pending_deletions.append(
                RowDeletion(
                    operation_id=operation.operation_id,
                    row_id=row_id,
                    kept_row_id=kept_row_id,
                    original_values=tuple(
                        working.rows[row_id][column]
                        for column in working.headers
                    ),
                )
            )

    if not pending_deletions:
        raise RepairPolicyError(
            "No exact duplicates to remove"
        )

    for deletion in pending_deletions:

        del working.rows[deletion.row_id]

        ledger.row_deletions.append(deletion)



def require_repairable_column(
    working: WorkingDataset,
    contract: DatasetContract,
    column: str,
):

    working.require_column(column)

    if column not in contract.columns:
        raise RepairPolicyError(
            f"Undeclared column: {column}"
        )

    if column == contract.primary_key:
        raise RepairPolicyError(
            "Primary key modification is prohibited"
        )

    return contract.columns[column]


def normalize_column(
    working: WorkingDataset,
    operation: NormalizeDate | NormalizeEnum | NormalizeNumeric,
    contract: DatasetContract,
    ledger: ChangeLedger,
) -> None:

    column = operation.column

    rule = require_repairable_column(
        working, contract, column
    )

    if isinstance(operation, NormalizeDate):

        if rule.type != ColumnType.DATE:
            raise RepairPolicyError(
                "Date normalization requires a date column"
            )

        normalizer = quality.canonical_date

    elif isinstance(operation, NormalizeEnum):

        if rule.enum is None:
            raise RepairPolicyError(
                "Enum normalization requires an enum column"
            )

        normalizer = quality.canonical_enum

    elif isinstance(operation, NormalizeNumeric):

        if rule.type not in quality.NUMERIC_TYPES:
            raise RepairPolicyError(
                "Numeric normalization requires a numeric column"
            )

        normalizer = quality.canonical_numeric

    else:
        raise RepairPolicyError(
            "Unsupported normalization operation"
        )

    changes = []

    for row_id, row in working.rows.items():

        old_value = row[column]

        if is_missing(old_value, rule):
            continue

        new_value = normalizer(old_value, rule)

        if new_value is None:
            continue

        if is_missing(new_value, rule):
            continue

        if isinstance(operation, NormalizeNumeric):

            number = quality.parse_numeric(
                new_value, rule
            )

            if number is None:
                continue

            if rule.min is not None and number < rule.min:
                continue

            if rule.max is not None and number > rule.max:
                continue

        if new_value == old_value:
            continue

        changes.append(
            CellChange(
                operation_id=operation.operation_id,
                row_id=row_id,
                column=column,
                old_value=old_value,
                new_value=new_value,
            )
        )

    if not changes:
        raise RepairPolicyError(
            "Normalization has no effect"
        )

    for change in changes:

        working.rows[change.row_id][column] = (
            change.new_value
        )

        ledger.cell_changes.append(change)



def fill_from_reference(
    working: WorkingDataset,
    operation: FillFromReference,
    contract: DatasetContract,
    references: dict[str, ReferenceDataset],
    ledger: ChangeLedger,
) -> None:

    if not contract.repair_policy.allow_reference_fill:
        raise RepairPolicyError(
            "Reference filling is disabled"
        )

    column = operation.column

    target_rule = require_repairable_column(
        working, contract, column
    )

    declared = {
        rule.id: rule
        for rule in contract.references
    }

    reference_id = operation.reference_id

    if reference_id not in declared:
        raise RepairPolicyError(
            "Undeclared reference"
        )

    reference_rule = declared[reference_id]

    if column not in reference_rule.field_map:
        raise RepairPolicyError(
            "Unapproved reference mapping"
        )

    reference = references.get(reference_id)

    if reference is None or reference.rule != reference_rule:
        raise RepairPolicyError(
            "Missing or mismatched reference"
        )

    validate_reference_dataset(
        reference.snapshot,
        reference_rule,
    )

    local_key = reference_rule.local_key

    reference_column = reference_rule.field_map[column]

    working.require_column(local_key)

    lookup = reference.build_lookup()

    changes = []

    for row_id, row in working.rows.items():

        old_value = row[column]

        if not is_missing(old_value, target_rule):
            continue

        # Nullable missing values are not hard violations.
        if target_rule.nullable:
            continue

        key = row[local_key]

        if is_missing(key, contract.columns[local_key]):
            continue

        match = lookup.get(key)

        if match is None:
            continue

        new_value = match[reference_column]

        if not quality._valid_reference_value(
            new_value, target_rule
        ):
            continue

        changes.append(
            CellChange(
                operation_id=operation.operation_id,
                row_id=row_id,
                column=column,
                old_value=old_value,
                new_value=new_value,
            )
        )

    if not changes:
        raise RepairPolicyError(
            "No recoverable missing cells"
        )

    for change in changes:

        working.rows[change.row_id][column] = (
            change.new_value
        )

        ledger.cell_changes.append(change)

def apply_operation(
    working: WorkingDataset,
    operation: RepairOperation,
    context: RunContext,
    ledger: ChangeLedger,
) -> None:

    contract = context.contract

    if isinstance(operation, RenameColumn):

        rename_column(
            working, operation, contract, ledger
        )

    elif isinstance(operation, DropExactDuplicates):

        drop_exact_duplicates(
            working, operation, contract, ledger
        )

    elif isinstance(
        operation,
        (NormalizeDate, NormalizeEnum, NormalizeNumeric),
    ):

        normalize_column(
            working, operation, contract, ledger
        )

    elif isinstance(operation, FillFromReference):

        fill_from_reference(
            working,
            operation,
            contract,
            context.references,
            ledger,
        )

    else:
        raise RepairPolicyError(
            "Unsupported repair operation"
        )



def validate_plan_integrity(
    plan: RepairPlan,
    context: RunContext,
    config: RepairConfig,
) -> None:

    context.verify_context()

    if plan.source_hash != context.dataset.source_hash:
        raise RepairPolicyError(
            "Plan source hash mismatch"
        )

    if plan.contract_hash != contract_hash(
        context.contract
    ):
        raise RepairPolicyError(
            "Plan contract hash mismatch"
        )

    if plan.reference_hashes != get_reference_hashes(
        context.references
    ):
        raise RepairPolicyError(
            "Plan reference hashes mismatch"
        )

    if len(plan.operations) > config.max_operations:
        raise RepairPolicyError(
            "Maximum operation count exceeded"
        )

    # Reload the source to detect changes to the file
    # or discrepancies in the in-memory snapshot.
    if load_csv(context.dataset.source_path) != context.dataset:
        raise RepairPolicyError(
            "Source dataset changed"
        )

    expected_references = {
        rule.id: rule
        for rule in context.contract.references
    }

    if set(context.references) != set(expected_references):
        raise RepairPolicyError(
            "Reference set mismatch"
        )

    for reference_id, reference in context.references.items():

        if reference.rule != expected_references[reference_id]:
            raise RepairPolicyError(
                "Reference rule changed"
            )

        if load_csv(
            reference.snapshot.source_path
        ) != reference.snapshot:
            raise RepairPolicyError(
                "Reference dataset changed"
            )

        validate_reference_dataset(
            reference.snapshot,
            reference.rule,
        )

    for finding in plan.unresolved_findings:

        if finding.severity == Severity.ERROR:
            raise RepairPolicyError(
                "Plan contains unresolved hard errors"
            )



def validate_operation_evidence(
    operation: RepairOperation,
    context: RunContext,
) -> set[int]:

    supported_rows = set()

    for evidence_id in operation.evidence_ids:

        record = context.evidence.get(evidence_id)

        issue = record["content"]["issue"]

        code = IssueCode(issue["issue_code"])

        column = issue["column"]

        details = issue["details"]

        matched = False

        if isinstance(operation, RenameColumn):

            if (
                code == IssueCode.MISSING_COLUMN
                and column == operation.target
                and details.get("present_aliases")
                == [operation.source]
            ):
                matched = True

            elif (
                code == IssueCode.EXTRA_COLUMN
                and column == operation.source
                and details.get("alias_targets")
                == [operation.target]
            ):
                matched = True

        elif isinstance(operation, DropExactDuplicates):

            matched = (
                code == IssueCode.EXACT_DUPLICATE
                and column == operation.primary_key
            )

        elif isinstance(operation, NormalizeDate):

            matched = (
                code == IssueCode.NONCANONICAL_DATE
                and column == operation.column
            )

        elif isinstance(operation, NormalizeEnum):

            matched = (
                code == IssueCode.NONCANONICAL_ENUM
                and column == operation.column
            )

        elif isinstance(operation, NormalizeNumeric):

            matched = (
                code == IssueCode.INVALID_TYPE
                and column == operation.column
                and details.get(
                    "lossless_normalization_count", 0
                ) > 0
            )

        elif isinstance(operation, FillFromReference):

            matched = (
                code == IssueCode.NULL_REQUIRED
                and column == operation.column
                and details.get("recoverable") is True
                and details.get("reference_id")
                == operation.reference_id
                and details.get("reference_hash")
                == context.references[
                    operation.reference_id
                ].source_hash
            )

        if not matched:
            raise RepairPolicyError(
                f"Evidence does not support operation "
                f"{operation.operation_id}"
            )

        if isinstance(operation, NormalizeNumeric):

            supported_rows.update(
                item["row_id"]
                for item in details.get("values", [])
                if item.get("canonical") is not None
            )

        else:
            supported_rows.update(issue["row_ids"])

    return supported_rows


def apply_evidence_backed_operation(
    working: WorkingDataset,
    operation: RepairOperation,
    context: RunContext,
    ledger: ChangeLedger,
) -> None:

    supported_rows = validate_operation_evidence(
        operation,
        context,
    )

    cell_start = len(ledger.cell_changes)

    deletion_start = len(ledger.row_deletions)

    apply_operation(
        working,
        operation,
        context,
        ledger,
    )

    changed_rows = {
        change.row_id
        for change in ledger.cell_changes[cell_start:]
    }

    deleted_rows = {
        deletion.row_id
        for deletion in ledger.row_deletions[deletion_start:]
    }

    actual_rows = changed_rows | deleted_rows

    if not actual_rows.issubset(supported_rows):

        raise RepairPolicyError(
            "Operation affects rows not supported "
            "by registered evidence"
        )

def validate_impact(
    impact: RepairImpact,
    contract: DatasetContract,
    config: RepairConfig,
) -> None:

    max_drop = min(
        config.max_drop_fraction,
        contract.repair_policy.max_drop_fraction,
    )

    max_changed = min(
        config.max_changed_cell_fraction,
        contract.repair_policy.max_changed_cell_fraction,
    )

    if impact.drop_fraction > max_drop:

        raise RepairPolicyError(
            f"Drop fraction {impact.drop_fraction:.4f} "
            f"exceeds limit {max_drop:.4f}"
        )

    if impact.changed_cell_fraction > max_changed:

        raise RepairPolicyError(
            f"Changed cell fraction "
            f"{impact.changed_cell_fraction:.4f} "
            f"exceeds limit {max_changed:.4f}"
        )

    if impact.candidate_rows == 0:
        raise RepairPolicyError(
            "Repair cannot remove every row"
        )


def verify_preservation(
    original: DatasetSnapshot,
    candidate: DatasetSnapshot,
    ledger: ChangeLedger,
    contract: DatasetContract,
) -> None:

    expected = WorkingDataset.from_snapshot(original)

    # Replay recorded header changes.
    for rename in ledger.column_renames:

        if rename.old_name not in expected.headers:
            raise RepairVerificationError(
                "Invalid rename ledger"
            )

        if rename.new_name in expected.headers:
            raise RepairVerificationError(
                "Duplicate renamed header"
            )

        index = expected.headers.index(
            rename.old_name
        )

        expected.headers[index] = rename.new_name

        for row in expected.rows.values():

            row[rename.new_name] = row.pop(
                rename.old_name
            )

    # Verify every deleted row was identical to
    # an earlier surviving row with the same key.
    for deletion in ledger.row_deletions:

        removed = expected.rows.get(deletion.row_id)

        kept = expected.rows.get(deletion.kept_row_id)

        if removed is None or kept is None:
            raise RepairVerificationError(
                "Unknown row in deletion ledger"
            )

        if deletion.kept_row_id >= deletion.row_id:
            raise RepairVerificationError(
                "Earliest duplicate row was not preserved"
            )

        if removed != kept:
            raise RepairVerificationError(
                "Deleted row was not an exact duplicate"
            )

        if is_missing(
            removed[contract.primary_key],
            contract.columns[contract.primary_key],
        ):
            raise RepairVerificationError(
                "Deleted row has missing primary key"
            )

        recorded_values = tuple(
            removed[column]
            for column in expected.headers
        )

        if recorded_values != deletion.original_values:
            raise RepairVerificationError(
                "Deletion ledger value mismatch"
            )

        del expected.rows[deletion.row_id]

    # Replay recorded cell modifications.
    for change in ledger.cell_changes:

        if change.column == contract.primary_key:
            raise RepairVerificationError(
                "Primary key was modified"
            )

        if change.column not in contract.columns:
            raise RepairVerificationError(
                "Undeclared column was modified"
            )

        row = expected.rows.get(change.row_id)

        if row is None:
            raise RepairVerificationError(
                "Unknown row in change ledger"
            )

        if row.get(change.column) != change.old_value:
            raise RepairVerificationError(
                "Cell change ledger mismatch"
            )

        row[change.column] = change.new_value

    expected_snapshot = expected.to_snapshot()

    if expected_snapshot.headers != candidate.headers:
        raise RepairVerificationError(
            "Unexplained header changes"
        )

    if expected_snapshot.rows != candidate.rows:
        raise RepairVerificationError(
            "Unexplained row or cell changes"
        )

    if expected_snapshot.source_hash != candidate.source_hash:
        raise RepairVerificationError(
            "Candidate hash mismatch"
        )


@dataclass
class RepairPreview:

    decision: PolicyDecision

    candidate: DatasetSnapshot | None = None

    candidate_bytes: bytes | None = None

    ledger: ChangeLedger | None = None

    validation_before: quality.CheckResult | None = None

    validation_after: quality.CheckResult | None = None



def preview_plan(
    plan: RepairPlan,
    context: RunContext,
    config: RepairConfig | None = None,
) -> RepairPreview:

    config = config or RepairConfig()

    before = None
    after = None

    try:

        # 1. Revalidate the structured plan.
        plan = RepairPlan.model_validate(
            plan.model_dump(mode="json")
        )

        # 2. Verify input integrity and policy.
        validate_plan_integrity(
            plan,
            context,
            config,
        )

        # 3. Establish original quality state.
        before = quality.validate_all(
            context.dataset,
            context.contract,
            context.references,
            iqr_multiplier=(
                context.config.outlier_iqr_multiplier
            ),
            min_samples=(
                context.config.min_numeric_outlier_samples
            ),
        )

        # Conflicting duplicates must never be hidden
        # by subsequent normalization.
        if any(
            issue.code == IssueCode.CONFLICTING_DUPLICATE
            for issue in before.issues
        ):
            raise RepairPolicyError(
                "Original dataset has conflicting duplicates"
            )

        # 4. Create an isolated working dataset.
        working = WorkingDataset.from_snapshot(
            context.dataset
        )

        ledger = ChangeLedger()

        # 5. Execute the ordered repair operations.
        for operation in plan.operations:

            apply_evidence_backed_operation(
                working,
                operation,
                context,
                ledger,
            )

            # Detect conflicts after header repairs too.
            duplicates = quality.check_duplicates(
                working.to_snapshot(),
                context.contract,
            )

            if any(
                issue.code == IssueCode.CONFLICTING_DUPLICATE
                for issue in duplicates.issues
            ):
                raise RepairPolicyError(
                    "Conflicting duplicate group detected"
                )

        # 6. Calculate and enforce impact limits.
        impact = calculate_impact(
            context.dataset,
            working,
            ledger,
        )

        validate_impact(
            impact,
            context.contract,
            config,
        )

        # 7. Generate deterministic candidate.
        candidate_bytes = working.to_csv_bytes()

        candidate = working.to_snapshot()

        # 8. Verify structural preservation.
        verify_preservation(
            context.dataset,
            candidate,
            ledger,
            context.contract,
        )

        # 9. Independently rerun quality checks.
        after = quality.validate_all(
            candidate,
            context.contract,
            context.references,
            iqr_multiplier=(
                context.config.outlier_iqr_multiplier
            ),
            min_samples=(
                context.config.min_numeric_outlier_samples
            ),
        )

        if not after.clean:

            remaining = sorted({
                issue.code.value
                for issue in after.issues
                if issue.severity == Severity.ERROR
            })

            raise RepairVerificationError(
                f"Candidate contains remaining errors: "
                f"{remaining}; "
                f"skipped checks: {after.skipped_checks}"
            )

        # 10. Convert impact to the contract model.
        preview_changes = PreviewChanges(
            original_row_count=impact.original_rows,
            original_column_count=impact.original_columns,
            candidate_row_count=impact.candidate_rows,
            removed_rows=impact.rows_removed,
            changed_cells=impact.cells_changed,
            renamed_columns=impact.columns_renamed,
        )

        # 11. Return policy approval for the preview.
        decision = PolicyDecision(
            allowed=True,
            violations=[],
            preview_changes=preview_changes,
            plan_hash=plan.plan_hash,
            candidate_hash=sha256_bytes(
                candidate_bytes
            ),
        )

        return RepairPreview(
            decision=decision,
            candidate=candidate,
            candidate_bytes=candidate_bytes,
            ledger=ledger,
            validation_before=before,
            validation_after=after,
        )

    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
    ) as exc:

        return RepairPreview(
            decision=PolicyDecision(
                allowed=False,
                violations=[str(exc)],
                plan_hash=plan.plan_hash,
            ),
            validation_before=before,
            validation_after=after,
        )


def create_approval(
    plan: RepairPlan,
    preview: RepairPreview,
    actor: str,
    status: ApprovalStatus,
) -> Approval:

    if not preview.decision.allowed:
        raise RepairPolicyError(
            "Cannot approve a blocked repair plan"
        )

    if preview.decision.plan_hash != plan.plan_hash:
        raise RepairPolicyError(
            "Preview does not match repair plan"
        )

    if preview.candidate_bytes is None:
        raise RepairPolicyError(
            "Candidate bytes are missing"
        )

    candidate_hash = sha256_bytes(
        preview.candidate_bytes
    )

    if candidate_hash != preview.decision.candidate_hash:
        raise RepairPolicyError(
            "Preview candidate hash mismatch"
        )

    return Approval(
        status=status,
        plan_hash=plan.plan_hash,
        source_hash=plan.source_hash,
        contract_hash=plan.contract_hash,
        reference_hashes=dict(plan.reference_hashes),
        preview_hash=candidate_hash,
        timestamp=datetime.now(timezone.utc),
        actor=actor,
    )

def validate_approval(
    approval: Approval,
    plan: RepairPlan,
    preview: RepairPreview,
    *,
    benchmark_mode: bool = False,
) -> None:

    allowed_statuses = {
        ApprovalStatus.APPROVED
    }

    if benchmark_mode:
        allowed_statuses.add(
            ApprovalStatus.BENCHMARK_SIMULATED_APPROVED
        )

    if approval.status not in allowed_statuses:
        raise RepairPolicyError(
            "Repair has not been approved"
        )

    if not preview.decision.allowed:
        raise RepairPolicyError(
            "Policy engine rejected the repair"
        )

    checks = {
        "plan": (
            approval.plan_hash,
            plan.plan_hash,
        ),
        "source": (
            approval.source_hash,
            plan.source_hash,
        ),
        "contract": (
            approval.contract_hash,
            plan.contract_hash,
        ),
        "references": (
            approval.reference_hashes,
            plan.reference_hashes,
        ),
        "candidate": (
            approval.preview_hash,
            preview.decision.candidate_hash,
        ),
        "preview plan": (
            preview.decision.plan_hash,
            plan.plan_hash,
        ),
    }

    for name, (actual, expected) in checks.items():

        if actual != expected:
            raise RepairPolicyError(
                f"Approval {name} mismatch"
            )

def verify_operation_semantics(
    plan: RepairPlan,
    context: RunContext,
    candidate: DatasetSnapshot,
    ledger: ChangeLedger,
) -> None:

    contract = context.contract

    operations = {
        operation.operation_id: operation
        for operation in plan.operations
    }

    expected = WorkingDataset.from_snapshot(
        context.dataset
    )

    # Verify header changes independently.
    for change in ledger.column_renames:

        operation = operations.get(
            change.operation_id
        )

        if not isinstance(operation, RenameColumn):
            raise RepairVerificationError(
                "Unauthorized header change"
            )

        if (
            operation.source != change.old_name
            or operation.target != change.new_name
        ):
            raise RepairVerificationError(
                "Header change does not match plan"
            )

        rule = contract.columns.get(
            change.new_name
        )

        if (
            rule is None
            or change.old_name not in rule.aliases
        ):
            raise RepairVerificationError(
                "Invalid column alias"
            )

        if change.new_name in expected.headers:
            raise RepairVerificationError(
                "Rename target already exists"
            )

        index = expected.headers.index(
            change.old_name
        )

        expected.headers[index] = change.new_name

        for row in expected.rows.values():

            row[change.new_name] = row.pop(
                change.old_name
            )

    # Independently identify exact duplicate groups.
    groups = defaultdict(list)

    key = contract.primary_key

    for row_id, row in expected.rows.items():

        if not is_missing(
            row[key],
            contract.columns[key],
        ):
            groups[row[key]].append(row_id)

    permitted_deletions = {}

    for row_ids in groups.values():

        if len(row_ids) < 2:
            continue

        signatures = {
            tuple(
                expected.rows[row_id][column]
                for column in expected.headers
            )
            for row_id in row_ids
        }

        if len(signatures) != 1:
            raise RepairVerificationError(
                "Conflicting duplicate group"
            )

        earliest = min(row_ids)

        for row_id in row_ids:

            if row_id != earliest:

                permitted_deletions[row_id] = earliest

    for deletion in ledger.row_deletions:

        operation = operations.get(
            deletion.operation_id
        )

        if not isinstance(
            operation,
            DropExactDuplicates,
        ):
            raise RepairVerificationError(
                "Unauthorized row deletion"
            )

        if operation.primary_key != key:
            raise RepairVerificationError(
                "Invalid deletion key"
            )

        if not contract.repair_policy.allow_exact_deduplication:
            raise RepairVerificationError(
                "Deduplication is prohibited"
            )

        if (
            permitted_deletions.get(deletion.row_id)
            != deletion.kept_row_id
        ):
            raise RepairVerificationError(
                "Deletion is not an exact duplicate"
            )

        del expected.rows[deletion.row_id]

    # Verify each cell transformation.
    for change in ledger.cell_changes:

        operation = operations.get(
            change.operation_id
        )

        if change.column == key:
            raise RepairVerificationError(
                "Primary key modification"
            )

        if getattr(operation, "column", None) != change.column:
            raise RepairVerificationError(
                "Unauthorized column modification"
            )

        rule = contract.columns[change.column]

        row = expected.rows.get(change.row_id)

        if row is None:
            raise RepairVerificationError(
                "Unknown physical row"
            )

        old_value = row[change.column]

        if old_value != change.old_value:
            raise RepairVerificationError(
                "Original cell value mismatch"
            )

        expected_value = None

        if isinstance(operation, NormalizeDate):

            if rule.type != ColumnType.DATE:
                raise RepairVerificationError(
                    "Invalid date normalization target"
                )

            if not is_missing(old_value, rule):

                expected_value = quality.canonical_date(
                    old_value, rule
                )

        elif isinstance(operation, NormalizeEnum):

            if rule.enum is None:
                raise RepairVerificationError(
                    "Invalid enum normalization target"
                )

            if not is_missing(old_value, rule):

                expected_value = quality.canonical_enum(
                    old_value, rule
                )

        elif isinstance(operation, NormalizeNumeric):

            if rule.type not in quality.NUMERIC_TYPES:
                raise RepairVerificationError(
                    "Invalid numeric normalization target"
                )

            if not is_missing(old_value, rule):

                expected_value = quality.canonical_numeric(
                    old_value, rule
                )

        elif isinstance(operation, FillFromReference):

            if not contract.repair_policy.allow_reference_fill:
                raise RepairVerificationError(
                    "Reference filling is prohibited"
                )

            if rule.nullable:
                raise RepairVerificationError(
                    "Nullable field does not require repair"
                )

            if not is_missing(old_value, rule):
                raise RepairVerificationError(
                    "Reference fill overwrites existing data"
                )

            reference = context.references[
                operation.reference_id
            ]

            reference_rule = reference.rule

            validate_reference_dataset(
                reference.snapshot,
                reference_rule,
            )

            local_key = reference_rule.local_key

            reference_column = reference_rule.field_map[
                change.column
            ]

            if is_missing(
                row[local_key],
                contract.columns[local_key],
            ):
                raise RepairVerificationError(
                    "Missing reference lookup key"
                )

            match = reference.build_lookup().get(
                row[local_key]
            )

            if match is not None:

                value = match[reference_column]

                if quality._valid_reference_value(
                    value, rule
                ):
                    expected_value = value

        else:
            raise RepairVerificationError(
                "Unsupported cell transformation"
            )

        if (
            expected_value is None
            or expected_value == old_value
            or is_missing(expected_value, rule)
            or expected_value != change.new_value
        ):
            raise RepairVerificationError(
                "Cell transformation is not authorized"
            )

        row[change.column] = expected_value

    reconstructed = expected.to_snapshot()

    if (
        reconstructed.headers != candidate.headers
        or reconstructed.rows != candidate.rows
        or reconstructed.source_hash != candidate.source_hash
    ):
        raise RepairVerificationError(
            "Candidate contains unexplained changes"
        )

def verify_repair(
    plan: RepairPlan,
    context: RunContext,
    candidate: DatasetSnapshot,
    ledger: ChangeLedger,
    config: RepairConfig | None = None,
) -> VerificationResult:

    config = config or RepairConfig()

    validate_plan_integrity(
        plan,
        context,
        config,
    )

    before = quality.validate_all(
        context.dataset,
        context.contract,
        context.references,
        iqr_multiplier=(
            context.config.outlier_iqr_multiplier
        ),
        min_samples=(
            context.config.min_numeric_outlier_samples
        ),
    )

    after = quality.validate_all(
        candidate,
        context.contract,
        context.references,
        iqr_multiplier=(
            context.config.outlier_iqr_multiplier
        ),
        min_samples=(
            context.config.min_numeric_outlier_samples
        ),
    )

    changes = PreviewChanges(
        original_row_count=context.dataset.row_count,
        original_column_count=context.dataset.column_count,
        candidate_row_count=candidate.row_count,
        removed_rows=ledger.rows_removed,
        changed_cells=ledger.cells_changed,
        renamed_columns=ledger.columns_renamed,
    )

    protected = False

    try:

        verify_preservation(
            context.dataset,
            candidate,
            ledger,
            context.contract,
        )

        verify_operation_semantics(
            plan,
            context,
            candidate,
            ledger,
        )

        # Confirm every actual row change has evidence.
        for operation in plan.operations:

            supported = validate_operation_evidence(
                operation,
                context,
            )

            affected = {
                change.row_id
                for change in ledger.cell_changes
                if change.operation_id == operation.operation_id
            }

            affected.update(
                deletion.row_id
                for deletion in ledger.row_deletions
                if deletion.operation_id == operation.operation_id
            )

            if not affected.issubset(supported):
                raise RepairVerificationError(
                    "Unsubstantiated repair effects"
                )

        protected = True

        impact = calculate_impact(
            context.dataset,
            WorkingDataset.from_snapshot(candidate),
            ledger,
        )

        validate_impact(
            impact,
            context.contract,
            config,
        )

        if not after.clean:
            raise RepairVerificationError(
                "Candidate failed quality validation"
            )

        passed = True

        reason = "All verification checks passed"

    except (ValueError, KeyError) as exc:

        passed = False

        reason = str(exc)

    return VerificationResult(
        passed=passed,
        violations_before=before.summary["issue_counts"],
        violations_after=after.summary["issue_counts"],
        warnings=[
            f"{issue.code.value}: {issue.column}"
            for issue in after.issues
            if issue.severity == Severity.WARNING
        ],
        change_counts=changes,
        protected_cells_unchanged=protected,
        output_hash=(
            candidate.source_hash if passed else None
        ),
        reason=reason,
    )

@dataclass
class RepairExecutionResult:

    candidate: DatasetSnapshot

    candidate_bytes: bytes

    ledger: ChangeLedger

    verification: VerificationResult

def execute_approved_plan(
    plan: RepairPlan,
    context: RunContext,
    approval: Approval,
    frozen: FrozenInputs,
    config: RepairConfig | None = None,
    *,
    benchmark_mode: bool = False,
) -> RepairExecutionResult:

    config = config or RepairConfig()

    # 1. Verify frozen input files.
    verify_frozen_inputs(frozen)

    if frozen.dataset != context.dataset:
        raise RepairPolicyError(
            "Frozen dataset does not match context"
        )

    if frozen.contract != context.contract:
        raise RepairPolicyError(
            "Frozen contract does not match context"
        )

    if frozen.references != context.references:
        raise RepairPolicyError(
            "Frozen references do not match context"
        )

    # 2. Reproduce the preview from original inputs.
    preview = preview_plan(
        plan,
        context,
        config,
    )

    if not preview.decision.allowed:
        raise RepairPolicyError(
            f"Repair blocked: "
            f"{preview.decision.violations}"
        )

    # 3. Validate approval against fresh preview.
    validate_approval(
        approval,
        plan,
        preview,
        benchmark_mode=benchmark_mode,
    )

    if (
        preview.candidate is None
        or preview.candidate_bytes is None
        or preview.ledger is None
    ):
        raise RepairVerificationError(
            "Incomplete repair preview"
        )

    # 4. Verify exact candidate bytes.
    actual_hash = sha256_bytes(
        preview.candidate_bytes
    )

    if actual_hash != approval.preview_hash:
        raise RepairVerificationError(
            "Approved candidate hash mismatch"
        )

    # 5. Independently verify the repair.
    verification = verify_repair(
        plan,
        context,
        preview.candidate,
        preview.ledger,
        config,
    )

    if not verification.passed:
        raise RepairVerificationError(
            verification.reason
        )

    # 6. Recheck frozen inputs before returning.
    verify_frozen_inputs(frozen)

    return RepairExecutionResult(
        candidate=preview.candidate,
        candidate_bytes=preview.candidate_bytes,
        ledger=preview.ledger,
        verification=verification,
    )

