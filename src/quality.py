"""Deterministic, read-only quality checks over Phase 1 snapshots.

Quality functions return full diagnostics. The agent-facing layer in tools.py
is responsible for bounding responses and registering evidence.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Mapping

from src.contracts import (
    ColumnProfile, ColumnRule, ColumnType, DatasetContract, DatasetProfile,
    IssueCode, NumericSummary, Severity,
)
from src.data_io import (
    DataIOError, DatasetSnapshot, ReferenceDataset, is_missing, load_contract, load_csv,
    load_references, validate_identifier, validate_reference_dataset,
)


@dataclass(frozen=True)
class Issue:
    """One issue category for a column (or a group of duplicate rows)."""
    code: IssueCode
    column: str | None
    row_ids: tuple[int, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)
    severity: Severity = Severity.ERROR

    @property
    def affected_count(self) -> int:
        # Header-level issues affect one column rather than physical rows.
        return len(self.row_ids) if self.row_ids else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_code": self.code.value,
            "column": self.column,
            "severity": self.severity.value,
            "affected_count": self.affected_count,
            "row_ids": list(self.row_ids),
            "details": self.details,
        }


@dataclass
class CheckResult:
    tool_name: str
    issues: list[Issue] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    skipped_checks: list[str] = field(default_factory=list)
    # Optional statistical skips do not make hard-rule validation incomplete.
    optional_skips: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.skipped_checks and not any(
            issue.severity == Severity.ERROR for issue in self.issues
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "clean": self.clean,
            "issues": [issue.to_dict() for issue in self.issues],
            "summary": self.summary,
            "samples": self.samples,
            "skipped_checks": self.skipped_checks,
            "optional_skips": self.optional_skips,
        }


NUMERIC_TYPES = {ColumnType.INTEGER, ColumnType.DECIMAL}
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def parse_numeric(value: str, rule: ColumnRule) -> Decimal | None:
    """Accept finite, losslessly interpretable numeric text only.

    A defensive 4096-character/adjusted-exponent bound prevents enormous
    decimal expansions. Integer fractions are never truncated.
    """
    if rule.type not in NUMERIC_TYPES:
        return None
    raw = value.strip()
    if len(raw) > 4096 or not _NUMBER.fullmatch(raw):
        return None
    try:
        number = Decimal(raw)
        if not number.is_finite() or abs(number.adjusted()) > 4096:
            return None
        if abs(number.as_tuple().exponent) > 4096:
            return None
        if rule.type == ColumnType.INTEGER and number != number.to_integral_value():
            return None
        return number
    except (InvalidOperation, ValueError, OverflowError):
        return None


def canonical_numeric(value: str, rule: ColumnRule) -> str | None:
    """Return lossless plain text; retain declared decimal precision in input.

    Decimal trailing zeros are allowed (e.g. both 1.2 and 1.20).
    Integer output has no decimal point; negative zero becomes positive zero.
    """
    number = parse_numeric(value, rule)
    if number is None:
        return None
    if number.is_zero():
        number = number.copy_abs()
    if rule.type == ColumnType.INTEGER:
        return format(number.to_integral_value(), "f")
    return format(number, "f")


def canonical_date(value: str, rule: ColumnRule) -> str | None:
    """Try every approved format; refuse ambiguous interpretations."""
    matches = set()
    for fmt in rule.accepted_formats:
        try:
            matches.add(datetime.strptime(value, fmt))
        except ValueError:
            continue
    if len(matches) != 1 or not rule.canonical_format:
        return None
    return next(iter(matches)).strftime(rule.canonical_format)


def canonical_enum(value: str, rule: ColumnRule) -> str | None:
    if rule.enum is None:
        return None
    key = value.casefold() if rule.case_insensitive else value
    for canonical in rule.enum:
        test = canonical.casefold() if rule.case_insensitive else canonical
        if key == test:
            return canonical
    for alias, target in rule.enum_aliases.items():
        test = alias.casefold() if rule.case_insensitive else alias
        if key == test:
            return target
    return None


def _in_range(number: Decimal, rule: ColumnRule) -> bool:
    return ((rule.min is None or number >= rule.min)
            and (rule.max is None or number <= rule.max))


def _type_issue(value: str, rule: ColumnRule) -> tuple[IssueCode, str | None] | None:
    if rule.enum is not None:
        canonical = canonical_enum(value, rule)
        if canonical is None:
            return IssueCode.INVALID_ENUM, None
        if canonical != value:
            return IssueCode.NONCANONICAL_ENUM, canonical
    elif rule.type == ColumnType.DATE:
        canonical = canonical_date(value, rule)
        if canonical is None:
            return IssueCode.INVALID_DATE, None
        if canonical != value:
            return IssueCode.NONCANONICAL_DATE, canonical
    elif rule.type in NUMERIC_TYPES:
        canonical = canonical_numeric(value, rule)
        if canonical is None:
            return IssueCode.INVALID_TYPE, None
        if canonical != value:
            # Existing issue taxonomy uses INVALID_TYPE for noncanonical numeric.
            return IssueCode.INVALID_TYPE, canonical
    return None


def _valid_reference_value(value: str, rule: ColumnRule) -> bool:
    if is_missing(value, rule) or _type_issue(value, rule) is not None:
        return False
    if rule.type in NUMERIC_TYPES:
        parsed = parse_numeric(value, rule)
        return parsed is not None and _in_range(parsed, rule)
    return True


def _present_columns(snapshot: DatasetSnapshot, contract: DatasetContract):
    for column, rule in contract.columns.items():
        if column in snapshot.headers:
            yield column, rule, snapshot.get_column_index(column)


def _quantile(sorted_values: list[Decimal], fraction: Decimal) -> Decimal:
    """Linear interpolation at zero-based position (n - 1) * fraction."""
    position = Decimal(len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def _numeric_summary(values: list[Decimal]) -> NumericSummary | None:
    if not values:
        return None
    values = sorted(values)
    with localcontext() as ctx:
        ctx.prec = 34
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return NumericSummary(
            minimum=values[0], maximum=values[-1], mean=mean,
            median=_quantile(values, Decimal("0.5")), std=variance.sqrt(),
        )


def profile_dataset(
    snapshot: DatasetSnapshot, contract: DatasetContract,
    columns: list[str] | None = None,
) -> DatasetProfile:
    """Profile actual CSV headers; user filters must be declared and present."""
    selected = list(snapshot.headers) if columns is None else columns
    if columns is not None and (
        len(set(columns)) != len(columns)
        or any(c not in contract.columns or c not in snapshot.headers for c in columns)
    ):
        raise ValueError("Columns must be unique, declared, present headers")
    profiles: dict[str, ColumnProfile] = {}
    for column in selected:
        rule = contract.columns.get(column)
        values = snapshot.get_column_values(column)
        nonmissing = [value for value in values if not is_missing(value, rule)]
        numeric = []
        parse_counts: dict[str, int] = {}
        if rule is not None:
            if rule.type in NUMERIC_TYPES:
                numeric = [n for value in nonmissing
                           if (n := parse_numeric(value, rule)) is not None]
                valid = len(numeric)
            elif rule.type == ColumnType.DATE:
                valid = sum(canonical_date(value, rule) is not None for value in nonmissing)
            else:
                valid = len(nonmissing)
            parse_counts = {"valid": valid, "invalid": len(nonmissing) - valid}
        profiles[column] = ColumnProfile(
            column=column, total_count=len(values),
            missing_count=len(values) - len(nonmissing),
            non_missing_count=len(nonmissing), unique_count=len(set(nonmissing)),
            type_parse_counts=parse_counts, numeric_summary=_numeric_summary(numeric),
            sample_values=list(dict.fromkeys(nonmissing))[:10],
        )
    return DatasetProfile(
        dataset_name=contract.dataset_name, input_hash=snapshot.source_hash,
        row_count=snapshot.row_count, column_count=len(profiles), columns=profiles,
    )


def profile_quartiles(
    snapshot: DatasetSnapshot, contract: DatasetContract, columns: list[str],
) -> dict[str, dict[str, str]]:
    """Expose Q1/Q3 separately because Phase 1 NumericSummary has no such fields."""
    result = {}
    for column in columns:
        rule = contract.columns.get(column)
        if rule is None or rule.type not in NUMERIC_TYPES:
            continue
        values = sorted(number for raw in snapshot.get_column_values(column)
                        if not is_missing(raw, rule)
                        and (number := parse_numeric(raw, rule)) is not None)
        if values:
            with localcontext() as ctx:
                ctx.prec = 34
                result[column] = {
                    "q1": str(_quantile(values, Decimal("0.25"))),
                    "q3": str(_quantile(values, Decimal("0.75"))),
                }
    return result


def validate_schema(snapshot: DatasetSnapshot, contract: DatasetContract) -> CheckResult:
    result = CheckResult("validate_schema")
    for column, rule in contract.columns.items():
        if column not in snapshot.headers:
            aliases = [alias for alias in rule.aliases if alias in snapshot.headers]
            result.issues.append(Issue(IssueCode.MISSING_COLUMN, column, details={
                "present_aliases": aliases,
                "repairable": len(aliases) == 1,
            }))
            result.skipped_checks.append(f"schema:{column}:missing_column")
    if not contract.allow_extra_columns:
        for column in snapshot.headers:
            if column not in contract.columns:
                targets = [name for name, rule in contract.columns.items()
                           if column in rule.aliases and name not in snapshot.headers]
                result.issues.append(Issue(IssueCode.EXTRA_COLUMN, column, details={
                    "alias_targets": targets,
                }))
    for column, rule, index in _present_columns(snapshot, contract):
        buckets: dict[IssueCode, list[tuple[int, str, str | None]]] = defaultdict(list)
        for row in snapshot.rows:
            value = row.values[index]
            if is_missing(value, rule):
                continue  # nullability is checked separately
            problem = _type_issue(value, rule)
            if problem is not None:
                code, canonical = problem
                buckets[code].append((row.row_id, value, canonical))
        for code, changes in sorted(buckets.items()):
            result.issues.append(Issue(
                code, column, tuple(row_id for row_id, _, _ in changes),
                {"values": [{"row_id": row_id, "observed": value, "canonical": canonical}
                            for row_id, value, canonical in changes],
                 "lossless_normalization_count": sum(c is not None for _, _, c in changes)},
            ))
    return result


def check_duplicates(snapshot: DatasetSnapshot, contract: DatasetContract) -> CheckResult:
    result = CheckResult("check_duplicates", summary={
        "exact_duplicate_groups": 0, "exact_duplicate_extra_rows": 0,
        "conflicting_key_groups": 0, "conflicting_rows": 0,
    })
    key = contract.primary_key
    if key not in snapshot.headers:
        result.skipped_checks.append(f"duplicates:{key}:missing_column")
        return result
    index = snapshot.get_column_index(key)
    groups = defaultdict(list)
    for row in snapshot.rows:
        value = row.values[index]
        if not is_missing(value, contract.columns[key]):
            groups[value].append(row)
    issue_groups: dict[IssueCode, list[Issue]] = defaultdict(list)
    for value, rows in groups.items():
        if len(rows) < 2:
            continue
        ids = [row.row_id for row in rows]
        if len({row.values for row in rows}) == 1:
            kind = "exact"
            result.summary["exact_duplicate_groups"] += 1
            result.summary["exact_duplicate_extra_rows"] += len(rows) - 1
            issue = Issue(IssueCode.EXACT_DUPLICATE, key, tuple(ids[1:]),
                          {"primary_key": value, "group_row_ids": ids, "keep_row_id": ids[0]})
        else:
            kind = "conflicting"
            result.summary["conflicting_key_groups"] += 1
            result.summary["conflicting_rows"] += len(rows)
            issue = Issue(IssueCode.CONFLICTING_DUPLICATE, key, tuple(ids),
                          {"primary_key": value, "group_row_ids": ids})
        issue_groups[issue.code].append(issue)
        result.samples.append({"primary_key": value, "row_ids": ids, "kind": kind})
    for code, issues in sorted(issue_groups.items()):
        result.issues.append(Issue(code, key, tuple(sorted(
            row_id for issue in issues for row_id in issue.row_ids
        )), {"groups": [issue.details for issue in issues]}))
    return result


def check_business_rules(snapshot: DatasetSnapshot, contract: DatasetContract) -> CheckResult:
    result = CheckResult("check_business_rules")
    for column in contract.columns:
        if column not in snapshot.headers:
            result.skipped_checks.append(f"business_rules:{column}:missing_column")
    for column, rule, index in _present_columns(snapshot, contract):
        missing, out_of_range = [], []
        for row in snapshot.rows:
            value = row.values[index]
            if is_missing(value, rule):
                if not rule.nullable:
                    missing.append(row.row_id)
                continue
            number = parse_numeric(value, rule)
            if number is not None and not _in_range(number, rule):
                out_of_range.append(row.row_id)
        if missing:
            result.issues.append(Issue(IssueCode.NULL_REQUIRED, column, tuple(missing)))
        if out_of_range:
            result.issues.append(Issue(
                IssueCode.OUT_OF_RANGE, column, tuple(out_of_range),
                {"min": str(rule.min) if rule.min is not None else None,
                 "max": str(rule.max) if rule.max is not None else None},
            ))
    return result


def check_reference(
    snapshot: DatasetSnapshot, contract: DatasetContract,
    references: Mapping[str, ReferenceDataset], reference_id: str,
) -> CheckResult:
    declared = {rule.id: rule for rule in contract.references}
    if reference_id not in declared:
        raise ValueError("Unknown reference ID")
    rule = declared[reference_id]
    result = CheckResult("check_reference", summary={
        "reference_id": reference_id, "matched_rows": 0,
        "recoverable_missing_cells": 0, "mismatch_cells": 0, "unresolved_cells": 0,
    })
    reference = references.get(reference_id)
    if reference is None or reference.rule != rule:
        result.skipped_checks.append(f"reference:{reference_id}:missing_or_mismatched_reference")
        return result
    try:
        validate_reference_dataset(reference.snapshot, rule)
    except DataIOError:
        result.skipped_checks.append(f"reference:{reference_id}:invalid_reference")
        return result
    if rule.local_key not in snapshot.headers:
        result.skipped_checks.append(f"reference:{reference_id}:missing_lookup_column")
        return result
    lookup = reference.build_lookup()
    key_index = snapshot.get_column_index(rule.local_key)
    matched = {}
    for row in snapshot.rows:
        key = row.values[key_index]
        if not is_missing(key, contract.columns[rule.local_key]) and key in lookup:
            matched[row.row_id] = lookup[key]
    result.summary["matched_rows"] = len(matched)
    for column, reference_column in rule.field_map.items():
        if column not in snapshot.headers:
            result.skipped_checks.append(f"reference:{reference_id}:{column}:missing_column")
            continue
        target_rule = contract.columns[column]
        index = snapshot.get_column_index(column)
        buckets = defaultdict(list)
        for row in snapshot.rows:
            value = row.values[index]
            missing = is_missing(value, target_rule)
            match = matched.get(row.row_id)
            expected = match.get(reference_column) if match is not None else None
            valid = expected is not None and _valid_reference_value(expected, target_rule)
            entry = {"row_id": row.row_id, "observed": value, "expected": expected}
            if not valid:
                if not target_rule.nullable or not missing:
                    buckets[IssueCode.REFERENCE_UNRESOLVED].append(entry)
                    result.summary["unresolved_cells"] += 1
            elif missing:
                result.summary["recoverable_missing_cells"] += 1
                if not target_rule.nullable:
                    buckets[IssueCode.NULL_REQUIRED].append(entry)
                # Nullable missing values are legal and are not repair requirements.
            else:
                # Decimal and integer references compare exact numeric values.
                if target_rule.type in NUMERIC_TYPES:
                    equal = parse_numeric(value, target_rule) == parse_numeric(expected, target_rule)
                else:
                    equal = value == expected
                if not equal:
                    buckets[IssueCode.REFERENCE_MISMATCH].append(entry)
                    result.summary["mismatch_cells"] += 1
        for code, entries in sorted(buckets.items()):
            result.issues.append(Issue(
                code, column, tuple(entry["row_id"] for entry in entries),
                {"reference_id": reference_id, "reference_hash": reference.source_hash,
                 "reference_column": reference_column, "values": entries,
                 "recoverable": code == IssueCode.NULL_REQUIRED,
                 "policy_allows_fill": contract.repair_policy.allow_reference_fill},
            ))
    return result


def detect_outliers(
    snapshot: DatasetSnapshot, contract: DatasetContract, column: str,
    *, iqr_multiplier: float = 1.5, min_samples: int = 8,
) -> CheckResult:
    if column not in contract.columns or contract.columns[column].type not in NUMERIC_TYPES:
        raise ValueError("Outlier detection requires a declared numeric column")
    multiplier = Decimal(str(iqr_multiplier))
    if not multiplier.is_finite() or multiplier <= 0 or min_samples < 4:
        raise ValueError("Invalid IQR configuration")
    result = CheckResult("detect_outliers", summary={"column": column})
    if column not in snapshot.headers:
        result.skipped_checks.append(f"outliers:{column}:missing_column")
        return result
    rule = contract.columns[column]
    index = snapshot.get_column_index(column)
    values = []
    for row in snapshot.rows:
        raw = row.values[index]
        number = None if is_missing(raw, rule) else parse_numeric(raw, rule)
        if number is not None and _in_range(number, rule):
            values.append((row.row_id, number))
    result.summary["eligible_count"] = len(values)
    result.summary["outlier_count"] = 0
    if len(values) < min_samples:
        result.optional_skips.append(f"outliers:{column}:insufficient_samples")
        return result
    ordered = sorted(number for _, number in values)
    with localcontext() as ctx:
        ctx.prec = 34
        q1 = _quantile(ordered, Decimal("0.25"))
        q3 = _quantile(ordered, Decimal("0.75"))
        iqr = q3 - q1
        result.summary.update(q1=str(q1), q3=str(q3), iqr=str(iqr))
        if iqr == 0:
            result.optional_skips.append(f"outliers:{column}:zero_iqr")
            return result
        low, high = q1 - multiplier * iqr, q3 + multiplier * iqr
    result.summary.update(lower_bound=str(low), upper_bound=str(high),
                          multiplier=str(multiplier))
    outliers = [(row_id, number) for row_id, number in values if number < low or number > high]
    result.summary["outlier_count"] = len(outliers)
    if outliers:
        result.issues.append(Issue(
            IssueCode.STATISTICAL_OUTLIER, column, tuple(row_id for row_id, _ in outliers),
            {**result.summary, "values": [{"row_id": row_id, "observed": str(n)}
                                          for row_id, n in outliers]},
            Severity.WARNING,
        ))
    return result


def sample_rows(
    snapshot: DatasetSnapshot, row_ids: list[int] | None = None, *, limit: int = 10,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 20:
        raise ValueError("Sample limit must be between 1 and 20")
    if row_ids is not None:
        if len(set(row_ids)) != len(row_ids) or len(row_ids) > limit:
            raise ValueError("Row IDs must be unique and within the sample limit")
        available = {row.row_id: row for row in snapshot.rows}
        if any(row_id not in available for row_id in row_ids):
            raise ValueError("Unknown physical row ID")
        rows = [available[row_id] for row_id in row_ids]
    else:
        rows = snapshot.rows[:limit]
    return [{"row_id": row.row_id, "values": dict(zip(snapshot.headers, row.values))}
            for row in rows]


def validate_all(
    snapshot: DatasetSnapshot, contract: DatasetContract,
    references: Mapping[str, ReferenceDataset] | None = None,
    *, iqr_multiplier: float = 1.5, min_samples: int = 8,
) -> CheckResult:
    """Run every required check, independent of what agents requested."""
    references = references if references is not None else {}
    checks = [
        validate_schema(snapshot, contract), check_duplicates(snapshot, contract),
        check_business_rules(snapshot, contract),
        *(check_reference(snapshot, contract, references, rule.id)
          for rule in contract.references),
        *(detect_outliers(snapshot, contract, column, iqr_multiplier=iqr_multiplier,
                          min_samples=min_samples)
          for column, rule in contract.columns.items() if rule.type in NUMERIC_TYPES),
    ]
    result = CheckResult("validate_all")
    for check in checks:
        result.issues.extend(check.issues)
        result.skipped_checks.extend(check.skipped_checks)
        result.optional_skips.extend(check.optional_skips)
    # Count unique (issue, column, row) observations rather than double-count
    # nulls corroborated by both the business-rule and reference checks.
    counts: dict[str, set[tuple[str | None, int | None]]] = defaultdict(set)
    for issue in result.issues:
        counts[issue.code.value].update((issue.column, row_id) for row_id in issue.row_ids or (None,))
    result.summary = {
        "issue_counts": {code: len(keys) for code, keys in sorted(counts.items())},
        "checks_run": [check.tool_name for check in checks],
        "hard_checks_complete": not result.skipped_checks,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="DataSentinel read-only quality diagnostics")
    parser.add_argument("--case-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        contract = load_contract(args.case_dir / "contract.json")
        snapshot = load_csv(args.case_dir / "input.csv")
        paths = {}
        for rule in contract.references:
            validate_identifier(rule.id)
            paths[rule.id] = args.case_dir / f"{rule.id}.csv"
        references = load_references(contract, paths)
        result = validate_all(snapshot, contract, references)
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Quality check failed: {exc}\n")


if __name__ == "__main__":
    main()
