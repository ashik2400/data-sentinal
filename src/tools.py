"""Allowlisted read-only tools, per-run evidence and bounded model responses.

The model can choose a tool and JSON arguments, never paths, Python snippets,
SQL or replacement values. Only application code constructs a RunContext.
"""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any

from src.config import DataConfig
from src.contracts import DatasetContract, Evidence, IssueCode
from src.data_io import (
    DatasetSnapshot, FrozenInputs, ReferenceDataset, canonical_json_hash,
    contract_hash, get_reference_hashes, verify_frozen_inputs,
)
from src import quality


TOOL_NAMES = frozenset({
    "profile_dataset", "validate_schema", "check_duplicates",
    "check_business_rules", "check_reference", "detect_outliers", "sample_rows",
})


class ToolArgumentError(ValueError):
    pass


def _bounded(value: Any, limit: int) -> Any:
    """Bound nested raw samples and strings; artifacts preserve originals."""
    if isinstance(value, str):
        return value if len(value) <= 256 else value[:256] + "…"
    if isinstance(value, list):
        return [_bounded(item, limit) for item in value[:limit]]
    if isinstance(value, dict):
        return {key: _bounded(item, limit) for key, item in value.items()}
    return value


@dataclass
class EvidenceRegistry:
    """Trusted evidence indexed by deterministic, full SHA-256 IDs."""
    run_id: str
    input_hash: str
    contract_hash: str
    reference_hashes: dict[str, str]
    artifact_dir: Path | None = None
    sample_limit: int = 10
    _records: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def register(
        self, tool_name: str, args: dict[str, Any], issue: quality.Issue,
    ) -> Evidence:
        content = {
            "run_id": self.run_id,
            "input_hash": self.input_hash,
            "contract_hash": self.contract_hash,
            "reference_hashes": self.reference_hashes,
            "tool_name": tool_name,
            "arguments": args,
            "issue": issue.to_dict(),
        }
        evidence_id = "ev_" + canonical_json_hash(content)
        artifact_ref = f"evidence/{evidence_id}.json" if self.artifact_dir is not None else None
        evidence = Evidence(
            evidence_id=evidence_id, tool_name=tool_name, input_hash=self.input_hash,
            issue_code=issue.code, column=issue.column,
            row_ids_sample=list(issue.row_ids[:min(self.sample_limit, 20)]),
            affected_count=issue.affected_count,
            details={"severity": issue.severity.value}, artifact_ref=artifact_ref,
        )
        record = {"evidence": evidence.model_dump(mode="json"), "content": content}
        with self._lock:
            existing = self._records.get(evidence_id)
            if existing is not None and existing != record:
                raise RuntimeError("Evidence ID collision")
            if self.artifact_dir is not None:
                folder = self.artifact_dir / "evidence"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{evidence_id}.json"
                try:
                    with path.open("x", encoding="utf-8") as handle:
                        json.dump(record, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
                except FileExistsError:
                    if json.loads(path.read_text(encoding="utf-8")) != record:
                        raise RuntimeError("Stored evidence does not match its identity")
            self._records[evidence_id] = copy.deepcopy(record)
        return evidence

    def get(
        self, evidence_id: str, *, issue_code: IssueCode | None = None,
        column: str | None = None,
    ) -> dict[str, Any]:
        """Resolve evidence for policy checks; reject fabricated/stale IDs."""
        with self._lock:
            if evidence_id not in self._records:
                raise ValueError("Unknown evidence ID for this run")
            record = copy.deepcopy(self._records[evidence_id])
        if self.artifact_dir is not None:
            path = self.artifact_dir / "evidence" / f"{evidence_id}.json"
            try:
                persisted = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError("Evidence artifact cannot be verified") from exc
            if persisted != record:
                raise ValueError("Evidence artifact changed")
        content = record["content"]
        if "ev_" + canonical_json_hash(content) != evidence_id:
            raise ValueError("Evidence integrity check failed")
        if (content["run_id"] != self.run_id or content["input_hash"] != self.input_hash
                or content["contract_hash"] != self.contract_hash
                or content["reference_hashes"] != self.reference_hashes):
            raise ValueError("Evidence belongs to another input revision")
        if issue_code is not None and record["evidence"]["issue_code"] != issue_code.value:
            raise ValueError("Evidence does not support this issue code")
        if column is not None and record["evidence"]["column"] != column:
            raise ValueError("Evidence does not support this column")
        return record

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


@dataclass
class RunContext:
    run_id: str
    dataset: DatasetSnapshot
    contract: DatasetContract
    references: dict[str, ReferenceDataset] = field(default_factory=dict)
    config: DataConfig = field(default_factory=DataConfig)
    artifact_dir: Path | None = None
    max_tool_calls: int = 24
    evidence: EvidenceRegistry = field(init=False)
    attempts: list[dict[str, Any]] = field(default_factory=list, init=False)
    _call_count: int = field(default=0, init=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self):
        if self.max_tool_calls < 1:
            raise ValueError("Tool budget must be positive")
        # Snapshots are immutable, but the Pydantic contract and mapping are
        # mutable. Keep private copies of those objects for this run.
        self.contract = self.contract.model_copy(deep=True)
        self.references = {
            key: ReferenceDataset(value.rule.model_copy(deep=True), value.snapshot)
            for key, value in self.references.items()
        }
        self.config = self.config.model_copy(deep=True)
        self.evidence = EvidenceRegistry(
            self.run_id, self.dataset.source_hash, contract_hash(self.contract),
            get_reference_hashes(self.references), self.artifact_dir,
            min(self.config.evidence_sample_limit, 20),
        )

    @classmethod
    def from_frozen(
        cls, frozen: FrozenInputs, config: DataConfig | None = None,
        *, max_tool_calls: int = 24,
    ) -> RunContext:
        verify_frozen_inputs(frozen)
        return cls(
            frozen.manifest.run_id, frozen.dataset, frozen.contract,
            frozen.references, config or DataConfig(), frozen.paths.artifacts,
            max_tool_calls,
        )

    @property
    def sample_limit(self) -> int:
        return min(self.config.evidence_sample_limit, 20)

    def _reserve(self) -> int | None:
        with self._lock:
            if self._call_count >= self.max_tool_calls:
                return None
            self._call_count += 1
            return self._call_count

    def _record_attempt(self, call_id: int | None, result: dict[str, Any]) -> None:
        # No raw samples, secrets or invalid model arguments in logs.
        with self._lock:
            self.attempts.append({
                "call_id": call_id, "tool_name": result["tool_name"],
                "ok": result["ok"], "error_code": result.get("error_code"),
                "evidence_ids": result["evidence_ids"],
            })

    def verify_context(self) -> None:
        if (self.dataset.source_hash != self.evidence.input_hash
                or contract_hash(self.contract) != self.evidence.contract_hash
                or get_reference_hashes(self.references) != self.evidence.reference_hashes):
            raise RuntimeError("Investigation context changed")


def _validate_args(context: RunContext, name: str, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict) or any(type(key) is not str for key in arguments):
        raise ToolArgumentError("Arguments must be a JSON object")
    allowed = {
        "profile_dataset": {"columns"},
        "check_reference": {"reference_id"},
        "detect_outliers": {"column"},
        "sample_rows": {"row_ids", "limit"},
    }.get(name, set())
    if set(arguments) - allowed:
        raise ToolArgumentError("Unexpected tool argument")
    if name == "profile_dataset":
        columns = arguments.get("columns")
        if columns is not None:
            if (not isinstance(columns, list) or not columns or
                    any(type(c) is not str for c in columns) or
                    len(columns) > context.config.max_columns or
                    len(set(columns)) != len(columns) or
                    any(c not in context.contract.columns or c not in context.dataset.headers
                        for c in columns)):
                raise ToolArgumentError("Columns must be unique declared present headers")
            # Normalize equivalent column selections to input-header order.
            columns = [c for c in context.dataset.headers if c in columns]
        return {"columns": columns}
    if name == "check_reference":
        value = arguments.get("reference_id")
        if type(value) is not str or value not in {r.id for r in context.contract.references}:
            raise ToolArgumentError("Unknown reference_id")
        return {"reference_id": value}
    if name == "detect_outliers":
        column = arguments.get("column")
        if (type(column) is not str or column not in context.contract.columns
                or context.contract.columns[column].type not in quality.NUMERIC_TYPES):
            raise ToolArgumentError("column must name a declared numeric column")
        return {"column": column}
    if name == "sample_rows":
        limit = arguments.get("limit", context.sample_limit)
        row_ids = arguments.get("row_ids")
        if type(limit) is not int or not 1 <= limit <= context.sample_limit:
            raise ToolArgumentError("Sample limit exceeds configured bounds")
        if row_ids is not None:
            if (not isinstance(row_ids, list) or not row_ids or len(row_ids) > limit
                    or any(type(row_id) is not int or row_id < 1 for row_id in row_ids)
                    or len(set(row_ids)) != len(row_ids)):
                raise ToolArgumentError("Invalid physical row IDs")
            available = {row.row_id for row in context.dataset.rows}
            if any(row_id not in available for row_id in row_ids):
                raise ToolArgumentError("Unknown physical row ID")
        return {"row_ids": row_ids, "limit": limit}
    return {}


def _run(context: RunContext, name: str, args: dict[str, Any]) -> quality.CheckResult:
    dataset, contract = context.dataset, context.contract
    if name == "profile_dataset":
        profile = quality.profile_dataset(dataset, contract, args["columns"])
        check = quality.CheckResult(name, summary=profile.model_dump(mode="json"))
        check.summary["dataset_column_count"] = dataset.column_count
        check.summary["numeric_quartiles"] = quality.profile_quartiles(dataset, contract, list(profile.columns))
        # A profile can provide evidence for required missing cells. Full
        # validation still independently runs the business-rule checks.
        nulls = quality.check_business_rules(dataset, contract)
        check.issues = [
            issue for issue in nulls.issues
            if issue.code == IssueCode.NULL_REQUIRED and issue.column in profile.columns
        ]
        check.skipped_checks = [
            f"profile:{column}:missing_column" for column in contract.columns
            if column not in dataset.headers
        ] if args["columns"] is None else []
        return check
    if name == "validate_schema":
        return quality.validate_schema(dataset, contract)
    if name == "check_duplicates":
        return quality.check_duplicates(dataset, contract)
    if name == "check_business_rules":
        return quality.check_business_rules(dataset, contract)
    if name == "check_reference":
        return quality.check_reference(dataset, contract, context.references, args["reference_id"])
    if name == "detect_outliers":
        return quality.detect_outliers(
            dataset, contract, args["column"],
            iqr_multiplier=context.config.outlier_iqr_multiplier,
            min_samples=context.config.min_numeric_outlier_samples,
        )
    if name == "sample_rows":
        rows = quality.sample_rows(dataset, args["row_ids"], limit=args["limit"])
        return quality.CheckResult(name, summary={"returned_count": len(rows)}, samples=rows)
    raise ToolArgumentError("Unknown tool")


def _failure(name: str, code: str, message: str) -> dict[str, Any]:
    return {"tool_name": name, "ok": False, "evidence_ids": [], "summary": {},
            "samples": [], "skipped_checks": [], "optional_skips": [],
            "error_code": code, "error_message": message}


def execute_tool(
    context: RunContext, tool_name: str, arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The single model-visible dispatch boundary; always returns an envelope."""
    call_id = context._reserve()
    known_name = type(tool_name) is str and tool_name in TOOL_NAMES
    name = tool_name if known_name else "<unregistered>"
    try:
        if call_id is None:
            result = _failure(name, "BUDGET_EXHAUSTED", "Tool call budget exhausted")
        elif not known_name:
            result = _failure(name, "UNKNOWN_TOOL", "Tool is not allowlisted")
        else:
            args = _validate_args(context, name, {} if arguments is None else arguments)
            context.verify_context()
            check = _run(context, name, args)
            records = [context.evidence.register(name, args, issue) for issue in check.issues]
            counts: dict[str, int] = defaultdict(int)
            for issue in check.issues:
                counts[issue.code.value] += issue.affected_count
            summary = _bounded(check.summary, context.sample_limit)
            summary["issue_counts"] = dict(sorted(counts.items()))
            # Do not call an individual tool result a clean dataset.
            # All evidence IDs are retained; only observations are sampled.
            result = {
                "tool_name": name, "ok": not check.skipped_checks,
                "evidence_ids": [record.evidence_id for record in records],
                "summary": summary, "samples": _bounded(check.samples, context.sample_limit),
                "skipped_checks": check.skipped_checks,
                "optional_skips": check.optional_skips,
                "evidence": [
                    {**record.model_dump(mode="json", exclude={"artifact_ref"}),
                     "details": {"severity": issue.severity.value,
                                 "details_sample": _bounded(issue.details, min(context.sample_limit, 3))}}
                    for record, issue in zip(records, check.issues)
                ],
            }
            if check.skipped_checks:
                result.update(error_code="INCOMPLETE_CHECK",
                              error_message="Some required checks could not run")
    except ToolArgumentError as exc:
        result = _failure(name, "INVALID_ARGUMENTS", str(exc))
    except Exception:
        # Provider-facing error messages never expose filesystem paths or data.
        result = _failure(name, "TOOL_EXECUTION_ERROR", "Deterministic tool execution failed")
    context._record_attempt(call_id, result)
    return result
