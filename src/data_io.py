from __future__ import annotations
import re
import shutil

from datetime import datetime, timezone
from uuid import uuid4

import csv
import hashlib
import io
import json

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.contracts import (
    ColumnRule,
    DatasetContract,
    ReferenceRule,
)
MAX_ROWS = 10_000
MAX_COLUMNS = 50


class DataIOError(ValueError):
    """Raised when an input dataset cannot be safely loaded."""

@dataclass(frozen=True, slots=True)
class DataRow:
    row_id: int
    values: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    source_path: Path
    source_hash: str
    headers: tuple[str, ...]
    rows: tuple[DataRow, ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)

    def get_column_index(self, column: str) -> int:
        try:
            return self.headers.index(column)
        except ValueError as exc:
            raise DataIOError(f"Unknown column: {column}") from exc

    def get_column_values(self, column: str) -> list[str]:
        index = self.get_column_index(column)
        return [row.values[index] for row in self.rows]

    def to_records(self) -> list[dict[str, str]]:
        return [dict(zip(self.headers, row.values)) for row in self.rows]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_json_hash(data: Any) -> str:
    return sha256_bytes(canonical_json_bytes(data))


def contract_hash(contract: DatasetContract) -> str:
    return canonical_json_hash(contract.model_dump(mode="json"))


def load_csv(path: str | Path, *, max_rows: int = MAX_ROWS,
             max_columns: int = MAX_COLUMNS) -> DatasetSnapshot:
    path = Path(path)
    if max_rows < 1 or max_columns < 1:
        raise ValueError("Dataset limits must be positive")
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DataIOError(f"Cannot read CSV file: {path}") from exc
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataIOError("CSV must use UTF-8 encoding") from exc
    if "\x00" in content:
        raise DataIOError("CSV contains null bytes")
    if content.startswith("\ufeff"):
        raise DataIOError("CSV must not contain a UTF-8 BOM")
    reader = csv.reader(io.StringIO(content, newline=""), delimiter=",",
                        quotechar='"', strict=True)
    rows: list[DataRow] = []
    try:
        headers = next(reader, None)
        if not headers:
            raise DataIOError("CSV header is missing")
        if len(headers) > max_columns:
            raise DataIOError(f"CSV exceeds {max_columns} columns")
        if any(not header.strip() for header in headers):
            raise DataIOError("CSV contains blank column names")
        if len(headers) != len(set(headers)):
            raise DataIOError("CSV contains duplicate column names")
        for row_id, values in enumerate(reader, start=1):
            if row_id > max_rows:
                raise DataIOError(f"CSV exceeds {max_rows} rows")
            if len(values) != len(headers):
                raise DataIOError(f"Row {row_id} has {len(values)} fields; expected {len(headers)}")
            rows.append(DataRow(row_id=row_id, values=tuple(values)))
    except csv.Error as exc:
        raise DataIOError(f"Malformed CSV near line {reader.line_num}: {exc}") from exc
    if not rows:
        raise DataIOError("CSV contains no data rows")
    return DatasetSnapshot(path, sha256_bytes(raw_bytes), tuple(headers), tuple(rows))


def is_missing(value: str, rule: ColumnRule | None = None) -> bool:
    return not value.strip() or (rule is not None and value in rule.null_tokens)


def load_contract(
    path: str | Path,
) -> DatasetContract:

    path = Path(path)

    try:
        content = path.read_text(
            encoding="utf-8"
        )

    except (OSError, UnicodeDecodeError) as exc:
        raise DataIOError(
            f"Cannot read contract: {path}"
        ) from exc

    try:
        contract = DatasetContract.model_validate_json(
            content
        )

    except ValidationError as exc:
        raise DataIOError(
            f"Invalid dataset contract: {exc}"
        ) from exc

    return contract

@dataclass(frozen=True, slots=True)
class ReferenceDataset:

    rule: ReferenceRule

    snapshot: DatasetSnapshot

    @property
    def reference_id(self) -> str:

        return self.rule.id

    @property
    def source_hash(self) -> str:

        return self.snapshot.source_hash

    def build_lookup(
        self,
    ) -> dict[str, dict[str, str]]:

        lookup: dict[
            str,
            dict[str, str],
        ] = {}

        key_index = self.snapshot.get_column_index(
            self.rule.reference_key
        )

        for row in self.snapshot.rows:

            key = row.values[key_index]

            lookup[key] = dict(
                zip(
                    self.snapshot.headers,
                    row.values,
                )
            )

        return lookup

def validate_reference_dataset(
    snapshot: DatasetSnapshot,
    rule: ReferenceRule,
) -> None:

    required_columns = {
        rule.reference_key,
        *rule.field_map.values(),
    }

    missing_columns = (
        required_columns
        - set(snapshot.headers)
    )

    if missing_columns:
        raise DataIOError(
            f"Reference '{rule.id}' is missing columns: "
            f"{sorted(missing_columns)}"
        )

    key_index = snapshot.get_column_index(
        rule.reference_key
    )

    seen_keys: set[str] = set()

    for row in snapshot.rows:

        key = row.values[key_index]

        if is_missing(key):
            raise DataIOError(
                f"Reference '{rule.id}' contains "
                f"a missing key at row {row.row_id}"
            )

        if key in seen_keys:
            raise DataIOError(
                f"Reference '{rule.id}' contains "
                f"duplicate key: {key}"
            )

        seen_keys.add(key)

def load_reference(
    path: str | Path,
    rule: ReferenceRule,
) -> ReferenceDataset:

    snapshot = load_csv(path)

    validate_reference_dataset(
        snapshot,
        rule,
    )

    return ReferenceDataset(
        rule=rule.model_copy(deep=True),
        snapshot=snapshot,
    )

def load_references(
    contract: DatasetContract,
    reference_paths: dict[str, str | Path],
) -> dict[str, ReferenceDataset]:

    expected_ids = {
        rule.id
        for rule in contract.references
    }

    supplied_ids = set(reference_paths)

    missing_ids = expected_ids - supplied_ids

    unexpected_ids = supplied_ids - expected_ids

    if missing_ids:
        raise DataIOError(
            f"Missing reference datasets: "
            f"{sorted(missing_ids)}"
        )

    if unexpected_ids:
        raise DataIOError(
            f"Unexpected reference datasets: "
            f"{sorted(unexpected_ids)}"
        )

    references: dict[
        str,
        ReferenceDataset,
    ] = {}

    for rule in contract.references:

        references[rule.id] = load_reference(
            reference_paths[rule.id],
            rule,
        )

    return references


def get_reference_hashes(
    references: dict[str, ReferenceDataset],
) -> dict[str, str]:

    return {
        reference_id: reference.source_hash
        for reference_id, reference
        in sorted(references.items())
    }

@dataclass(frozen=True, slots=True)
class RunPaths:

    run_id: str

    root: Path

    inputs: Path

    references: Path

    artifacts: Path

    outputs: Path

    manifest: Path

    dataset: Path

    contract: Path

def generate_run_id() -> str:

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    unique_suffix = uuid4().hex[:8]

    return f"run_{timestamp}_{unique_suffix}"


def validate_identifier(value: str) -> None:

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        value,
    ):
        raise DataIOError(
            f"Invalid identifier: {value}"
        )

def create_run_directory(
    base_dir: str | Path = "runs",
    run_id: str | None = None,
) -> RunPaths:

    if run_id is None:
        run_id = generate_run_id()

    validate_identifier(run_id)

    root = Path(base_dir) / run_id

    try:
        root.mkdir(
            parents=True,
            exist_ok=False,
        )

    except FileExistsError as exc:
        raise DataIOError(
            f"Run directory already exists: {root}"
        ) from exc

    paths = RunPaths(
        run_id=run_id,
        root=root,
        inputs=root / "inputs",
        references=root / "inputs" / "references",
        artifacts=root / "artifacts",
        outputs=root / "outputs",
        manifest=root / "manifest.json",
        dataset=root / "inputs" / "dataset.csv",
        contract=root / "inputs" / "contract.json",
    )

    paths.inputs.mkdir()
    paths.references.mkdir()
    paths.artifacts.mkdir()
    paths.outputs.mkdir()

    return paths

def freeze_file(
    source: str | Path,
    destination: str | Path,
) -> str:

    source = Path(source)
    destination = Path(destination)

    try:
        raw_bytes = source.read_bytes()

    except OSError as exc:
        raise DataIOError(
            f"Cannot read input file: {source}"
        ) from exc

    expected_hash = sha256_bytes(raw_bytes)

    try:
        with destination.open("xb") as file:
            file.write(raw_bytes)

    except FileExistsError as exc:
        raise DataIOError(
            f"Frozen file already exists: {destination}"
        ) from exc

    except OSError as exc:
        raise DataIOError(
            f"Cannot freeze file: {destination}"
        ) from exc

    actual_hash = sha256_file(destination)

    if actual_hash != expected_hash:
        raise DataIOError(
            f"Frozen file hash mismatch: {destination}"
        )

    return actual_hash


@dataclass(frozen=True, slots=True)
class InputManifest:

    run_id: str

    created_at: str

    dataset_hash: str

    contract_file_hash: str

    contract_hash: str

    reference_hashes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:

        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "dataset_hash": self.dataset_hash,
            "contract_file_hash": self.contract_file_hash,
            "contract_hash": self.contract_hash,
            "reference_hashes": dict(
                self.reference_hashes
            ),
        }


@dataclass(frozen=True, slots=True)
class FrozenInputs:

    paths: RunPaths

    manifest: InputManifest

    dataset: DatasetSnapshot

    contract: DatasetContract

    references: dict[str, ReferenceDataset]

def freeze_inputs(
    dataset_path: str | Path,
    contract_path: str | Path,
    reference_paths: dict[str, str | Path],
    *,
    base_dir: str | Path = "runs",
    run_id: str | None = None,
) -> FrozenInputs:

    paths = create_run_directory(
        base_dir=base_dir,
        run_id=run_id,
    )

    try:

        # 1. Freeze the dataset.
        dataset_hash = freeze_file(
            dataset_path,
            paths.dataset,
        )

        # 2. Freeze the contract.
        contract_file_hash = freeze_file(
            contract_path,
            paths.contract,
        )

        # 3. Load the frozen inputs.
        dataset = load_csv(paths.dataset)

        contract = load_contract(paths.contract)

        if dataset.source_hash != dataset_hash:
            raise DataIOError(
                "Frozen dataset hash mismatch"
            )

        # 4. Validate reference declarations.
        expected_ids = {
            rule.id
            for rule in contract.references
        }

        supplied_ids = set(reference_paths)

        if expected_ids != supplied_ids:
            raise DataIOError(
                f"Reference IDs mismatch. "
                f"Missing: {sorted(expected_ids - supplied_ids)}; "
                f"Unexpected: {sorted(supplied_ids - expected_ids)}"
            )

        frozen_reference_paths = {}

        reference_hashes = {}

        # 5. Freeze reference files.
        for reference_id, source_path in sorted(
            reference_paths.items()
        ):

            validate_identifier(reference_id)

            destination = (
                paths.references
                / f"{reference_id}.csv"
            )

            reference_hashes[reference_id] = freeze_file(
                source_path,
                destination,
            )

            frozen_reference_paths[
                reference_id
            ] = destination

        # 6. Validate frozen references.
        references = load_references(
            contract,
            frozen_reference_paths,
        )

        if get_reference_hashes(references) != reference_hashes:
            raise DataIOError(
                "Frozen reference hash mismatch"
            )

        # 7. Build the input manifest.
        manifest = InputManifest(
            run_id=paths.run_id,
            created_at=datetime.now(
                timezone.utc
            ).isoformat(),
            dataset_hash=dataset_hash,
            contract_file_hash=contract_file_hash,
            contract_hash=contract_hash(contract),
            reference_hashes=reference_hashes,
        )

        # 8. Save the manifest.
        with paths.manifest.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                manifest.to_dict(),
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        # 9. Return the loaded investigation inputs.
        return FrozenInputs(
            paths=paths,
            manifest=manifest,
            dataset=dataset,
            contract=contract,
            references=references,
        )

    except Exception:

        # Remove the incomplete run directory.
        shutil.rmtree(
            paths.root,
            ignore_errors=True,
        )

        raise

def verify_frozen_inputs(
    frozen: FrozenInputs,
) -> None:

    paths = frozen.paths
    manifest = frozen.manifest

    expected_files = {
        paths.dataset: manifest.dataset_hash,
        paths.contract: manifest.contract_file_hash,
    }

    for reference_id, expected_hash in (
        manifest.reference_hashes.items()
    ):

        validate_identifier(reference_id)

        reference_path = (
            paths.references
            / f"{reference_id}.csv"
        )

        expected_files[
            reference_path
        ] = expected_hash

    for path, expected_hash in expected_files.items():

        if not path.is_file():
            raise DataIOError(
                f"Frozen input is missing: {path}"
            )

        actual_hash = sha256_file(path)

        if actual_hash != expected_hash:
            raise DataIOError(
                f"Input integrity check failed: {path}"
            )

    current_contract = load_contract(
        paths.contract
    )

    if (
        contract_hash(current_contract)
        != manifest.contract_hash
    ):
        raise DataIOError(
            "Canonical contract hash mismatch"
        )

    if (
        contract_hash(frozen.contract)
        != manifest.contract_hash
    ):
        raise DataIOError(
            "In-memory contract was modified"
        )

    if frozen.dataset.source_hash != manifest.dataset_hash:
        raise DataIOError(
            "In-memory dataset hash mismatch"
        )

    if (
        get_reference_hashes(frozen.references)
        != manifest.reference_hashes
    ):
        raise DataIOError(
            "In-memory reference hash mismatch"
        )

    try:
        saved_manifest = json.loads(
            paths.manifest.read_text(
                encoding="utf-8"
            )
        )

    except (OSError, ValueError) as exc:
        raise DataIOError(
            "Cannot read input manifest"
        ) from exc

    if saved_manifest != manifest.to_dict():
        raise DataIOError(
            "Input manifest was modified"
        )

