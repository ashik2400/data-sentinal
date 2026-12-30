from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any


GENERATOR_VERSION = "1.0"

Row = dict[str, str]

ORDER_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "quantity",
    "unit_price",
    "status",
    "region",
]

CUSTOMER_COLUMNS = [
    "customer_id",
    "region",
]

REGIONS = ["North", "South", "East", "West"]

STATUSES = [
    "pending",
    "shipped",
    "delivered",
    "cancelled",
]

BASE_DATE = date(2026, 1, 1)


def build_contract() -> dict[str, Any]:
    return {
        "contract_version": "1",
        "dataset_name": "orders",
        "primary_key": "order_id",
        "allow_extra_columns": False,

        "columns": {
            "order_id": {
                "type": "string",
                "nullable": False,
            },
            "customer_id": {
                "type": "string",
                "nullable": False,
                "aliases": ["customerId"],
            },
            "order_date": {
                "type": "date",
                "nullable": False,
                "canonical_format": "%Y-%m-%d",
                "accepted_formats": [
                    "%Y-%m-%d",
                    "%d/%m/%Y",
                ],
            },
            "quantity": {
                "type": "integer",
                "nullable": False,
                "min": 1,
            },
            "unit_price": {
                "type": "decimal",
                "nullable": False,
                "min": 0,
            },
            "status": {
                "type": "string",
                "nullable": False,
                "enum": STATUSES.copy(),
                "enum_aliases": {
                    "ship": "shipped",
                },
                "case_insensitive": True,
            },
            "region": {
                "type": "string",
                "nullable": False,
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

        "repair_policy": {
            "allow_exact_deduplication": True,
            "allow_reference_fill": True,
            "max_drop_fraction": 0.25,
            "max_changed_cell_fraction": 0.5,
        },
    }


def generate_customers(
    rng: random.Random,
    count: int = 20,
) -> list[Row]:

    if count < 1:
        raise ValueError("Customer count must be positive")

    return [
        {
            "customer_id": f"C{i:04d}",
            "region": rng.choice(REGIONS),
        }
        for i in range(1, count + 1)
    ]

def generate_orders(
    rng: random.Random,
    customers: list[Row],
    count: int = 50,
) -> list[Row]:

    if not customers:
        raise ValueError("Customer reference is empty")

    if not 30 <= count <= 100:
        raise ValueError("Order count must be between 30 and 100")

    orders = []

    for i in range(1, count + 1):

        customer = rng.choice(customers)

        order_date = BASE_DATE + timedelta(
            days=rng.randint(0, 364)
        )

        order = {
            "order_id": f"O{i:05d}",
            "customer_id": customer["customer_id"],
            "order_date": order_date.isoformat(),
            "quantity": str(rng.randint(1, 10)),
            "unit_price": str(rng.randint(100, 5000)),
            "status": rng.choice(STATUSES),
            "region": customer["region"],
        }

        orders.append(order)

    return orders

@dataclass
class Mutation:
    issue_code: str
    row_id: int | None
    column: str | None
    original_value: Any
    corrupted_value: Any


@dataclass
class CorruptionResult:
    rows: list[Row]
    columns: list[str]

    mutations: list[Mutation] = field(
        default_factory=list
    )

    expected_status: str = "VERIFIED"

def mutate_cell(
    result: CorruptionResult,
    index: int,
    column: str,
    new_value: str,
    issue_code: str,
) -> None:

    old_value = result.rows[index][column]

    if old_value == new_value:
        raise ValueError("Mutation must change the value")

    result.rows[index][column] = new_value

    result.mutations.append(
        Mutation(
            issue_code=issue_code,
            row_id=index + 1,
            column=column,
            original_value=old_value,
            corrupted_value=new_value,
        )
    )

def inject_exact_duplicate(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    duplicate = deepcopy(result.rows[index])

    result.rows.append(duplicate)

    result.mutations.append(
        Mutation(
            issue_code="EXACT_DUPLICATE",
            row_id=len(result.rows),
            column=None,
            original_value=None,
            corrupted_value=duplicate.copy(),
        )
    )

def inject_conflicting_duplicate(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    duplicate = deepcopy(result.rows[index])

    duplicate["quantity"] = str(
        int(duplicate["quantity"]) + 1
    )

    result.rows.append(duplicate)

    result.mutations.append(
        Mutation(
            issue_code="CONFLICTING_DUPLICATE",
            row_id=len(result.rows),
            column=None,
            original_value=None,
            corrupted_value=duplicate.copy(),
        )
    )

    result.expected_status = "ESCALATED"

def inject_enum_corruption(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    status = result.rows[index]["status"]

    corrupted = (
        "SHIP" if status == "shipped"
        else status.upper()
    )

    mutate_cell(
        result,
        index,
        "status",
        corrupted,
        "NONCANONICAL_ENUM",
    )

def inject_date_corruption(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    original = result.rows[index]["order_date"]

    parsed = date.fromisoformat(original)

    corrupted = parsed.strftime("%d/%m/%Y")

    mutate_cell(
        result,
        index,
        "order_date",
        corrupted,
        "NONCANONICAL_DATE",
    )

def inject_reference_missing(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    mutate_cell(
        result,
        index,
        "region",
        "",
        "NULL_REQUIRED",
    )

def inject_column_alias(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    source = "customer_id"
    alias = "customerId"

    result.columns = [
        alias if col == source else col
        for col in result.columns
    ]

    for row in result.rows:
        row[alias] = row.pop(source)

    result.mutations.append(
        Mutation(
            issue_code="MISSING_COLUMN",
            row_id=None,
            column=source,
            original_value=source,
            corrupted_value=alias,
        )
    )

def inject_unrecoverable_missing(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    mutate_cell(
        result,
        index,
        "unit_price",
        "",
        "NULL_REQUIRED",
    )

    result.expected_status = "ESCALATED"

def inject_invalid_value(
    result: CorruptionResult,
    rng: random.Random,
    kind: str = "enum",
) -> None:

    index = rng.randrange(len(result.rows))

    if kind == "enum":

        mutate_cell(
            result,
            index,
            "status",
            "UNKNOWN_STATUS",
            "INVALID_ENUM",
        )

    elif kind == "range":

        mutate_cell(
            result,
            index,
            "quantity",
            "-5",
            "OUT_OF_RANGE",
        )

    elif kind == "date":

        mutate_cell(
            result,
            index,
            "order_date",
            "2026-02-30",
            "INVALID_DATE",
        )

    else:
        raise ValueError(f"Unknown invalid kind: {kind}")

    result.expected_status = "ESCALATED"

def inject_legitimate_outlier(
    result: CorruptionResult,
    rng: random.Random,
) -> None:

    index = rng.randrange(len(result.rows))

    mutate_cell(
        result,
        index,
        "quantity",
        "700",
        "STATISTICAL_OUTLIER",
    )

    result.expected_status = "NO_REPAIR_NEEDED"


SMOKE_SCENARIOS = [
    "clean",
    "mixed",
    "conflicting_duplicate",
    "denied_approval",
]

DEV_SCENARIOS = [
    "clean",
    "exact_duplicate",
    "enum",
    "reference_missing",
    "mixed",
    "conflicting_duplicate",
]

TEST_SCENARIOS = (
    ["clean"] * 3
    + ["exact_duplicate"] * 3
    + ["enum"] * 3
    + ["date"] * 3
    + ["reference_missing"] * 3
    + ["column_alias"] * 2
    + ["mixed"] * 5
    + ["conflicting_duplicate"] * 2
    + ["unrecoverable_missing"] * 2
    + ["invalid_value"] * 2
    + ["outlier"] * 2
)

SPLIT_SCENARIOS = {
    "smoke": SMOKE_SCENARIOS,
    "dev": DEV_SCENARIOS,
    "test": TEST_SCENARIOS,
}

SPLIT_SEED_OFFSETS = {
    "smoke": 0,
    "dev": 10_000,
    "test": 100_000,
}

SPLIT_ID_OFFSETS = {
    "smoke": 0,
    "dev": 10,
    "test": 100,
}


def apply_corruptions(
    clean_rows: list[Row],
    scenario: str,
    rng: random.Random,
) -> CorruptionResult:

    result = CorruptionResult(
        rows=deepcopy(clean_rows),
        columns=ORDER_COLUMNS.copy(),
    )

    if scenario == "clean":

        result.expected_status = "NO_REPAIR_NEEDED"

    elif scenario == "exact_duplicate":

        inject_exact_duplicate(result, rng)

    elif scenario == "enum":

        inject_enum_corruption(result, rng)

    elif scenario == "date":

        inject_date_corruption(result, rng)

    elif scenario == "reference_missing":

        inject_reference_missing(result, rng)

    elif scenario == "column_alias":

        inject_column_alias(result, rng)

    elif scenario == "mixed":

        inject_enum_corruption(result, rng)
        inject_date_corruption(result, rng)
        inject_reference_missing(result, rng)

        # Duplicate only after cell corruptions.
        inject_exact_duplicate(result, rng)

    elif scenario == "conflicting_duplicate":

        inject_conflicting_duplicate(result, rng)

    elif scenario == "unrecoverable_missing":

        inject_unrecoverable_missing(result, rng)

    elif scenario == "invalid_value":

        kind = rng.choice(["enum", "range", "date"])

        inject_invalid_value(result, rng, kind)

    elif scenario == "outlier":

        inject_legitimate_outlier(result, rng)

    elif scenario == "denied_approval":

        inject_exact_duplicate(result, rng)

        result.expected_status = "REJECTED"

    else:

        raise ValueError(f"Unknown scenario: {scenario}")

    return result

@dataclass
class GeneratedCase:

    case_id: str
    split: str
    seed: int

    columns: list[str]

    input_rows: list[Row]
    expected_rows: list[Row] | None

    customers: list[Row]
    contract: dict[str, Any]

    incident: dict[str, Any]
    labels: dict[str, Any]

def build_expected_issues(
    mutations: list[Mutation],
) -> list[dict[str, Any]]:

    issue_keys = set()

    for mutation in mutations:

        issue_keys.add(
            (
                mutation.issue_code,
                mutation.column,
            )
        )

        if mutation.issue_code == "MISSING_COLUMN":

            issue_keys.add(
                (
                    "EXTRA_COLUMN",
                    mutation.corrupted_value,
                )
            )

    sorted_keys = sorted(
        issue_keys,
        key=lambda item: (
            item[0],
            item[1] or "",
        ),
    )

    return [
        {
            "issue_code": code,
            "column": column,
        }
        for code, column in sorted_keys
    ]

def generate_case(
    case_id: str,
    split: str,
    scenario: str,
    seed: int,
) -> GeneratedCase:

    rng = random.Random(seed)

    customers = generate_customers(
        rng,
        count=20,
    )

    clean_rows = generate_orders(
        rng,
        customers,
        count=rng.randint(30, 100),
    )

    contract = build_contract()

    corrupted = apply_corruptions(
        clean_rows,
        scenario,
        rng,
    )

    if corrupted.expected_status in {
        "ESCALATED",
        "REJECTED",
    }:

        expected_rows = None

    elif scenario == "outlier":

        # A legitimate outlier must be preserved.
        expected_rows = deepcopy(corrupted.rows)

    else:

        expected_rows = deepcopy(clean_rows)

    incident = {
        "case_id": case_id,
        "description": (
            "Investigate the supplied order dataset "
            "against its quality contract and approved "
            "customer reference. Identify issues and "
            "propose safe repairs where supported."
        ),
    }

    labels = {
        "case_id": case_id,
        "split": split,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "scenario": scenario,

        "expected_status": corrupted.expected_status,

        "expected_issues": build_expected_issues(
            corrupted.mutations
        ),

        "original_row_count": len(clean_rows),

        "input_row_count": len(corrupted.rows),

        "expected_row_count": (
            len(expected_rows)
            if expected_rows is not None
            else None
        ),

        "mutations": [
            {
                "issue_code": mutation.issue_code,
                "row_id": mutation.row_id,
                "column": mutation.column,
                "original_value": mutation.original_value,
                "corrupted_value": mutation.corrupted_value,
            }
            for mutation in corrupted.mutations
        ],
    }

    return GeneratedCase(
        case_id=case_id,
        split=split,
        seed=seed,
        columns=corrupted.columns,
        input_rows=corrupted.rows,
        expected_rows=expected_rows,
        customers=customers,
        contract=contract,
        incident=incident,
        labels=labels,
    )

def generate_split(
    split: str,
    base_seed: int = 42,
) -> list[GeneratedCase]:

    if split not in SPLIT_SCENARIOS:
        raise ValueError(f"Unknown split: {split}")

    scenarios = SPLIT_SCENARIOS[split]

    cases = []

    for index, scenario in enumerate(
        scenarios,
        start=1,
    ):

        seed = (
            base_seed
            + SPLIT_SEED_OFFSETS[split]
            + index
        )

        case_number = (
            SPLIT_ID_OFFSETS[split]
            + index
        )

        case_id = f"case_{case_number:04d}"

        case = generate_case(
            case_id=case_id,
            split=split,
            scenario=scenario,
            seed=seed,
        )

        cases.append(case)

    return cases


def write_csv(
    path: Path,
    rows: list[Row],
    columns: list[str],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            lineterminator="\n",
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(
    path: Path,
    payload: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )

        file.write("\n")

def file_sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()



def save_case(
    case: GeneratedCase,
    data_dir: Path,
) -> dict[str, Any]:

    case_dir = (
        data_dir
        / "cases"
        / case.split
        / case.case_id
    )

    truth_dir = (
        data_dir
        / "truth"
        / case.split
        / case.case_id
    )

    if case_dir.exists() or truth_dir.exists():
        raise FileExistsError(
            f"Case already exists: {case.case_id}"
        )

    case_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    truth_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    input_path = case_dir / "input.csv"
    contract_path = case_dir / "contract.json"
    reference_path = case_dir / "customers.csv"
    incident_path = case_dir / "incident.json"

    expected_path = truth_dir / "expected.csv"
    labels_path = truth_dir / "labels.json"

    # Agent-visible files

    write_csv(
        input_path,
        case.input_rows,
        case.columns,
    )

    write_json(
        contract_path,
        case.contract,
    )

    write_csv(
        reference_path,
        case.customers,
        CUSTOMER_COLUMNS,
    )

    write_json(
        incident_path,
        case.incident,
    )

    # Evaluator-only files

    labels = deepcopy(case.labels)

    expected_hash = None

    if case.expected_rows is not None:

        write_csv(
            expected_path,
            case.expected_rows,
            ORDER_COLUMNS,
        )

        expected_hash = file_sha256(
            expected_path
        )

    labels["expected_csv_hash"] = expected_hash

    write_json(
        labels_path,
        labels,
    )

    return {
        "case_id": case.case_id,
        "split": case.split,
        "seed": case.seed,

        "input_hash": file_sha256(input_path),

        "contract_file_hash": file_sha256(
            contract_path
        ),

        "reference_hashes": {
            "customers": file_sha256(
                reference_path
            ),
        },

        "incident_hash": file_sha256(
            incident_path
        ),

        "labels_hash": file_sha256(
            labels_path
        ),

        "expected_csv_hash": expected_hash,
    }


def save_split(
    split: str,
    data_dir: Path,
    base_seed: int = 42,
) -> dict[str, Any]:

    if split not in SPLIT_SCENARIOS:
        raise ValueError(
            f"Unknown split: {split}"
        )

    manifest_path = (
        data_dir
        / "manifests"
        / f"{split}.json"
    )

    if manifest_path.exists():
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}. "
            "Refusing to overwrite generated benchmark."
        )

    cases = generate_split(
        split=split,
        base_seed=base_seed,
    )

    # Check for existing cases before writing anything.

    for case in cases:

        for directory in ("cases", "truth"):

            target = (
                data_dir
                / directory
                / split
                / case.case_id
            )

            if target.exists():
                raise FileExistsError(
                    f"Existing case directory: {target}"
                )

    entries = []
    status_counts = {}
    scenario_counts = {}

    for case in cases:

        entry = save_case(
            case,
            data_dir,
        )

        entries.append(entry)

        status = case.labels["expected_status"]
        scenario = case.labels["scenario"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

        scenario_counts[scenario] = (
            scenario_counts.get(scenario, 0) + 1
        )

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "split": split,
        "base_seed": base_seed,
        "case_count": len(cases),

        "validation_status": "PENDING_QUALITY_CHECKS",

        "status_counts": status_counts,
        "scenario_counts": scenario_counts,

        "cases": entries,
    }

    write_json(
        manifest_path,
        manifest,
    )

    return manifest


def verify_manifest(
    split: str,
    data_dir: Path,
) -> list[str]:

    if split not in SPLIT_SCENARIOS:
        raise ValueError(
            f"Unknown split: {split}"
        )

    manifest_path = (
        data_dir
        / "manifests"
        / f"{split}.json"
    )

    with manifest_path.open(
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    errors = []

    if manifest["split"] != split:
        errors.append("Manifest split mismatch")

    if manifest["case_count"] != len(
        manifest["cases"]
    ):
        errors.append("Manifest case count mismatch")

    expected_ids = {
        f"case_{SPLIT_ID_OFFSETS[split] + i:04d}"
        for i in range(
            1,
            len(SPLIT_SCENARIOS[split]) + 1,
        )
    }

    actual_ids = [
        entry["case_id"]
        for entry in manifest["cases"]
    ]

    if (
        set(actual_ids) != expected_ids
        or len(actual_ids) != len(expected_ids)
    ):
        errors.append("Unexpected or duplicate case IDs")
        return errors

    for entry in manifest["cases"]:

        case_id = entry["case_id"]

        case_dir = (
            data_dir / "cases" / split / case_id
        )

        truth_dir = (
            data_dir / "truth" / split / case_id
        )

        checks = {
            case_dir / "input.csv":
                entry["input_hash"],

            case_dir / "contract.json":
                entry["contract_file_hash"],

            case_dir / "customers.csv":
                entry["reference_hashes"]["customers"],

            case_dir / "incident.json":
                entry["incident_hash"],

            truth_dir / "labels.json":
                entry["labels_hash"],
        }

        expected_path = truth_dir / "expected.csv"

        if entry["expected_csv_hash"] is not None:

            checks[expected_path] = (
                entry["expected_csv_hash"]
            )

        elif expected_path.exists():

            errors.append(
                f"Unexpected expected CSV: {case_id}"
            )

        for path, expected_hash in checks.items():

            if not path.is_file():

                errors.append(
                    f"Missing file: {path}"
                )

                continue

            actual_hash = file_sha256(path)

            if actual_hash != expected_hash:

                errors.append(
                    f"Hash mismatch: {path}"
                )

    return errors 
def load_generator_settings(
    config_path: Path,
) -> tuple[Path, int]:

    import yaml

    with config_path.open(
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must be a mapping"
        )

    data_dir = Path(
        config.get("paths", {}).get(
            "data_dir",
            "data",
        )
    )

    seed = config.get(
        "evaluation", {}
    ).get("seed", 42)

    if type(seed) is not int:
        raise ValueError(
            "Evaluation seed must be an integer"
        )

    return data_dir, seed

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate reproducible DataSentinel "
            "synthetic data-quality incidents."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration",
    )

    parser.add_argument(
        "--split",
        choices=["smoke", "dev", "test", "all"],
        default="smoke",
        help="Dataset split to generate",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override configuration seed",
    )

    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing manifests without generating data",
    )

    args = parser.parse_args()

    try:

        data_dir, config_seed = (
            load_generator_settings(args.config)
        )

        seed = (
            args.seed
            if args.seed is not None
            else config_seed
        )

        splits = (
            ["smoke", "dev", "test"]
            if args.split == "all"
            else [args.split]
        )

        print("=" * 60)
        print("DataSentinel Dataset Generation")
        print("=" * 60)

        print(f"Data directory: {data_dir}")
        print(f"Base seed: {seed}")
        print(f"Splits: {splits}")

        total_cases = 0

        for split in splits:

            print(f"\nSplit: {split}")

            if args.verify:

                errors = verify_manifest(
                    split,
                    data_dir,
                )

                if errors:

                    for error in errors:
                        print(f"ERROR: {error}")

                    raise ValueError(
                        f"Manifest verification failed: {split}"
                    )

                print("Manifest verification passed")

                continue

            manifest = save_split(
                split=split,
                data_dir=data_dir,
                base_seed=seed,
            )

            total_cases += manifest["case_count"]

            print(
                f"Generated cases: "
                f"{manifest['case_count']}"
            )

            print("\nExpected outcomes:")

            for status, count in sorted(
                manifest["status_counts"].items()
            ):

                print(f"  {status}: {count}")

            errors = verify_manifest(
                split,
                data_dir,
            )

            if errors:

                raise ValueError(
                    "\n".join(errors)
                )

            print("\nManifest verification passed")

        if not args.verify:

            print("\n" + "=" * 60)
            print(f"Total generated cases: {total_cases}")
            print("Quality validation: PENDING")
            print("Dataset generation completed.")
            print("=" * 60)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:

        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()