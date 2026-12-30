import csv
import json
import random

import pytest

from src.generate_data import (
    ORDER_COLUMNS,
    STATUSES,
    SPLIT_SCENARIOS,
    generate_customers,
    generate_orders,
    generate_case,
    generate_split,
    apply_corruptions,
    save_split,
    verify_manifest,
    file_sha256,
)

def test_customer_generation():

    rng = random.Random(42)
    customers = generate_customers(rng, count=20)

    assert len(customers) == 20

    ids = [c["customer_id"] for c in customers]

    assert len(set(ids)) == 20


def test_clean_orders():

    rng = random.Random(42)

    customers = generate_customers(rng)
    orders = generate_orders(rng, customers, count=50)

    reference = {
        c["customer_id"]: c["region"]
        for c in customers
    }

    assert len(orders) == 50

    assert len({
        row["order_id"] for row in orders
    }) == 50

    for row in orders:

        assert set(row) == set(ORDER_COLUMNS)
        assert int(row["quantity"]) >= 1
        assert float(row["unit_price"]) >= 0
        assert row["status"] in STATUSES

        assert row["region"] == reference[
            row["customer_id"]
        ]


@pytest.mark.parametrize("count", [0, 29, 101])
def test_invalid_order_count(count):

    rng = random.Random(42)
    customers = generate_customers(rng)

    with pytest.raises(ValueError):
        generate_orders(rng, customers, count)



@pytest.fixture
def clean_rows():

    rng = random.Random(42)
    customers = generate_customers(rng)

    return generate_orders(
        rng, customers, count=50
    )


def test_exact_duplicate(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "exact_duplicate",
        random.Random(42),
    )

    assert len(result.rows) == 51
    assert result.rows[-1] in result.rows[:-1]
    assert result.expected_status == "VERIFIED"

    assert result.mutations[0].issue_code == (
        "EXACT_DUPLICATE"
    )


def test_conflicting_duplicate(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "conflicting_duplicate",
        random.Random(42),
    )

    duplicate = result.rows[-1]

    original = next(
        row for row in clean_rows
        if row["order_id"] == duplicate["order_id"]
    )

    assert duplicate != original
    assert result.expected_status == "ESCALATED"


def test_enum_corruption(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "enum",
        random.Random(42),
    )

    mutation = result.mutations[0]

    assert mutation.column == "status"
    assert mutation.issue_code == "NONCANONICAL_ENUM"
    assert mutation.original_value in STATUSES
    assert mutation.corrupted_value not in STATUSES


def test_date_corruption(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "date",
        random.Random(42),
    )

    mutation = result.mutations[0]

    assert mutation.column == "order_date"
    assert "/" in mutation.corrupted_value
    assert mutation.issue_code == "NONCANONICAL_DATE"


def test_reference_missing(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "reference_missing",
        random.Random(42),
    )

    mutation = result.mutations[0]

    assert mutation.column == "region"
    assert mutation.corrupted_value == ""
    assert result.expected_status == "VERIFIED"


def test_column_alias(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "column_alias",
        random.Random(42),
    )

    assert "customerId" in result.columns
    assert "customer_id" not in result.columns

    for row in result.rows:

        assert "customerId" in row
        assert "customer_id" not in row


def test_unrecoverable_missing(clean_rows):

    result = apply_corruptions(
        clean_rows,
        "unrecoverable_missing",
        random.Random(42),
    )

    mutation = result.mutations[0]

    assert mutation.column == "unit_price"
    assert mutation.corrupted_value == ""
    assert result.expected_status == "ESCALATED"


def test_original_data_not_modified(clean_rows):

    original = [row.copy() for row in clean_rows]

    apply_corruptions(
        clean_rows,
        "mixed",
        random.Random(42),
    )

    assert clean_rows == original



@pytest.mark.parametrize(
    "scenario,expected_status",
    [
        ("clean", "NO_REPAIR_NEEDED"),
        ("exact_duplicate", "VERIFIED"),
        ("enum", "VERIFIED"),
        ("date", "VERIFIED"),
        ("reference_missing", "VERIFIED"),
        ("column_alias", "VERIFIED"),
        ("mixed", "VERIFIED"),
        ("conflicting_duplicate", "ESCALATED"),
        ("unrecoverable_missing", "ESCALATED"),
        ("invalid_value", "ESCALATED"),
        ("outlier", "NO_REPAIR_NEEDED"),
        ("denied_approval", "REJECTED"),
    ],
)
def test_expected_status(scenario, expected_status):

    case = generate_case(
        "case_0001",
        "smoke",
        scenario,
        42,
    )

    assert case.labels["expected_status"] == expected_status

    if expected_status in {"ESCALATED", "REJECTED"}:

        assert case.expected_rows is None

    else:

        assert case.expected_rows is not None


def test_outlier_preserved():

    case = generate_case(
        "case_0001",
        "test",
        "outlier",
        42,
    )

    assert case.expected_rows == case.input_rows

    assert any(
        row["quantity"] == "700"
        for row in case.expected_rows
    )


def test_mixed_corruption():

    case = generate_case(
        "case_0001",
        "smoke",
        "mixed",
        42,
    )

    codes = {
        issue["issue_code"]
        for issue in case.labels["expected_issues"]
    }

    assert codes == {
        "EXACT_DUPLICATE",
        "NONCANONICAL_ENUM",
        "NONCANONICAL_DATE",
        "NULL_REQUIRED",
    }

    assert len(case.input_rows) == (
        len(case.expected_rows) + 1
    )


@pytest.mark.parametrize(
    "split,count",
    [
        ("smoke", 4),
        ("dev", 6),
        ("test", 30),
    ],
)
def test_split_counts(split, count):

    assert len(generate_split(split)) == count


@pytest.mark.parametrize(
    "split",
    ["smoke", "dev", "test"],
)
def test_reproducibility(split):

    first = generate_split(split, 42)
    second = generate_split(split, 42)

    assert first == second


def test_different_seeds():

    assert generate_split("test", 42) != (
        generate_split("test", 43)
    )


def test_split_seed_isolation():

    dev_seeds = {
        case.seed for case in generate_split("dev")
    }

    test_seeds = {
        case.seed for case in generate_split("test")
    }

    assert dev_seeds.isdisjoint(test_seeds)


def test_unique_case_ids():

    ids = [
        case.case_id
        for split in SPLIT_SCENARIOS
        for case in generate_split(split)
    ]

    assert len(ids) == len(set(ids)) == 40


def test_save_split(tmp_path):

    manifest = save_split("smoke", tmp_path)

    assert manifest["case_count"] == 4

    assert (
        tmp_path / "manifests" / "smoke.json"
    ).is_file()

    assert verify_manifest("smoke", tmp_path) == []


def test_ground_truth_separation(tmp_path):

    save_split("smoke", tmp_path)

    case_dir = (
        tmp_path / "cases" / "smoke" / "case_0001"
    )

    truth_dir = (
        tmp_path / "truth" / "smoke" / "case_0001"
    )

    assert {p.name for p in case_dir.iterdir()} == {
        "input.csv",
        "contract.json",
        "customers.csv",
        "incident.json",
    }

    assert (truth_dir / "labels.json").exists()
    assert (truth_dir / "expected.csv").exists()

    assert not (case_dir / "labels.json").exists()
    assert not (case_dir / "expected.csv").exists()


def test_manifest_detects_tampering(tmp_path):

    save_split("smoke", tmp_path)

    path = (
        tmp_path
        / "cases"
        / "smoke"
        / "case_0001"
        / "input.csv"
    )

    with path.open("a", encoding="utf-8") as file:
        file.write("tampered data\n")

    errors = verify_manifest("smoke", tmp_path)

    assert any(
        "Hash mismatch" in error
        for error in errors
    )


def test_manifest_detects_missing_file(tmp_path):

    save_split("smoke", tmp_path)

    path = (
        tmp_path
        / "cases"
        / "smoke"
        / "case_0001"
        / "input.csv"
    )

    path.unlink()

    errors = verify_manifest("smoke", tmp_path)

    assert any(
        "Missing file" in error
        for error in errors
    )


def test_prevent_overwrite(tmp_path):

    save_split("smoke", tmp_path)

    with pytest.raises(FileExistsError):
        save_split("smoke", tmp_path)


def test_expected_csv_hash(tmp_path):

    save_split("smoke", tmp_path)

    truth_dir = (
        tmp_path / "truth" / "smoke" / "case_0001"
    )

    labels = json.loads(
        (truth_dir / "labels.json").read_text(
            encoding="utf-8"
        )
    )

    assert labels["expected_csv_hash"] == file_sha256(
        truth_dir / "expected.csv"
    )


def test_saved_csv_header(tmp_path):

    save_split("smoke", tmp_path)

    path = (
        tmp_path
        / "cases"
        / "smoke"
        / "case_0001"
        / "input.csv"
    )

    with path.open(encoding="utf-8", newline="") as file:

        reader = csv.DictReader(file)

        assert reader.fieldnames == ORDER_COLUMNS

