import json

import pytest

from src.contracts import ColumnRule

from src.data_io import (
    DataIOError,
    load_csv,
    is_missing,
    sha256_bytes,
    sha256_file,
    canonical_json_hash,
    contract_hash,
    load_contract,
    load_reference,
    load_references,
    get_reference_hashes,
    create_run_directory,
    freeze_file,
    freeze_inputs,
    verify_frozen_inputs,
)

@pytest.fixture
def sample_files(tmp_path):

    dataset_path = tmp_path / "orders.csv"
    contract_path = tmp_path / "contract.json"
    reference_path = tmp_path / "customers.csv"

    dataset_path.write_text(
        "order_id,customer_id,quantity,region\n"
        "0001,C001,5,North\n"
        "0002,C002,10,\n"
        "0003,C003,2,South\n",
        encoding="utf-8",
    )

    contract_data = {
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
            },
            "quantity": {
                "type": "integer",
                "nullable": False,
                "min": 1,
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
                    "region": "region"
                },
            }
        ],
    }

    contract_path.write_text(
        json.dumps(contract_data),
        encoding="utf-8",
    )

    reference_path.write_text(
        "customer_id,region\n"
        "C001,North\n"
        "C002,West\n"
        "C003,South\n",
        encoding="utf-8",
    )

    return {
        "dataset": dataset_path,
        "contract": contract_path,
        "reference": reference_path,
        "runs": tmp_path / "runs",
    }


@pytest.fixture
def frozen_inputs(sample_files):

    return freeze_inputs(
        sample_files["dataset"],
        sample_files["contract"],
        {
            "customers": sample_files["reference"]
        },
        base_dir=sample_files["runs"],
    )


def test_load_valid_csv(sample_files):

    dataset = load_csv(sample_files["dataset"])

    assert dataset.row_count == 3
    assert dataset.column_count == 4

    assert dataset.headers == (
        "order_id",
        "customer_id",
        "quantity",
        "region",
    )


def test_preserve_leading_zeros(sample_files):

    dataset = load_csv(sample_files["dataset"])

    assert dataset.get_column_values("order_id") == [
        "0001",
        "0002",
        "0003",
    ]


def test_preserve_numeric_strings(sample_files):

    dataset = load_csv(sample_files["dataset"])

    assert dataset.get_column_values("quantity") == [
        "5",
        "10",
        "2",
    ]


def test_stable_row_ids(sample_files):

    dataset = load_csv(sample_files["dataset"])

    assert [
        row.row_id for row in dataset.rows
    ] == [1, 2, 3]


def test_dataset_to_records(sample_files):

    dataset = load_csv(sample_files["dataset"])

    records = dataset.to_records()

    assert records[0]["order_id"] == "0001"
    assert records[1]["region"] == ""


def test_unknown_column(sample_files):

    dataset = load_csv(sample_files["dataset"])

    with pytest.raises(DataIOError):

        dataset.get_column_values("unknown")


def test_missing_csv(tmp_path):

    with pytest.raises(DataIOError):

        load_csv(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "id,name\n",
        "id,id\n1,2\n",
        "id,\n1,John\n",
        "id,name\n1\n",
        "id,name\n1,John,extra\n",
        'id,name\n1,"unclosed\n',
        "id,name\n1,Jo\x00hn\n",
    ],
)
def test_invalid_csv(tmp_path, content):

    path = tmp_path / "invalid.csv"

    path.write_text(
        content,
        encoding="utf-8",
    )

    with pytest.raises(DataIOError):

        load_csv(path)


def test_invalid_encoding(tmp_path):

    path = tmp_path / "invalid.csv"

    path.write_bytes(b"id,name\n1,\xff\n")

    with pytest.raises(DataIOError):

        load_csv(path)


def test_row_limit(sample_files):

    with pytest.raises(DataIOError):

        load_csv(
            sample_files["dataset"],
            max_rows=2,
        )


def test_column_limit(sample_files):

    with pytest.raises(DataIOError):

        load_csv(
            sample_files["dataset"],
            max_columns=3,
        )


def test_quoted_csv_values(tmp_path):

    path = tmp_path / "quoted.csv"

    path.write_text(
        'id,name\n1,"John, Smith"\n',
        encoding="utf-8",
    )

    dataset = load_csv(path)

    assert dataset.rows[0].values == (
        "1",
        "John, Smith",
    )


@pytest.mark.parametrize(
    "value",
    ["", " ", "   ", "\t"],
)
def test_missing_values(value):

    assert is_missing(value) is True


@pytest.mark.parametrize(
    "value",
    ["NA", "null", "None", "0", "false"],
)
def test_literal_values_are_preserved(value):

    assert is_missing(value) is False


def test_custom_null_tokens():

    rule = ColumnRule(
        type="string",
        nullable=True,
        null_tokens=["NA", "UNKNOWN"],
    )

    assert is_missing("NA", rule) is True
    assert is_missing("UNKNOWN", rule) is True
    assert is_missing("null", rule) is False


def test_sha256_deterministic():

    assert sha256_bytes(b"hello") == sha256_bytes(
        b"hello"
    )


def test_sha256_changes():

    assert sha256_bytes(b"hello") != sha256_bytes(
        b"world"
    )


def test_file_hash(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_bytes(b"hello")

    assert sha256_file(path) == sha256_bytes(
        b"hello"
    )


def test_file_hash_changes(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_bytes(b"original")

    original_hash = sha256_file(path)

    path.write_bytes(b"modified")

    assert sha256_file(path) != original_hash


def test_canonical_json_hash():

    first = {
        "a": 1,
        "b": 2,
    }

    second = {
        "b": 2,
        "a": 1,
    }

    assert canonical_json_hash(first) == (
        canonical_json_hash(second)
    )

def test_load_contract(sample_files):

    contract = load_contract(
        sample_files["contract"]
    )

    assert contract.dataset_name == "orders"
    assert contract.primary_key == "order_id"
    assert len(contract.columns) == 4


def test_invalid_contract_json(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "{invalid json}",
        encoding="utf-8",
    )

    with pytest.raises(DataIOError):

        load_contract(path)


def test_invalid_contract_schema(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(DataIOError):

        load_contract(path)


def test_contract_hash_format_independent(
    sample_files,
):

    path = sample_files["contract"]

    first = load_contract(path)

    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    path.write_text(
        json.dumps(content, indent=4),
        encoding="utf-8",
    )

    second = load_contract(path)

    assert contract_hash(first) == contract_hash(
        second
    )


def test_load_reference(sample_files):

    contract = load_contract(
        sample_files["contract"]
    )

    reference = load_reference(
        sample_files["reference"],
        contract.references[0],
    )

    lookup = reference.build_lookup()

    assert reference.reference_id == "customers"
    assert lookup["C002"]["region"] == "West"


@pytest.mark.parametrize(
    "content",
    [
        "customer_id,region\nC001,North\nC001,South\n",
        "customer_id,region\nC001,North\nC001,North\n",
        "customer_id,region\n,North\n",
        "customer_id,region\n   ,North\n",
        "customer_id\nC001\n",
        "region\nNorth\n",
    ],
)
def test_invalid_reference(
    sample_files,
    content,
):

    contract = load_contract(
        sample_files["contract"]
    )

    path = sample_files["reference"]

    path.write_text(
        content,
        encoding="utf-8",
    )

    with pytest.raises(DataIOError):

        load_reference(
            path,
            contract.references[0],
        )


def test_missing_reference(sample_files):

    contract = load_contract(
        sample_files["contract"]
    )

    with pytest.raises(DataIOError):

        load_references(contract, {})


def test_unexpected_reference(sample_files):

    contract = load_contract(
        sample_files["contract"]
    )

    with pytest.raises(DataIOError):

        load_references(
            contract,
            {
                "customers": sample_files["reference"],
                "unknown": sample_files["reference"],
            },
        )


def test_reference_hashes(sample_files):

    contract = load_contract(
        sample_files["contract"]
    )

    references = load_references(
        contract,
        {
            "customers": sample_files["reference"]
        },
    )

    hashes = get_reference_hashes(references)

    assert hashes == {
        "customers": sha256_file(
            sample_files["reference"]
        )
    }

def test_create_run_directory(tmp_path):

    paths = create_run_directory(
        base_dir=tmp_path,
        run_id="test_run",
    )

    assert paths.root.is_dir()
    assert paths.inputs.is_dir()
    assert paths.references.is_dir()
    assert paths.artifacts.is_dir()
    assert paths.outputs.is_dir()


def test_duplicate_run_id(tmp_path):

    create_run_directory(
        base_dir=tmp_path,
        run_id="test_run",
    )

    with pytest.raises(DataIOError):

        create_run_directory(
            base_dir=tmp_path,
            run_id="test_run",
        )


@pytest.mark.parametrize(
    "run_id",
    [
        "../unsafe",
        "folder/name",
        "folder\\name",
        "",
        "invalid name",
    ],
)
def test_invalid_run_id(tmp_path, run_id):

    with pytest.raises(DataIOError):

        create_run_directory(
            base_dir=tmp_path,
            run_id=run_id,
        )


def test_freeze_file(tmp_path):

    source = tmp_path / "source.txt"
    destination = tmp_path / "frozen.txt"

    source.write_bytes(b"original content")

    result = freeze_file(
        source,
        destination,
    )

    assert destination.read_bytes() == (
        source.read_bytes()
    )

    assert result == sha256_file(source)


def test_freeze_file_no_overwrite(tmp_path):

    source = tmp_path / "source.txt"
    destination = tmp_path / "frozen.txt"

    source.write_bytes(b"original")
    destination.write_bytes(b"existing")

    with pytest.raises(DataIOError):

        freeze_file(
            source,
            destination,
        )

    assert destination.read_bytes() == b"existing"


def test_freeze_inputs(
    sample_files,
    frozen_inputs,
):

    frozen = frozen_inputs

    assert frozen.dataset.row_count == 3

    assert frozen.paths.dataset.is_file()
    assert frozen.paths.contract.is_file()
    assert frozen.paths.manifest.is_file()

    assert (
        frozen.paths.references / "customers.csv"
    ).is_file()

    assert frozen.paths.dataset.read_bytes() == (
        sample_files["dataset"].read_bytes()
    )

    assert frozen.manifest.dataset_hash == (
        sha256_file(sample_files["dataset"])
    )


def test_manifest_contents(frozen_inputs):

    frozen = frozen_inputs

    saved = json.loads(
        frozen.paths.manifest.read_text(
            encoding="utf-8"
        )
    )

    assert saved == frozen.manifest.to_dict()

    assert saved["run_id"] == frozen.paths.run_id

    assert saved["contract_hash"] == contract_hash(
        frozen.contract
    )


def test_failed_run_cleanup(sample_files):

    with pytest.raises(DataIOError):

        freeze_inputs(
            sample_files["dataset"],
            sample_files["contract"],
            {},
            base_dir=sample_files["runs"],
            run_id="failed_run",
        )

    assert not (
        sample_files["runs"] / "failed_run"
    ).exists()


def test_valid_input_integrity(frozen_inputs):

    verify_frozen_inputs(frozen_inputs)


def test_original_input_can_change(
    sample_files,
    frozen_inputs,
):

    sample_files["dataset"].write_text(
        "modified original",
        encoding="utf-8",
    )

    # The frozen copy remains unchanged.
    verify_frozen_inputs(frozen_inputs)


@pytest.mark.parametrize(
    "target",
    [
        "dataset",
        "contract",
        "reference",
        "manifest",
    ],
)
def test_detect_input_tampering(
    frozen_inputs,
    target,
):

    frozen = frozen_inputs

    paths = {
        "dataset": frozen.paths.dataset,
        "contract": frozen.paths.contract,
        "reference": (
            frozen.paths.references / "customers.csv"
        ),
        "manifest": frozen.paths.manifest,
    }

    paths[target].write_text(
        "tampered content",
        encoding="utf-8",
    )

    with pytest.raises(DataIOError):

        verify_frozen_inputs(frozen)


def test_detect_deleted_input(frozen_inputs):

    frozen_inputs.paths.dataset.unlink()

    with pytest.raises(DataIOError):

        verify_frozen_inputs(frozen_inputs)


def test_detect_modified_memory_contract(
    frozen_inputs,
):

    frozen_inputs.contract.dataset_name = (
        "modified_orders"
    )

    with pytest.raises(DataIOError):

        verify_frozen_inputs(frozen_inputs)

