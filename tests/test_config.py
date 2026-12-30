import pytest
from pydantic import ValidationError

from src.config import (
    RuntimeConfig,
    DataConfig,
    RepairConfig,
    load_config,
)


def test_load_config():
    config = load_config()

    assert config.runtime.provider == "groq"
    assert config.data.max_rows == 10000
    assert config.repair.require_approval is True


def test_runtime_defaults():
    config = RuntimeConfig()

    assert config.max_model_calls == 16
    assert config.max_tool_calls == 24


def test_invalid_model_call_limit():
    with pytest.raises(ValidationError):
        RuntimeConfig(max_model_calls=0)


def test_invalid_row_limit():
    with pytest.raises(ValidationError):
        DataConfig(max_rows=-1)


def test_invalid_drop_fraction():
    with pytest.raises(ValidationError):
        RepairConfig(max_drop_fraction=1.5)


def test_invalid_changed_cell_fraction():
    with pytest.raises(ValidationError):
        RepairConfig(max_changed_cell_fraction=-0.1)


def test_unknown_configuration_field():
    with pytest.raises(ValidationError):
        RuntimeConfig(unknown_field=10)


def test_approval_cannot_be_disabled():
    with pytest.raises(ValidationError):
        RepairConfig(require_approval=False)


def test_api_key_not_serialized():
    config = load_config()

    assert "groq_api_key" not in config.model_dump()


def test_paths_are_absolute():
    config = load_config()

    assert config.paths.data_dir.is_absolute()
    assert config.paths.runs_dir.is_absolute()
    assert config.paths.results_dir.is_absolute()


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_yaml_structure(tmp_path):
    config_path = tmp_path / "invalid.yaml"

    config_path.write_text(
        "- item1\n- item2",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_config(config_path)