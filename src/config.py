import argparse
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "default.yaml"
)


# --------------------------------------------------
# 1. Base configuration model
# --------------------------------------------------

class ConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------
# 2. Runtime configuration
# --------------------------------------------------

class RuntimeConfig(ConfigBase):
    provider: Literal["groq"] = "groq"
    model: str = ""

    temperature: float = Field(
        default=0, ge=0, le=2
    )

    request_timeout_s: int = Field(default=35, gt=0)

    max_provider_retries: int = Field(default=1, ge=0)
    max_model_calls: int = Field(default=16, gt=0)
    max_tool_calls: int = Field(default=24, gt=0)

    max_agent_tool_rounds: int = Field(
        default=2, gt=0
    )

    max_plan_attempts: int = Field(default=2, gt=0)
    max_reinvestigations: int = Field(default=1, ge=0)

    max_verification_retries: int = Field(
        default=1, ge=0
    )

    max_graph_steps: int = Field(default=60, gt=0)
    deadline_s: int = Field(default=180, gt=0)

    enable_langsmith: bool = False


# --------------------------------------------------
# 3. Dataset configuration
# --------------------------------------------------

class DataConfig(ConfigBase):
    max_rows: int = Field(default=10000, gt=0)
    max_columns: int = Field(default=50, gt=0)

    max_file_bytes: int = Field(
        default=5000000, gt=0
    )

    evidence_sample_limit: int = Field(
        default=10, gt=0
    )

    outlier_iqr_multiplier: float = Field(
        default=1.5, gt=0
    )

    min_numeric_outlier_samples: int = Field(
        default=8, ge=4
    )


# --------------------------------------------------
# 4. Repair configuration
# --------------------------------------------------

class RepairConfig(ConfigBase):
    max_operations: int = Field(default=8, gt=0)

    max_drop_fraction: float = Field(
        default=0.25, ge=0, le=1
    )

    max_changed_cell_fraction: float = Field(
        default=0.5, ge=0, le=1
    )

    require_approval: Literal[True] = True


# --------------------------------------------------
# 5. Path configuration
# --------------------------------------------------

class PathsConfig(ConfigBase):
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")
    results_dir: Path = Path("results")


# --------------------------------------------------
# 6. Evaluation configuration
# --------------------------------------------------

class EvaluationConfig(ConfigBase):
    seed: int = 42
    dev_cases: int = Field(default=6, gt=0)
    test_cases: int = Field(default=30, gt=0)
    benchmark_approval: bool = True
    repetitions: int = Field(default=1, gt=0)


# --------------------------------------------------
# 7. Main application configuration
# --------------------------------------------------

class AppConfig(ConfigBase):
    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig
    )

    data: DataConfig = Field(
        default_factory=DataConfig
    )

    repair: RepairConfig = Field(
        default_factory=RepairConfig
    )

    paths: PathsConfig = Field(
        default_factory=PathsConfig
    )

    evaluation: EvaluationConfig = Field(
        default_factory=EvaluationConfig
    )

    groq_api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )


# --------------------------------------------------
# 8. Resolve project paths
# --------------------------------------------------

def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


# --------------------------------------------------
# 9. Load configuration
# --------------------------------------------------

def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    require_llm: bool = False,
) -> AppConfig:

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False,
    )

    config_path = resolve_path(Path(config_path))

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open(
        "r", encoding="utf-8"
    ) as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError(
            "Configuration must be a YAML mapping."
        )

    if "groq_api_key" in raw_config:
        raise ValueError(
            "API keys must not be stored in YAML."
        )

    # Environment variables override YAML settings.
    runtime = raw_config.setdefault("runtime", {})

    if not isinstance(runtime, dict):
        raise ValueError(
            "Runtime configuration must be a mapping."
        )

    provider = os.getenv("LLM_PROVIDER")
    model = os.getenv("LLM_MODEL")

    if provider:
        runtime["provider"] = provider

    if model:
        runtime["model"] = model

    tracing = os.getenv("LANGSMITH_TRACING")

    if tracing is not None:
        normalized = tracing.strip().lower()

        if normalized not in {
            "true", "false", "1", "0"
        }:
            raise ValueError(
                "Invalid LANGSMITH_TRACING value."
            )

        runtime["enable_langsmith"] = (
            normalized in {"true", "1"}
        )

    raw_config["groq_api_key"] = (
        os.getenv("GROQ_API_KEY") or None
    )

    config = AppConfig.model_validate(raw_config)

    # Resolve relative paths against the project root.
    config.paths.data_dir = resolve_path(
        config.paths.data_dir
    )

    config.paths.runs_dir = resolve_path(
        config.paths.runs_dir
    )

    config.paths.results_dir = resolve_path(
        config.paths.results_dir
    )

    # Require credentials only for real LLM execution.
    if require_llm:

        if not config.runtime.model.strip():
            raise ValueError(
                "LLM_MODEL is missing."
            )

        if (
            config.groq_api_key is None
            or not config.groq_api_key
            .get_secret_value().strip()
        ):
            raise ValueError(
                "GROQ_API_KEY is missing."
            )

    return config


# --------------------------------------------------
# 10. Command-line interface
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DataSentinal configuration loader"
    )

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML configuration file",
    )

    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Require LLM model and API credentials",
    )

    args = parser.parse_args()

    try:
        config = load_config(
            config_path=args.config,
            require_llm=args.require_llm,
        )

    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(
            status=1,
            message=f"Configuration error: {exc}\n",
        )

    print("=" * 60)
    print("DataSentinal Configuration")
    print("=" * 60)

    print(config.model_dump_json(indent=2))

    print(
        "\nGroq API key configured:",
        config.groq_api_key is not None,
    )

    print("\nConfiguration loaded successfully.")


if __name__ == "__main__":
    main()