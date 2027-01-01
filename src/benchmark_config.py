"""Validated configuration for the comparative benchmark."""
from enum import Enum
from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

class Architecture(str, Enum):
    PROMPT_ONLY = "prompt_only"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"

class BenchmarkSplit(str, Enum):
    SMOKE = "smoke"
    DEV = "dev"
    TEST = "test"

class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

class BenchmarkLimits(StrictConfig):
    max_single_agent_iterations: int = Field(default=8, ge=1, le=50)
    max_single_agent_tool_calls: int = Field(default=20, ge=1, le=100)

class BenchmarkExecution(StrictConfig):
    simulated_approval: bool = True
    resume_completed: bool = True
    continue_on_error: bool = True

class BenchmarkOutput(StrictConfig):
    directory: Path = Path("results/benchmark")
    save_raw_diagnosis: bool = True
    save_raw_plan: bool = True
    save_token_usage: bool = True
    save_tool_calls: bool = True

class BenchmarkConfig(StrictConfig):
    architectures: list[Architecture] = Field(default_factory=lambda: list(Architecture), min_length=1)
    splits: list[BenchmarkSplit] = Field(default_factory=lambda: list(BenchmarkSplit), min_length=1)
    repetitions: int = Field(default=1, ge=1, le=20)
    seed: int = Field(default=42, ge=0)
    limits: BenchmarkLimits = Field(default_factory=BenchmarkLimits)
    execution: BenchmarkExecution = Field(default_factory=BenchmarkExecution)
    output: BenchmarkOutput = Field(default_factory=BenchmarkOutput)

    @field_validator("architectures", "splits")
    @classmethod
    def reject_duplicates(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("Duplicate configuration values are not allowed")
        return values

def load_benchmark_config(config_path="configs/benchmark.yaml"):
    with Path(config_path).open(encoding="utf-8") as f:
        return BenchmarkConfig.model_validate(yaml.safe_load(f))

if __name__ == "__main__":
    print(load_benchmark_config().model_dump_json(indent=2))
