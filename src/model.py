
"""
LLM adapters for DataSentinel.

Supports:
- Groq-hosted chat models
- Tool calling
- Pydantic structured outputs
- Request telemetry
- Scripted offline testing
- Provider capability smoke tests
"""

from __future__ import annotations

import argparse
import os

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol, TypeVar

import yaml

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict


T = TypeVar("T", bound=BaseModel)


# ============================================================
# 1. Exceptions
# ============================================================

class ModelError(RuntimeError):
    """Base model adapter error."""


class ModelConfigurationError(ModelError):
    """Invalid provider configuration."""


class ModelInvocationError(ModelError):
    """Provider invocation failed."""


class StructuredOutputError(ModelError):
    """Model output failed structured validation."""


class FakeResponseExhausted(ModelError):
    """No scripted fake responses remain."""


# ============================================================
# 2. Model telemetry
# ============================================================

@dataclass(frozen=True)
class ModelUsage:
    model_name: str
    duration_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    response_id: str | None = None
    simulated: bool = False


@dataclass
class ModelResponse:
    message: AIMessage
    usage: ModelUsage

    @property
    def content(self) -> Any:
        return self.message.content

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.message.tool_calls


@dataclass
class StructuredResponse:
    parsed: BaseModel
    usage: ModelUsage


def extract_usage(
    message: AIMessage,
    model_name: str,
    duration_ms: float,
) -> ModelUsage:

    usage = message.usage_metadata or {}
    metadata = message.response_metadata or {}

    return ModelUsage(
        model_name=metadata.get(
            "model_name",
            model_name,
        ),
        duration_ms=duration_ms,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        response_id=message.id,
    )


# ============================================================
# 3. Common model interface
# ============================================================

class ModelAdapter(Protocol):

    def invoke(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
    ) -> ModelResponse:
        ...

    def invoke_structured(
        self,
        messages: list[Any],
        schema: type[T],
    ) -> StructuredResponse:
        ...


# ============================================================
# 4. Real Groq adapter
# ============================================================

class GroqModelAdapter:

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.0,
        timeout: float = 35.0,
    ):

        load_dotenv(override=False)

        if not os.getenv("GROQ_API_KEY"):
            raise ModelConfigurationError(
                "GROQ_API_KEY is not configured."
            )

        if not model_name.strip():
            raise ModelConfigurationError(
                "Groq model name is required."
            )

        self.model_name = model_name

        self.client = ChatGroq(
            model=model_name,
            temperature=temperature,
            timeout=timeout,

            # Disable hidden provider retries.
            # The agent layer will control retry budgets.
            max_retries=0,
        )

    def invoke(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
    ) -> ModelResponse:

        started = perf_counter()

        try:
            runnable = (
                self.client.bind_tools(tools)
                if tools
                else self.client
            )

            response = runnable.invoke(messages)

        except Exception as exc:
            raise ModelInvocationError(
                f"Groq invocation failed: "
                f"{type(exc).__name__}"
            ) from exc

        duration = (perf_counter() - started) * 1000

        if not isinstance(response, AIMessage):
            raise ModelInvocationError(
                "Expected an AIMessage response."
            )

        return ModelResponse(
            message=response,
            usage=extract_usage(
                response,
                self.model_name,
                duration,
            ),
        )

    def invoke_structured(
        self,
        messages: list[Any],
        schema: type[T],
    ) -> StructuredResponse:

        started = perf_counter()

        try:
            runnable = self.client.with_structured_output(
              schema,
              method="json_schema",
              strict=False,
              include_raw=True,
)

            result = runnable.invoke(messages)

        except Exception as exc:
            raise ModelInvocationError(
                f"Structured invocation failed: "
                f"{type(exc).__name__}"
            ) from exc

        duration = (perf_counter() - started) * 1000

        if not isinstance(result, dict):
            raise StructuredOutputError(
                "Unexpected structured response format."
            )

        raw = result.get("raw")
        parsed = result.get("parsed")
        parsing_error = result.get("parsing_error")

        if parsing_error is not None:
            raise StructuredOutputError(
                "Model response could not be parsed."
            )

        if parsed is None:
            raise StructuredOutputError(
                "Structured response is empty."
            )

        if not isinstance(raw, AIMessage):
            raise StructuredOutputError(
                "Raw model response is unavailable."
            )

        try:
            validated = schema.model_validate(parsed)

        except Exception as exc:
            raise StructuredOutputError(
                "Structured response failed validation."
            ) from exc

        return StructuredResponse(
            parsed=validated,
            usage=extract_usage(
                raw,
                self.model_name,
                duration,
            ),
        )


# ============================================================
# 5. Scripted fake model
# ============================================================

class FakeModelAdapter:
    """
    Deterministic model adapter for offline testing.

    Responses are consumed in the supplied order.
    Use separate instances for parallel agent branches.
    """

    def __init__(
        self,
        responses: list[Any],
    ):

        self.responses = deque(responses)
        self.calls: list[dict[str, Any]] = []

    def _next_response(self) -> Any:

        if not self.responses:
            raise FakeResponseExhausted(
                "No scripted responses remaining."
            )

        response = self.responses.popleft()

        if isinstance(response, Exception):
            raise response

        return response

    def _usage(self) -> ModelUsage:

        return ModelUsage(
            model_name="scripted-fake",
            duration_ms=0.0,
            simulated=True,
        )

    def invoke(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
    ) -> ModelResponse:

        self.calls.append({
            "kind": "invoke",
            "message_count": len(messages),
            "tool_count": len(tools or []),
        })

        response = self._next_response()

        if isinstance(response, str):
            response = AIMessage(content=response)

        if not isinstance(response, AIMessage):
            raise ModelInvocationError(
                "Fake invoke requires str or AIMessage."
            )

        return ModelResponse(
            message=response,
            usage=self._usage(),
        )

    def invoke_structured(
        self,
        messages: list[Any],
        schema: type[T],
    ) -> StructuredResponse:

        self.calls.append({
            "kind": "structured",
            "schema": schema.__name__,
            "message_count": len(messages),
        })

        response = self._next_response()

        try:
            if isinstance(response, BaseModel):
                response = response.model_dump()

            if isinstance(response, str):
                parsed = schema.model_validate_json(
                    response
                )
            else:
                parsed = schema.model_validate(
                    response
                )

        except Exception as exc:
            raise StructuredOutputError(
                "Invalid scripted structured response."
            ) from exc

        return StructuredResponse(
            parsed=parsed,
            usage=self._usage(),
        )

    @property
    def remaining_responses(self) -> int:
        return len(self.responses)


# ============================================================
# 6. Model factory
# ============================================================

def create_model(
    config_path: str = "configs/default.yaml",
) -> GroqModelAdapter:

    load_dotenv(override=False)

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file) or {}

    runtime = config.get("runtime", {})

    provider = (
        os.getenv("LLM_PROVIDER")
        or runtime.get("provider")
        or "groq"
    )

    model_name = (
        os.getenv("LLM_MODEL")
        or runtime.get("model")
        or ""
    )

    if provider.lower() != "groq":
        raise ModelConfigurationError(
            f"Unsupported provider: {provider}"
        )

    return GroqModelAdapter(
        model_name=model_name,
        temperature=runtime.get(
            "temperature", 0.0
        ),
        timeout=runtime.get(
            "request_timeout_s", 35.0
        ),
    )


# ============================================================
# 7. Smoke test schema and tool
# ============================================================

class SmokeResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: str
    value: int


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers and return their sum."""
    return a + b


# ============================================================
# 8. Provider capability smoke test
# ============================================================

def run_smoke_test(config_path: str) -> None:

    adapter = create_model(config_path)

    print("=" * 60)
    print("DataSentinel Groq Model Smoke Test")
    print("=" * 60)
    print(f"Model: {adapter.model_name}")

    # --------------------------------------------------------
    # Test 1: Ordinary model response
    # --------------------------------------------------------

    print("\n[1/3] Basic invocation")

    response = adapter.invoke([
        {
            "role": "user",
            "content": "Reply with the word READY.",
        }
    ])

    if not response.content:
        raise ModelInvocationError(
            "Empty basic response."
        )

    print("Response:", response.content)
    print("Duration:", response.usage.duration_ms)
    print("Basic invocation: PASSED")

    # --------------------------------------------------------
    # Test 2: Tool calling round trip
    # --------------------------------------------------------

    print("\n[2/3] Tool calling")

    messages = [
        {
            "role": "user",
            "content": (
                "Use the add_numbers tool exactly once "
                "to calculate 12 + 8. "
                "Do not calculate it yourself."
            ),
        }
    ]

    response = adapter.invoke(
        messages,
        tools=[add_numbers],
    )

    if len(response.tool_calls) != 1:
        raise ModelInvocationError(
            "Expected exactly one tool call."
        )

    call = response.tool_calls[0]

    if call["name"] != "add_numbers":
        raise ModelInvocationError(
            "Unexpected tool requested."
        )

    if call["args"] != {"a": 12, "b": 8}:
        raise ModelInvocationError(
            "Unexpected tool arguments."
        )

    result = add_numbers.invoke(call["args"])

    print("Tool:", call["name"])
    print("Arguments:", call["args"])
    print("Tool result:", result)

    followup_messages = [
        *messages,
        response.message,
        ToolMessage(
            content=str(result),
            tool_call_id=call["id"],
        ),
    ]

    final_response = adapter.invoke(
        followup_messages
    )

    if "20" not in str(final_response.content):
        raise ModelInvocationError(
            "Unexpected tool round-trip response."
        )

    print("Final response:", final_response.content)
    print("Tool calling: PASSED")

    # --------------------------------------------------------
    # Test 3: Structured output
    # --------------------------------------------------------

    print("\n[3/3] Structured output")

    structured = adapter.invoke_structured(
        messages=[
            {
                "role": "user",
                "content": (
                    "Return status as 'ok' "
                    "and value as integer 42."
                ),
            }
        ],
        schema=SmokeResult,
    )

    if (
        structured.parsed.status != "ok"
        or structured.parsed.value != 42
    ):
        raise StructuredOutputError(
            "Unexpected structured output values."
        )

    print(
        structured.parsed.model_dump_json(
            indent=2
        )
    )

    print("Structured output: PASSED")

    print("\n" + "=" * 60)
    print("All provider smoke checks passed.")
    print("=" * 60)


# ============================================================
# 9. CLI
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="DataSentinel model utilities"
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke:
        try:
            run_smoke_test(args.config)

        except ModelError as exc:
            parser.exit(
                1,
                f"Model error: {exc}\n",
            )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
