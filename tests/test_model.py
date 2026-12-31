
import pytest

from langchain_core.messages import AIMessage
from pydantic import BaseModel, ConfigDict

from src.model import (
    FakeModelAdapter,
    FakeResponseExhausted,
    GroqModelAdapter,
    ModelConfigurationError,
    ModelInvocationError,
    StructuredOutputError,
    extract_usage,
)

from src.prompts import (
    AgentRole,
    PROMPT_VERSION,
    get_system_prompt,
    get_allowed_tools,
    build_messages,
    build_context_prompt,
)


class ExampleResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    count: int


# ============================================================
# 1. Basic model invocation
# ============================================================

class TestFakeModel:

    def test_basic_response(self):
        model = FakeModelAdapter(["READY"])

        response = model.invoke([])

        assert response.content == "READY"

    def test_ai_message_response(self):
        message = AIMessage(content="Dataset inspected")
        model = FakeModelAdapter([message])

        response = model.invoke([])

        assert response.content == "Dataset inspected"

    def test_response_order(self):
        model = FakeModelAdapter(["first", "second"])

        assert model.invoke([]).content == "first"
        assert model.invoke([]).content == "second"

    def test_remaining_responses(self):
        model = FakeModelAdapter(["first", "second"])

        assert model.remaining_responses == 2

        model.invoke([])

        assert model.remaining_responses == 1

    def test_exhausted_responses(self):
        model = FakeModelAdapter([])

        with pytest.raises(FakeResponseExhausted):
            model.invoke([])

    def test_invalid_response_type(self):
        model = FakeModelAdapter([123])

        with pytest.raises(ModelInvocationError):
            model.invoke([])

    def test_simulated_failure(self):
        model = FakeModelAdapter([
            ModelInvocationError("Simulated API failure")
        ])

        with pytest.raises(ModelInvocationError):
            model.invoke([])

        assert len(model.calls) == 1

    def test_call_tracking(self):
        model = FakeModelAdapter(["READY"])

        model.invoke([
            {"role": "user", "content": "Inspect data"}
        ])

        assert model.calls[0]["kind"] == "invoke"
        assert model.calls[0]["message_count"] == 1

    def test_simulated_usage(self):
        model = FakeModelAdapter(["READY"])

        response = model.invoke([])

        assert response.usage.simulated is True
        assert response.usage.model_name == "scripted-fake"
        assert response.usage.input_tokens is None
        assert response.usage.output_tokens is None


# ============================================================
# 2. Tool calling
# ============================================================

class TestToolCalling:

    def test_single_tool_call(self):
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "profile_dataset",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        )

        model = FakeModelAdapter([message])

        response = model.invoke([])

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0]["name"] == (
            "profile_dataset"
        )

    def test_multiple_tool_calls(self):
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "profile_dataset",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                },
                {
                    "name": "check_duplicates",
                    "args": {},
                    "id": "call_002",
                    "type": "tool_call",
                },
            ],
        )

        model = FakeModelAdapter([message])

        response = model.invoke([])

        assert len(response.tool_calls) == 2

    def test_no_tool_calls(self):
        model = FakeModelAdapter(["Investigation complete"])

        response = model.invoke([])

        assert response.tool_calls == []

    def test_tool_count_tracking(self):
        model = FakeModelAdapter(["READY"])

        model.invoke(
            messages=[],
            tools=[object(), object()],
        )

        assert model.calls[0]["tool_count"] == 2


# ============================================================
# 3. Structured outputs
# ============================================================

class TestStructuredOutput:

    def test_valid_dictionary(self):
        model = FakeModelAdapter([
            {"status": "ok", "count": 5}
        ])

        response = model.invoke_structured(
            [],
            ExampleResult,
        )

        assert isinstance(response.parsed, ExampleResult)
        assert response.parsed.status == "ok"
        assert response.parsed.count == 5

    def test_valid_json_string(self):
        model = FakeModelAdapter([
            '{"status": "ok", "count": 10}'
        ])

        response = model.invoke_structured(
            [],
            ExampleResult,
        )

        assert response.parsed.count == 10

    def test_pydantic_input(self):
        model = FakeModelAdapter([
            ExampleResult(status="ok", count=3)
        ])

        response = model.invoke_structured(
            [],
            ExampleResult,
        )

        assert response.parsed.count == 3

    def test_missing_required_field(self):
        model = FakeModelAdapter([
            {"status": "ok"}
        ])

        with pytest.raises(StructuredOutputError):
            model.invoke_structured([], ExampleResult)

    def test_invalid_field_type(self):
        model = FakeModelAdapter([
            {"status": "ok", "count": "invalid"}
        ])

        with pytest.raises(StructuredOutputError):
            model.invoke_structured([], ExampleResult)

    def test_unexpected_field(self):
        model = FakeModelAdapter([
            {
                "status": "ok",
                "count": 5,
                "unexpected": True,
            }
        ])

        with pytest.raises(StructuredOutputError):
            model.invoke_structured([], ExampleResult)

    def test_malformed_json(self):
        model = FakeModelAdapter([
            '{"status": "ok",'
        ])

        with pytest.raises(StructuredOutputError):
            model.invoke_structured([], ExampleResult)

    def test_structured_call_tracking(self):
        model = FakeModelAdapter([
            {"status": "ok", "count": 1}
        ])

        model.invoke_structured([], ExampleResult)

        assert model.calls[0]["kind"] == "structured"
        assert model.calls[0]["schema"] == "ExampleResult"


# ============================================================
# 4. Token usage and telemetry
# ============================================================

class TestModelUsage:

    def test_extract_token_usage(self):
        message = AIMessage(
            content="READY",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
        )

        usage = extract_usage(
            message,
            model_name="test-model",
            duration_ms=150.0,
        )

        assert usage.input_tokens == 100
        assert usage.output_tokens == 20
        assert usage.total_tokens == 120
        assert usage.duration_ms == 150.0

    def test_missing_usage(self):
        message = AIMessage(content="READY")

        usage = extract_usage(
            message,
            model_name="test-model",
            duration_ms=10.0,
        )

        assert usage.input_tokens is None
        assert usage.output_tokens is None
        assert usage.total_tokens is None

    def test_response_metadata(self):
        message = AIMessage(
            content="READY",
            id="response_001",
            response_metadata={
                "model_name": "actual-model"
            },
        )

        usage = extract_usage(
            message,
            model_name="configured-model",
            duration_ms=10.0,
        )

        assert usage.model_name == "actual-model"
        assert usage.response_id == "response_001"


# ============================================================
# 5. Groq configuration
# ============================================================

class TestGroqConfiguration:

    def test_missing_api_key(self, monkeypatch):
        monkeypatch.delenv(
            "GROQ_API_KEY",
            raising=False,
        )

        monkeypatch.setattr(
            "src.model.load_dotenv",
            lambda **kwargs: None,
        )

        with pytest.raises(ModelConfigurationError):
            GroqModelAdapter(model_name="test-model")

    def test_empty_model_name(self, monkeypatch):
        monkeypatch.setenv(
            "GROQ_API_KEY",
            "fake-test-key",
        )

        with pytest.raises(ModelConfigurationError):
            GroqModelAdapter(model_name="")


# ============================================================
# 6. Prompt tests
# ============================================================

class TestPrompts:

    @pytest.mark.parametrize("role", list(AgentRole))
    def test_all_roles_have_prompts(self, role):
        prompt = get_system_prompt(role)

        assert len(prompt) > 100
        assert PROMPT_VERSION in prompt

    @pytest.mark.parametrize("role", list(AgentRole))
    def test_shared_security_instructions(self, role):
        prompt = get_system_prompt(role)

        assert "untrusted data" in prompt
        assert "Never invent evidence IDs" in prompt

    def test_profiling_tools(self):
        tools = get_allowed_tools(AgentRole.PROFILING)

        assert "profile_dataset" in tools
        assert "check_duplicates" in tools
        assert "detect_outliers" in tools

    def test_schema_tools(self):
        tools = get_allowed_tools(AgentRole.SCHEMA)

        assert "validate_schema" in tools
        assert "check_business_rules" in tools
        assert "check_reference" in tools

    def test_reviewer_has_no_tools(self):
        assert get_allowed_tools(AgentRole.REVIEWER) == ()

    def test_supervisor_has_no_tools(self):
        assert get_allowed_tools(AgentRole.SUPERVISOR) == ()

    @pytest.mark.parametrize("role", list(AgentRole))
    def test_no_write_tools(self, role):
        forbidden = {
            "execute_repair",
            "write_file",
            "delete_rows",
            "execute_sql",
            "execute_python",
        }

        allowed = set(get_allowed_tools(role))

        assert not allowed.intersection(forbidden)

    def test_context_serialization(self):
        prompt = build_context_prompt({
            "case_id": "case_001",
            "row_count": 100,
        })

        assert "case_001" in prompt
        assert "100" in prompt
        assert "untrusted" in prompt

    def test_message_structure(self):
        messages = build_messages(
            AgentRole.PROFILING,
            {"case_id": "case_001"},
        )

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_invalid_role(self):
        with pytest.raises(ValueError):
            get_system_prompt("unknown_agent")

    def test_invalid_numeric_context(self):
        with pytest.raises(ValueError):
            build_context_prompt({
                "value": float("nan")
            })


# ============================================================
# 7. Simulated agent workflow
# ============================================================

class TestSimulatedWorkflow:

    def test_investigation_sequence(self):
        tool_request = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "profile_dataset",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        )

        model = FakeModelAdapter([
            tool_request,
            "Investigation complete",
            {"status": "ok", "count": 5},
        ])

        first = model.invoke([])

        assert first.tool_calls[0]["name"] == (
            "profile_dataset"
        )

        second = model.invoke([])

        assert second.content == "Investigation complete"

        third = model.invoke_structured(
            [],
            ExampleResult,
        )

        assert third.parsed.count == 5
        assert len(model.calls) == 3
        assert model.remaining_responses == 0
