import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


load_dotenv()


# --------------------------------------------------
# 1. Initialize LLM
# --------------------------------------------------

def create_llm():
    model = os.getenv("LLM_MODEL")
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    if not model:
        raise RuntimeError("LLM_MODEL is missing.")

    return ChatGroq(
        model=model,
        temperature=0,
        timeout=35,
        max_retries=1,
    )


# --------------------------------------------------
# 2. Structured output schema
# --------------------------------------------------

class QualityFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    issue_type: Literal[
        "missing_values",
        "duplicates",
        "invalid_values",
    ]
    affected_rows: int
    severity: Literal["low", "medium", "high"]


# --------------------------------------------------
# 3. Sample deterministic tool
# --------------------------------------------------

@tool
def count_missing_values(column: str) -> int:
    """Return the number of missing values in a column."""

    sample_counts = {
        "email": 12,
        "age": 5,
        "salary": 8,
    }

    if column not in sample_counts:
        raise ValueError(f"Unknown column: {column}")

    return sample_counts[column]


# --------------------------------------------------
# 4. Basic inference test
# --------------------------------------------------

def test_basic_inference(llm):
    print("\n[TEST 1] Basic inference")

    response = llm.invoke(
        "Reply with exactly the word READY."
    )

    print("Response:", response.content)

    assert isinstance(response.content, str)
    assert response.content.strip().upper() == "READY"

    print("PASSED")


# --------------------------------------------------
# 5. Structured output test
# --------------------------------------------------

def test_structured_output(llm):
    print("\n[TEST 2] Structured output")

    structured_llm = llm.with_structured_output(
        QualityFinding,
        method="json_schema",
    )

    result = structured_llm.invoke(
        """
        Create a data quality finding using these facts:

        Column: email
        Issue type: missing_values
        Affected rows: 12
        Severity: medium
        """
    )

    assert isinstance(result, QualityFinding)

    print(result.model_dump_json(indent=2))

    assert result.column == "email"
    assert result.issue_type == "missing_values"
    assert result.affected_rows == 12
    assert result.severity == "medium"

    print("PASSED")


# --------------------------------------------------
# 6. Tool calling test
# --------------------------------------------------

def test_tool_calling(llm):
    print("\n[TEST 3] Tool calling")

    tool_llm = llm.bind_tools(
        [count_missing_values]
    )

    messages = [
        HumanMessage(
            content=(
                "Use the count_missing_values tool "
                "to find the number of missing values "
                "in the email column. After receiving "
                "the result, reply with only the number."
            )
        )
    ]

    response = tool_llm.invoke(messages)

    assert len(response.tool_calls) == 1, (
        "Expected exactly one tool call."
    )

    messages.append(response)

    tool_call = response.tool_calls[0]

    print("Tool name:", tool_call["name"])
    print("Arguments:", tool_call["args"])

    assert tool_call["name"] == "count_missing_values"
    assert tool_call["args"] == {"column": "email"}

    # Execute the actual Python function
    result = count_missing_values.invoke(
        tool_call["args"]
    )

    assert result == 12

    print("Tool result:", result)

    # Return the tool result to the model
    messages.append(
        ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"],
        )
    )

    final_response = llm.invoke(messages)

    print("Final response:", final_response.content)

    assert not final_response.tool_calls
    assert final_response.content.strip() == "12"

    print("PASSED")


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

def main():
    print("=" * 60)
    print("DataSentinal LLM Capability Smoke Tests")
    print("=" * 60)

    llm = create_llm()

    print("Provider: Groq")
    print("Model:", os.getenv("LLM_MODEL"))

    tests = [
        test_basic_inference,
        test_structured_output,
        test_tool_calling,
    ]

    passed = 0

    for test in tests:
        try:
            test(llm)
            passed += 1

        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 60)
    print(f"Tests passed: {passed}/{len(tests)}")
    print("=" * 60)

    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()