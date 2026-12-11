
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class TestState(TypedDict):
    retry_count: int
    max_retries: int
    verification_result: bool
    final_answer: str


# Simulate Research Agent
def mock_research(state: TestState) -> dict:

    attempt = state.get("retry_count", 0) + 1

    print(f"Research attempt: {attempt}")

    return {
        "retry_count": attempt
    }


# Simulate Verification Agent
def mock_verification(state: TestState) -> dict:

    print("Verification: FAIL")

    return {
        "verification_result": False
    }


# Simulate Report Agent
def mock_report(state: TestState) -> dict:

    print("Maximum retry limit reached.")

    return {
        "final_answer": (
            "Research stopped because sufficient "
            "evidence could not be verified."
        )
    }


# Conditional routing
def route_verification(state: TestState) -> str:

    if state["verification_result"]:
        return "report"

    if state["retry_count"] <= state["max_retries"]:
        return "research"

    return "report"


# Build graph
workflow = StateGraph(TestState)

workflow.add_node("research", mock_research)
workflow.add_node("verification", mock_verification)
workflow.add_node("report", mock_report)

workflow.add_edge(START, "research")
workflow.add_edge("research", "verification")

workflow.add_conditional_edges(
    "verification",
    route_verification,
    {
        "research": "research",
        "report": "report"
    }
)

workflow.add_edge("report", END)

graph = workflow.compile()


# Execute graph
initial_state = {
    "retry_count": 0,
    "max_retries": 2,
    "verification_result": False,
    "final_answer": ""
}

result = graph.invoke(initial_state)

# Validate expected behavior
assert result["retry_count"] == 3

assert result["verification_result"] is False

assert "could not be verified" in result["final_answer"]

print("\nMaximum retry limit test passed!")
