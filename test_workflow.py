
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END


class TestState(TypedDict):
    question: str
    verification_result: bool
    retry_count: int
    max_retries: int
    feedback: str
    final_answer: str
    error: str


# Mock Research Agent
def mock_research(state: TestState) -> dict:
    attempt = state.get("retry_count", 0) + 1

    print(f"Research attempt: {attempt}")

    return {
        "retry_count": attempt,
        "feedback": "Research completed"
    }


# Mock Verification Agent
def mock_verification(state: TestState) -> dict:

    attempt = state["retry_count"]

    # First attempt fails; second attempt passes
    if attempt >= 2:
        print("Verification: PASS")

        return {
            "verification_result": True,
            "feedback": "Evidence supported"
        }

    print("Verification: FAIL")

    return {
        "verification_result": False,
        "feedback": "More evidence required"
    }


# Mock Report Agent
def mock_report(state: TestState) -> dict:

    if state.get("verification_result", False):
        answer = "Final answer: Research verified successfully."
    else:
        answer = "Final answer: Evidence was insufficient."

    print(answer)

    return {
        "final_answer": answer
    }


# Conditional routing after verification
def route_verification(state: TestState) -> str:

    if state["verification_result"]:
        return "report"

    if state["retry_count"] <= state["max_retries"]:
        return "research"

    return "report"


# Build test graph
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


# Execute workflow
initial_state = {
    "question": "What are the research findings?",
    "verification_result": False,
    "retry_count": 0,
    "max_retries": 2,
    "feedback": "",
    "final_answer": "",
    "error": ""
}

result = graph.invoke(initial_state)

assert result["retry_count"] == 2
assert result["verification_result"] is True
assert "verified successfully" in result["final_answer"]

print("\nComplete workflow test passed!")
