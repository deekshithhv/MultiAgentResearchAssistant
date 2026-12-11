
from typing import TypedDict, List, Dict, Any

from retrieval import search_chunks
from llm import generate_answer

from langgraph.graph import StateGraph, START, END


# ==========================================
# 1. SHARED RESEARCH STATE
# ==========================================

class ResearchState(TypedDict):
    question: str
    chunks: List[Dict[str, Any]]
    embeddings: Any

    retrieved_chunks: List[Dict[str, Any]]

    draft_answer: str

    verification_result: bool
    feedback: str

    final_answer: str

    retry_count: int
    max_retries: int

    error: str


# ==========================================
# 2. RESEARCH AGENT
# ==========================================

def research_agent(state: ResearchState) -> dict:

    try:
        question = state.get("question", "").strip()
        chunks = state.get("chunks", [])
        embeddings = state.get("embeddings")

        retry_count = state.get("retry_count", 0)
        feedback = state.get("feedback", "")

        # Validate question
        if not question:
            return {
                "error": "Research question cannot be empty."
            }

        # Validate PDF chunks
        if not chunks:
            return {
                "error": "No PDF text chunks were found."
            }

        # Validate embeddings
        if embeddings is None:
            return {
                "error": "PDF embeddings are missing."
            }

        if len(embeddings) != len(chunks):
            return {
                "error": "Number of embeddings does not match PDF chunks."
            }

        # Refine retrieval query when retrying
        retrieval_query = question

        if retry_count > 1 and feedback:
            retrieval_query += (
                "\nAdditional research needed: " + feedback
            )

        # Retrieve relevant passages
        retrieved_chunks = search_chunks(
            retrieval_query,
            chunks,
            embeddings,
            top_k=3
        )

        # Handle empty retrieval
        if not retrieved_chunks:
            return {
                "retrieved_chunks": [],
                "draft_answer": "",
                "error": "No relevant passages were retrieved."
            }

        # Generate draft answer
        draft_answer = generate_answer(
            question,
            retrieved_chunks
        )

        if not draft_answer or not draft_answer.strip():
            return {
                "retrieved_chunks": retrieved_chunks,
                "draft_answer": "",
                "error": "Gemini returned an empty answer."
            }

        return {
            "retrieved_chunks": retrieved_chunks,
            "draft_answer": draft_answer,
            "retry_count": retry_count + 1,
            "error": ""
        }

    except Exception as e:

        return {
            "error": f"Research Agent failed: {str(e)}"
        }


# ==========================================
# 3. VERIFICATION AGENT
# ==========================================


def verification_agent(state: ResearchState) -> dict:

    try:
        draft_answer = state.get("draft_answer", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        question = state.get("question", "")

        # Check for an empty answer
        if not draft_answer.strip():
            return {
                "verification_result": False,
                "feedback": "There is no draft answer to verify."
            }

        if not retrieved_chunks:
            return {
                "verification_result": False,
                "feedback": "No supporting PDF evidence is available."
            }

        # Prepare evidence with page numbers
        evidence = ""

        for item in retrieved_chunks:
            evidence += (
                f"\nPage {item['page']}: "
                f"{item['chunk']}\n"
            )

        prompt = f"""
You are a strict research verification agent.

Your job is to evaluate the draft answer using
only the supplied PDF evidence.

Question:
{question}

Draft Answer:
{draft_answer}

PDF Evidence:
{evidence}

Evaluate the answer using these criteria:

1. FACTUAL ACCURACY:
   Are the claims supported by the PDF evidence?

2. QUESTION RELEVANCE:
   Does the answer directly address what the
   question is asking?

3. COMPLETENESS:
   Does the answer include the important information
   available in the supplied evidence?

4. PAGE REFERENCES:
   Are the cited page numbers consistent with
   the supplied evidence?

Important instructions:
- Do not accept unsupported claims.
- Do not confuse the paper's general topic with
  its explicitly stated research objective.
- When asked for the main objective, prioritize
  an explicit aim or objective statement if it
  appears in the supplied evidence.
- If important evidence appears to be missing,
  explain what information or section should
  be retrieved.
- Do not invent missing information.

Return exactly this format:

VERDICT: PASS
FEEDBACK: Explain why the answer is accurate,
relevant, and sufficiently complete.

OR

VERDICT: FAIL
FEEDBACK: Explain what is inaccurate,
irrelevant, incomplete, or missing.
"""

        # Evidence is already included in the prompt
        response = generate_answer(prompt, [])

        response = response.strip()
        upper_response = response.upper()

        if "VERDICT: PASS" in upper_response:
            return {
                "verification_result": True,
                "feedback": response
            }

        if "VERDICT: FAIL" in upper_response:
            return {
                "verification_result": False,
                "feedback": response
            }

        return {
            "verification_result": False,
            "feedback": (
                "Verification returned an invalid verdict. "
                "A clear PASS or FAIL was not found. "
                + response
            )
        }

    except Exception as e:

        return {
            "verification_result": False,
            "feedback": (
                f"Verification Agent failed: {str(e)}"
            )
        }

# ==========================================
# 4. REPORT AGENT
# ==========================================

def report_agent(state: ResearchState) -> dict:

    try:
        error = state.get("error", "")
        verification_result = state.get(
            "verification_result", False
        )

        draft_answer = state.get("draft_answer", "")
        feedback = state.get("feedback", "")

        # Handle workflow errors
        if error:
            final_answer = (
                "ResearchPilot could not complete the research.\n\n"
                f"Reason: {error}"
            )

        # Return verified answer
        elif verification_result:
            final_answer = draft_answer

        # Return insufficient-evidence response
        else:
            final_answer = (
                "The answer could not be fully verified "
                "against the available PDF evidence.\n\n"
                f"Verification feedback:\n{feedback}\n\n"
                "Please review the supporting passages "
                "or provide additional research material."
            )

        return {
            "final_answer": final_answer
        }

    except Exception as e:

        return {
            "final_answer": (
                "Report Agent encountered an error: "
                + str(e)
            )
        }


# ==========================================
# 5. CONDITIONAL ROUTING FUNCTIONS
# ==========================================

def route_after_research(state: ResearchState) -> str:

    # Stop if research failed
    if state.get("error"):
        return "report"

    # Proceed to verification
    return "verification"


def route_after_verification(state: ResearchState) -> str:

    # Stop if verification passed
    if state.get("verification_result", False):
        return "report"

    # Check retry limit
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if retry_count <= max_retries:
        return "research"

    # Retry limit reached
    return "report"


# ==========================================
# 6. BUILD LANGGRAPH WORKFLOW
# ==========================================

def build_research_graph():

    workflow = StateGraph(ResearchState)

    # Register nodes
    workflow.add_node("research", research_agent)
    workflow.add_node("verification", verification_agent)
    workflow.add_node("report", report_agent)

    # Starting point
    workflow.add_edge(START, "research")

    # Conditional routing after research
    workflow.add_conditional_edges(
        "research",
        route_after_research,
        {
            "verification": "verification",
            "report": "report"
        }
    )

    # Conditional routing after verification
    workflow.add_conditional_edges(
        "verification",
        route_after_verification,
        {
            "research": "research",
            "report": "report"
        }
    )

    # Finish after report generation
    workflow.add_edge("report", END)

    # Compile graph
    return workflow.compile()
