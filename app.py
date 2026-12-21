import streamlit as st
import pymupdf

from chunking import create_chunks
from retrieval import create_embeddings

try:
    from agents import build_research_graph
except Exception as import_error:
    st.error(
        "Could not start the agents. Check that your .env file contains "
        f"GEMINI_API_KEY.\n\nDetails: {import_error}"
    )
    st.stop()


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ResearchPilot")
st.write("Your AI-powered research paper assistant.")


# --------------------------------------------------
# PDF upload
# --------------------------------------------------

pdf_file = st.file_uploader(
    "Upload your research paper",
    type=["pdf"]
)


# --------------------------------------------------
# PDF processing and embedding generation
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def process_pdf(pdf_bytes):

    """Extract pages, create page-aware chunks, and compute embeddings."""

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        pages = [
            page.get_text()
            for page in document
        ]

    chunks = create_chunks(
        pages,
        chunk_size=180,
        overlap=40
    )

    embeddings = create_embeddings(chunks)

    return len(pages), chunks, embeddings


# --------------------------------------------------
# Multi-agent workflow (built once, reused)
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_graph():
    return build_research_graph()


# --------------------------------------------------
# Main application
# --------------------------------------------------

if pdf_file is not None:

    try:

        with st.spinner("Processing PDF and creating embeddings..."):

            page_count, chunks, embeddings = process_pdf(
                pdf_file.getvalue()
            )

        if not chunks:
            st.warning(
                "No selectable text found in this PDF."
            )
            st.stop()

        st.success(
            f"PDF processed: {page_count} pages, "
            f"{len(chunks)} chunks"
        )

        # ------------------------------------------
        # User question
        # ------------------------------------------

        question = st.text_input(
            "Ask a question about the paper"
        )

        # A new PDF clears any answer from the previous one
        pdf_id = (pdf_file.name, pdf_file.size)

        if st.session_state.get("pdf_id") != pdf_id:
            st.session_state["pdf_id"] = pdf_id
            st.session_state.pop("result", None)

        if st.button("Generate Answer"):

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                # ----------------------------------
                # Run the multi-agent workflow:
                # research -> verification -> (retry) -> report
                # ----------------------------------

                initial_state = {
                    "question": question,
                    "chunks": chunks,
                    "embeddings": embeddings,
                    "retrieved_chunks": [],
                    "draft_answer": "",
                    "verification_result": False,
                    "feedback": "",
                    "final_answer": "",
                    "retry_count": 0,
                    "max_retries": 2,
                    "error": ""
                }

                with st.spinner(
                    "Agents are researching and verifying the answer..."
                ):

                    st.session_state["result"] = get_graph().invoke(
                        initial_state
                    )
                    st.session_state["result_question"] = question

        # ------------------------------------------
        # Show the latest answer (survives reruns)
        # ------------------------------------------

        result = st.session_state.get("result")

        if result:

            st.markdown("---")
            st.caption(
                "Question: "
                f"{st.session_state.get('result_question', '')}"
            )

            st.subheader("ResearchPilot Answer")

            st.markdown(result.get("final_answer", ""))

            if result.get("verification_result"):
                st.caption(
                    "✅ Verified against the paper "
                    f"(attempts: {result.get('retry_count', 0)})"
                )
            else:
                st.caption(
                    "⚠️ Not fully verified "
                    f"(attempts: {result.get('retry_count', 0)})"
                )

            with st.expander("View supporting passages"):

                for i, item in enumerate(
                    result.get("retrieved_chunks", []),
                    start=1
                ):

                    st.markdown(f"### Result {i}")

                    st.write(item["chunk"])

                    st.caption(
                        f"Source: Page {item['page']} | "
                        f"Relevance score: {item['score']:.3f} | "
                        f"Semantic similarity: "
                        f"{item.get('vector_score', 0):.3f}"
                    )

            with st.expander("View verifier feedback"):
                st.write(result.get("feedback", ""))

    except Exception as error:

        st.error(
            f"Error processing your research paper: {error}"
        )
