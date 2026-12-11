
import streamlit as st
import pymupdf

from chunking import create_chunks
from retrieval import create_embeddings, search_chunks
from llm import generate_answer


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

        if st.button("Generate Answer"):

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                # ----------------------------------
                # Step 1: Retrieve relevant passages
                # ----------------------------------

                with st.spinner("Searching the research paper..."):

                    results = search_chunks(
                        question,
                        chunks,
                        embeddings,
                        top_k=min(3, len(chunks))
                    )

                # ----------------------------------
                # Step 2: Generate answer using Gemini
                # ----------------------------------

                with st.spinner(
                    "Gemini is analyzing the research paper..."
                ):

                    answer = generate_answer(
                        question,
                        results
                    )

                # ----------------------------------
                # Step 3: Display generated answer
                # ----------------------------------

                st.subheader("ResearchPilot Answer")

                st.markdown(answer)

                # ----------------------------------
                # Step 4: Display supporting passages
                # ----------------------------------

                with st.expander("View supporting passages"):

                    for i, result in enumerate(
                        results,
                        start=1
                    ):

                        st.markdown(f"### Result {i}")

                        st.write(result["chunk"])

                        st.caption(
                            f"Source: Page {result['page']} | "
                            f"Similarity score: "
                            f"{result['score']:.3f}"
                        )

    except Exception as error:

        st.error(
            f"Error processing your research paper: {error}"
        )
