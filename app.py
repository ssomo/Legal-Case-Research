import streamlit as st
from langchain_ollama import OllamaEmbeddings

from config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL
from src.retrieval import (
    highlight_relevant_sentences,
    load_vector_store,
)
from src.summarization import GeminiSummarizer


st.set_page_config(
    page_title="NC IP & Copyright Case Search Assistant",
    page_icon="⚖️",
    layout="wide",
)

st.title("NC IP & Copyright Case Search Assistant")

st.write(
    "Search North Carolina intellectual property and copyright "
    "court opinions using natural-language research questions."
)


# Initialize reusable application resources.
@st.cache_resource
def load_app_vector_store():
    return load_vector_store()


@st.cache_resource
def load_summarizer():
    return GeminiSummarizer()


@st.cache_resource
def load_embedding_model():
    return OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


# User search input.
query = st.text_area(
    "Enter your legal research question",
    placeholder=(
        "Example: Can a business use copyrighted photographs "
        "without permission?"
    ),
    height=100,
)

if st.button("Search Cases", type="primary"):
    query = query.strip()

    if not query:
        st.warning("Please enter a research question.")

    else:
        try:
            with st.spinner("Searching cases and generating summaries..."):
                vector_store = load_app_vector_store()
                summarizer = load_summarizer()
                embeddings = load_embedding_model()

                cases = summarizer.summarize_case(
                    query=query,
                    vector_store=vector_store,
                    k=5,
                )

            if not cases:
                st.warning("No relevant cases were returned.")

            else:
                st.subheader("Search Results")
                st.write(f"Found {len(cases)} cases.")

                for rank, case in enumerate(cases, start=1):
                    case_name = case["case_name"]
                    score = case["relevance_score"]

                    with st.expander(
                        f"{rank}. {case_name} "
                        f"(Hybrid Retrieval Score: {score:.3f})",
                        expanded=(rank == 1),
                    ):
                        st.write(f"**Case ID:** {case['case_id']}")
                        st.write(f"**Court:** {case['court_name']}")
                        st.write(f"**Date Filed:** {case['date_filed']}")

                        # Display relevant sentences from the case text.
                        st.subheader("Relevant Passages")

                        try:
                            with st.spinner("Finding relevant passages..."):
                                relevant_sentences = (
                                    highlight_relevant_sentences(
                                        query=query,
                                        document=case["full_document"],
                                        embeddings=embeddings,
                                        top_n=3,
                                    )
                                )

                            if relevant_sentences:
                                for sentence, _ in relevant_sentences:
                                    st.info(sentence.page_content)
                            else:
                                st.write("No relevant passages identified.")

                        except Exception as error:
                            st.warning(
                                f"Could not identify relevant passages: {error}"
                            )

                        # summarize_case() already generated this summary.
                        st.subheader("Case Summary")
                        st.markdown(case["summary"])

        except Exception as error:
            st.error(f"Search could not be completed: {error}")