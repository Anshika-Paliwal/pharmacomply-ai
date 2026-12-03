
import logging

import streamlit as st

from src.generation.rag_pipeline import (
    initialize_pipeline,
    answer_question,
)


# ---------------------------------------------------------
# LOGGING CONFIGURATION
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="PharmaComply AI",
    page_icon="💊",
    layout="wide",
)

st.title("💊 PharmaComply AI")

st.caption(
    "AI-powered pharmaceutical regulatory compliance assistant"
)

st.markdown(
    """
    Ask questions about pharmaceutical regulations using
    21 CFR Part 211, FDA Data Integrity Guidance, and ICH Q10.

    Answers are generated using retrieved regulatory evidence
    and include source citations.
    """
)

st.divider()


# ---------------------------------------------------------
# INITIALIZE PIPELINE ONLY ONCE
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_pipeline():
    return initialize_pipeline()


try:
    with st.spinner(
        "Initializing PharmaComply AI. Loading retrieval models..."
    ):
        pipeline = load_pipeline()

    st.success("PharmaComply AI is ready!")

except Exception:
    logger.exception("Pipeline initialization failed.")

    st.error(
        "PharmaComply AI could not initialize its retrieval models. "
        "Please try again later."
    )

    st.stop()


# ---------------------------------------------------------
# USER INPUT
# ---------------------------------------------------------

st.subheader("Ask a regulatory question")

example_questions = [
    "What does 21 CFR 211.84(c)(2) require regarding component sampling?",
    "What is an audit trail according to FDA data integrity guidance?",
    "What is the purpose of a CAPA system under ICH Q10?",
]

selected_question = st.selectbox(
    "Try an example question",
    ["Choose a question..."] + example_questions,
)

question = st.text_area(
    "Your question",
    value="" if selected_question == "Choose a question..." else selected_question,
    height=100,
    placeholder="Enter your pharmaceutical compliance question...",
)

evaluate = st.checkbox(
    "Enable faithfulness evaluation",
    value=False,
    help="Uses an additional local LLM verification call for factual claims.",
)

submit = st.button(
    "Generate Answer",
    type="primary",
    use_container_width=True,
)


# ---------------------------------------------------------
# PROCESS QUESTION
# ---------------------------------------------------------

if submit:

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner(
                "Retrieving regulatory evidence and generating your answer..."
            ):

                result = answer_question(
                    query=question.strip(),
                    pipeline=pipeline,
                    evaluate=evaluate,
                )

            st.divider()

            # -------------------------------------------------
            # GENERATED ANSWER
            # -------------------------------------------------

            st.subheader("Generated Answer")

            if result.get("abstained", False):
                st.warning(
                    result.get("answer", "Insufficient evidence.")
                )
            else:
                st.markdown(
                    result.get("answer", "No answer generated.")
                )

            # -------------------------------------------------
            # CITATION VALIDATION
            # -------------------------------------------------

            st.subheader("Citation Validation")

            citation_status = result.get(
                "citation_validation", {}
            )

            st.json(citation_status)

            # -------------------------------------------------
            # REGULATORY SOURCES
            # -------------------------------------------------

            st.subheader("Regulatory Sources")

            sources = result.get("sources", {})

            if sources:

                for source_id, source in sources.items():

                    with st.expander(
                        f"{source_id} — "
                        f"{source.get('document_name', 'Unknown document')}"
                    ):

                        st.write(
                            "**Pages:**",
                            source.get("page_numbers", "Not available"),
                        )

                        st.write(
                            "**Headings:**",
                            source.get("headings", "Not available"),
                        )

                        st.write(
                            "**Chunk ID:**",
                            source.get("chunk_id", "Not available"),
                        )

                        st.write(
                            "**Citation match:**",
                            source.get(
                                "citation_match_type",
                                "Not available",
                            ),
                        )

            else:
                st.info("No source references available.")

            # -------------------------------------------------
            # FAITHFULNESS EVALUATION
            # -------------------------------------------------

            st.subheader("Faithfulness Evaluation")

            faithfulness = result.get(
                "faithfulness_evaluation", {}
            )

            status = faithfulness.get("status", "unknown")

            if status in ("completed", "completed_with_errors"):

                score = faithfulness.get("faithfulness_score")

                # Overall score
                if score is not None:
                    st.metric(
                        "Faithfulness Score",
                        f"{score * 100:.2f}%",
                    )
                else:
                    st.info(
                        "Faithfulness score unavailable: "
                        "no claims were eligible for scoring."
                    )

                # Claim-level verdict counts
                st.markdown("**Claim-level verdicts**")

                verdict_columns = st.columns(5)

                verdict_metrics = [
                    ("SUPPORTED", "supported_claims"),
                    ("NOT SUPPORTED", "unsupported_claims"),
                    ("CONTRADICTED", "contradicted_claims"),
                    (
                        "INSUFFICIENT EVIDENCE",
                        "insufficient_evidence_claims",
                    ),
                    ("EVALUATION ERRORS", "evaluation_errors"),
                ]

                for column, (label, field) in zip(
                    verdict_columns,
                    verdict_metrics,
                ):
                    column.metric(
                        label,
                        faithfulness.get(field, 0),
                    )

                # Evaluation summary
                st.markdown("**Evaluation Summary**")

                summary_columns = st.columns(3)

                summary_columns[0].metric(
                    "Total Claims",
                    faithfulness.get("total_claims", 0),
                )

                summary_columns[1].metric(
                    "Evaluated Claims",
                    faithfulness.get("evaluated_claims", 0),
                )

                summary_columns[2].metric(
                    "Excluded / Failed",
                    (
                        faithfulness.get(
                            "insufficient_evidence_claims", 0
                        )
                        + faithfulness.get("evaluation_errors", 0)
                    ),
                )

                st.caption(
                    "Faithfulness score = supported claims / evaluated claims. "
                    "Claims classified as INSUFFICIENT_EVIDENCE or "
                    "EVALUATION_ERROR are excluded from the denominator."
                )

                if status == "completed_with_errors":
                    st.warning(
                        "Evaluation completed, but some claims "
                        "encountered verification errors."
                    )

                # Individual claim results
                claim_results = faithfulness.get("claims", [])

                with st.expander("View Individual Claim Results"):

                    if claim_results:

                        for index, item in enumerate(
                            claim_results,
                            start=1,
                        ):

                            verdict = item.get(
                                "verdict",
                                "UNKNOWN",
                            )

                            with st.expander(
                                f"Claim {index} — {verdict}"
                            ):

                                st.write("**Claim:**")
                                st.write(item.get("claim", ""))

                                st.write("**Verdict:**")
                                st.write(verdict)

                                st.write("**Reason:**")
                                st.write(
                                    item.get(
                                        "reason",
                                        "No explanation provided.",
                                    )
                                )

                                st.write("**Evidence count:**")
                                st.write(
                                    item.get("evidence_count", 0)
                                )

                                st.write("**Evidence chunk IDs:**")
                                st.write(
                                    item.get(
                                        "evidence_chunk_ids",
                                        [],
                                    )
                                )

                    else:
                        st.info("No individual claim results available.")

            elif status == "evaluation_failed":

                st.warning(
                    "Answer generated, but faithfulness evaluation failed."
                )

                st.write(
                    faithfulness.get(
                        "reason",
                        "The evaluation could not be completed.",
                    )
                )

            else:

                st.info(
                    faithfulness.get(
                        "reason",
                        "Faithfulness evaluation was not requested.",
                    )
                )

            # -------------------------------------------------
            # RETRIEVED EVIDENCE
            # -------------------------------------------------

            st.subheader("Retrieved Evidence")

            retrieved_results = result.get(
                "retrieved_results", []
            )

            if retrieved_results:

                for index, item in enumerate(
                    retrieved_results,
                    start=1,
                ):

                    with st.expander(
                        f"Evidence {index}: "
                        f"{item.get('chunk_id', 'Unknown chunk')}"
                    ):

                        st.write(
                            "**Document:**",
                            item.get("document_name", "Unknown"),
                        )

                        st.write(
                            "**Pages:**",
                            item.get("page_numbers", "Not available"),
                        )

                        st.write(
                            "**Retrieval sources:**",
                            item.get("retrieval_sources", []),
                        )

                        st.write("**Evidence:**")

                        st.write(item.get("text", ""))

            else:
                st.info("No retrieved evidence available.")

            # -------------------------------------------------
            # PIPELINE METADATA
            # -------------------------------------------------

            with st.expander("Pipeline Metadata"):

                st.write("Retrieval metadata")

                st.json(
                    result.get("retrieval_metadata", {})
                )

                st.write("Generation metadata")

                st.json(
                    result.get("generation_metadata", {})
                )

        except Exception:
            logger.exception("Question processing failed.")

            st.error(
                "We couldn't process your question at this time. "
                "Please try again."
            )


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.title("About")

    st.markdown(
        """
        **PharmaComply AI** is a retrieval-augmented
        generation application designed to answer
        pharmaceutical regulatory questions.

        ### Knowledge Base

        - 21 CFR Part 211
        - FDA Data Integrity Guidance
        - ICH Q10

        ### Technology Stack

        - Python
        - Docling
        - Sentence Transformers
        - FAISS
        - BM25
        - Reciprocal Rank Fusion
        - CrossEncoder
        - Ollama / Llama 3.2
        - Streamlit

        ### Evaluation

        - Recall@K
        - Mean Reciprocal Rank
        - Hit Rate@K
        - Faithfulness evaluation

        ### Important Notice

        This is an experimental AI assistant
        using public regulatory reference
        documents. It is not a validated
        GxP or 21 CFR Part 11 compliance system.

        Its answers should be independently
        verified against authoritative regulatory
        sources before being used for compliance
        or quality decisions.
        """
    )
