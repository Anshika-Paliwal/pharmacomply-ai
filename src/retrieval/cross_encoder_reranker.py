
from sentence_transformers import CrossEncoder

from src.retrieval import citation_retrieval


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 5

DEFAULT_CANDIDATE_K = 20


# ---------------------------------------------------------
# 1. LOAD CROSS-ENCODER
# ---------------------------------------------------------

def load_reranker():

    print("\nLoading CrossEncoder model:", MODEL_NAME)

    model = CrossEncoder(
        MODEL_NAME,
        max_length=512,
    )

    print("CrossEncoder loaded successfully.")

    return model


# ---------------------------------------------------------
# 2. RERANK RETRIEVED DOCUMENTS
# ---------------------------------------------------------

def rerank(
    query,
    results,
    model,
    top_k=TOP_K,
):
    """
    Rerank retrieved passages using CrossEncoder.

    When the query explicitly requests a regulatory
    citation, verified exact subsection matches are
    protected from being outranked by unrelated passages.

    Original retrieval information and CrossEncoder
    scores are preserved.
    """

    if not query or not query.strip():
        return []

    if not results or top_k <= 0:
        return []

    # Create query-document pairs.
    pairs = [
        (query, result["text"])
        for result in results
    ]

    # Predict relevance scores.
    scores = model.predict(
        pairs,
        show_progress_bar=False,
    )

    reranked_results = []

    # Preserve original results and attach scores.
    for result, score in zip(results, scores):

        updated_result = result.copy()

        updated_result["cross_encoder_score"] = float(score)

        reranked_results.append(updated_result)

    # Determine whether the user explicitly requested
    # a regulatory citation.
    requested_citations = citation_retrieval.extract_citations(
        query
    )

    has_explicit_citation = bool(requested_citations)

    # -----------------------------------------------------
    # CITATION-PRESERVING RANKING
    # -----------------------------------------------------

    if has_explicit_citation:

        exact_matches = [
            result
            for result in reranked_results
            if result.get("citation_match_type") == "exact_match"
        ]

        other_results = [
            result
            for result in reranked_results
            if result.get("citation_match_type") != "exact_match"
        ]

        # Sort exact matches among themselves by
        # CrossEncoder relevance.
        exact_matches.sort(
            key=lambda result: result["cross_encoder_score"],
            reverse=True,
        )

        # Sort all remaining results by relevance.
        other_results.sort(
            key=lambda result: result["cross_encoder_score"],
            reverse=True,
        )

        # Exact verified subsection matches come first.
        reranked_results = exact_matches + other_results

    else:

        # No explicit citation: use normal relevance ranking.
        reranked_results.sort(
            key=lambda result: result["cross_encoder_score"],
            reverse=True,
        )

    # Assign final reranking positions.
    final_results = reranked_results[:top_k]

    for rank, result in enumerate(final_results, start=1):

        result["rerank_position"] = rank

    return final_results


# ---------------------------------------------------------
# 3. DISPLAY RESULTS
# ---------------------------------------------------------

def display_results(query, results):

    print("\n" + "=" * 90)

    print("CROSS-ENCODER RERANKING")

    print("QUERY:", query)

    print("=" * 90)

    if not results:

        print("\nNo results found.")

        return

    for result in results:

        print("\n" + "-" * 90)

        print("RERANK POSITION:", result["rerank_position"])

        print(
            "CROSS-ENCODER SCORE:",
            round(result["cross_encoder_score"], 4),
        )

        print("ORIGINAL RRF RANK:", result["rank"])

        print("CHUNK ID:", result["chunk_id"])

        print("DOCUMENT:", result["document_name"])

        print("SOURCE PAGES:", result["page_numbers"])

        print("RETRIEVAL SOURCES:", result["retrieval_sources"])

        print("CITATION MATCH:", result["citation_match_type"])

        print("\nRETRIEVED TEXT:")

        print(result["text"])

    print("\n" + "=" * 90)


# ---------------------------------------------------------
# 4. INTERACTIVE CLI
# ---------------------------------------------------------

def main():

    from src.retrieval.hybrid_retrieval import (
        initialize_retrieval,
        search,
    )

    components = initialize_retrieval()

    reranker = load_reranker()

    while True:

        query = input(
            "\nEnter a regulatory question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":

            print("Exiting CrossEncoder reranking.")

            break

        if not query:

            print("Please enter a question.")

            continue

        # Retrieve more candidates than the final output.
        hybrid_results = search(
            query=query,
            components=components,
            top_k=DEFAULT_CANDIDATE_K,
            candidate_k=DEFAULT_CANDIDATE_K,
        )

        # Rerank the hybrid results.
        reranked_results = rerank(
            query=query,
            results=hybrid_results,
            model=reranker,
            top_k=TOP_K,
        )

        display_results(
            query,
            reranked_results,
        )


if __name__ == "__main__":

    main()
