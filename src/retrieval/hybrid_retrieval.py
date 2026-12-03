
from src.retrieval import (
    dense_retrieval,
    bm25_retrieval,
    citation_retrieval,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

TOP_K = 5

CANDIDATE_K = 20

RRF_K = 60

DENSE_WEIGHT = 1.0

BM25_WEIGHT = 1.0

CITATION_EXACT_WEIGHT = 2.0

CITATION_SECTION_WEIGHT = 1.0

CITATION_SECTION_ONLY_WEIGHT = 0.5


# ---------------------------------------------------------
# 1. INITIALIZE RETRIEVAL COMPONENTS
# ---------------------------------------------------------

def initialize_retrieval():
    """
    Load all retrieval components once.

    The same records are shared across all three
    retrieval strategies to maintain chunk alignment.
    """

    print("\nInitializing hybrid retrieval...")

    # Load FAISS index and its corresponding records.
    index, records = (
        dense_retrieval.load_retrieval_components()
    )

    # Load embedding model once.
    model = dense_retrieval.load_embedding_model()

    # Build BM25 using the same records.
    bm25 = bm25_retrieval.build_bm25_index(records)

    print("\nHybrid retrieval initialized successfully.")

    print("Total records:", len(records))
    print("Dense index vectors:", index.ntotal)
    print("BM25 documents:", len(records))

    return {
        "index": index,
        "records": records,
        "model": model,
        "bm25": bm25,
    }


# ---------------------------------------------------------
# 2. GET CITATION CONTRIBUTION WEIGHT
# ---------------------------------------------------------

def get_citation_weight(match_type):
    """
    Assign different weights to citation-aware results.

    Exact subsection matches receive the highest weight.
    Section-only matches receive a lower weight because
    their requested subsection was not verified.
    """

    if match_type == "exact_match":
        return CITATION_EXACT_WEIGHT

    if match_type == "section_match":
        return CITATION_SECTION_WEIGHT

    if match_type == "section_only":
        return CITATION_SECTION_ONLY_WEIGHT

    return 0.0


# ---------------------------------------------------------
# 3. RECIPROCAL RANK FUSION
# ---------------------------------------------------------

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    citation_results,
    top_k=TOP_K,
):
    """
    Combine rankings from dense, BM25 and citation retrieval.

    RRF formula:

        RRF(d) = sum(weight / (RRF_K + rank))

    Raw similarity and BM25 scores are not directly
    compared because they use different scales.

    Results are deduplicated using chunk_id.
    """

    if top_k <= 0:
        return []

    fused_results = {}

    retrieval_lists = [
        ("dense", dense_results),
        ("bm25", bm25_results),
        ("citation", citation_results),
    ]

    for strategy, results in retrieval_lists:

        for result in results:

            chunk_id = result["chunk_id"]

            rank = result["rank"]

            # Initialize a result the first time
            # we encounter its chunk ID.
            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document_name": result["document_name"],
                    "record_type": result.get("record_type"),
                    "text": result["text"],
                    "page_numbers": result["page_numbers"],
                    "metadata": result.get("metadata", {}),

                    "rrf_score": 0.0,

                    "retrieval_sources": [],

                    "source_ranks": {},

                    "source_scores": {},

                    "citation_match_type": None,

                    "matched_citations": [],
                }

            fused = fused_results[chunk_id]

            # Determine strategy-specific contribution.
            if strategy == "dense":

                weight = DENSE_WEIGHT

                source_score = result["similarity_score"]

            elif strategy == "bm25":

                weight = BM25_WEIGHT

                source_score = result["bm25_score"]

            else:

                weight = get_citation_weight(
                    result["match_type"]
                )

                source_score = result["match_score"]

                match_priority = {
                    "exact_match": 3,
                    "section_match": 2,
                    "section_only": 1,
                }

                current_match = fused["citation_match_type"]

                new_match = result["match_type"]

                if (
                    current_match is None
                    or match_priority.get(new_match, 0)
                    > match_priority.get(current_match, 0)
                ):
                    fused["citation_match_type"] = new_match

                if result.get("citation"):
                    if result["citation"] not in fused["matched_citations"]:
                        fused["matched_citations"].append(
                            result["citation"]
                        )

            # Reciprocal Rank Fusion contribution.
            contribution = weight / (RRF_K + rank)

            fused["rrf_score"] += contribution

            # Preserve individual retrieval information.
            if strategy not in fused["retrieval_sources"]:

                fused["retrieval_sources"].append(strategy)

            fused["source_ranks"][strategy] = rank

            fused["source_scores"][strategy] = source_score

    # Sort by combined RRF score.
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )

    # Assign final ranks.
    final_results = []

    for result in ranked_results[:top_k]:

        result["rank"] = len(final_results) + 1

        final_results.append(result)

    return final_results


# ---------------------------------------------------------
# 4. HYBRID SEARCH
# ---------------------------------------------------------

def search(
    query,
    components,
    top_k=TOP_K,
    candidate_k=CANDIDATE_K,
):
    """
    Execute all retrieval strategies and combine results.
    """

    if not query.strip():
        return []

    if top_k <= 0 or candidate_k <= 0:
        return []

    index = components["index"]

    records = components["records"]

    model = components["model"]

    bm25 = components["bm25"]

    # ---------------------------------------------
    # Dense retrieval
    # ---------------------------------------------

    dense_results = dense_retrieval.search(
        query=query,
        index=index,
        records=records,
        model=model,
        top_k=candidate_k,
    )

    # ---------------------------------------------
    # BM25 retrieval
    # ---------------------------------------------

    bm25_results = bm25_retrieval.search(
        query=query,
        bm25=bm25,
        records=records,
        top_k=candidate_k,
    )

    # ---------------------------------------------
    # Citation-aware retrieval
    # ---------------------------------------------

    citation_results = citation_retrieval.search(
        query=query,
        records=records,
        top_k=candidate_k,
    )

    # ---------------------------------------------
    # Reciprocal Rank Fusion
    # ---------------------------------------------

    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        citation_results=citation_results,
        top_k=top_k,
    )

    return hybrid_results


# ---------------------------------------------------------
# 5. DISPLAY RESULTS
# ---------------------------------------------------------

def display_results(query, results):

    print("\n" + "=" * 90)

    print("HYBRID RETRIEVAL")

    print("QUERY:", query)

    print("=" * 90)

    if not results:

        print("\nNo relevant records found.")

        return

    for result in results:

        print("\n" + "-" * 90)

        print("FINAL RANK:", result["rank"])

        print(
            "RRF SCORE:",
            round(result["rrf_score"], 6)
        )

        print("CHUNK ID:", result["chunk_id"])

        print("DOCUMENT:", result["document_name"])

        print("RECORD TYPE:", result["record_type"])

        print("SOURCE PAGES:", result["page_numbers"])

        print(
            "RETRIEVAL SOURCES:",
            result["retrieval_sources"]
        )

        print(
            "SOURCE RANKS:",
            result["source_ranks"]
        )

        print(
            "SOURCE SCORES:",
            result["source_scores"]
        )

        print(
            "CITATION MATCH TYPE:",
            result["citation_match_type"]
        )

        print(
            "MATCHED CITATIONS:",
            result["matched_citations"]
        )

        headings = result["metadata"].get(
            "headings",
            result["metadata"].get("section_headings", [])
        )

        print("HEADINGS:", headings)

        print("\nRETRIEVED TEXT:")

        print(result["text"])

    print("\n" + "=" * 90)


# ---------------------------------------------------------
# 6. INTERACTIVE CLI
# ---------------------------------------------------------

def main():

    components = initialize_retrieval()

    while True:

        query = input(
            "\nEnter a regulatory question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":

            print("Exiting hybrid retrieval.")

            break

        if not query:

            print("Please enter a question.")

            continue

        results = search(
            query=query,
            components=components,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
        )

        display_results(query, results)


if __name__ == "__main__":

    main()
