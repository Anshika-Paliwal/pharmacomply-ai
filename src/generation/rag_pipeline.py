
from src.retrieval import (
    hybrid_retrieval,
    cross_encoder_reranker,
)

from src.generation.answer_generator import generate_answer
from src.evaluation.faithfulness_evaluator import (
    evaluate_faithfulness,
)

from src.generation.llm_client import create_llm_client

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

TOP_K = 5
CANDIDATE_K = 20


# ---------------------------------------------------------
# 1. INITIALIZE COMPLETE RAG PIPELINE
# ---------------------------------------------------------

def initialize_pipeline():
    """
    Initialize retrieval and reranking components once.
    """

    print("\nInitializing PharmaComply AI...")

    retrieval_components = (
        hybrid_retrieval.initialize_retrieval()
    )

    reranker = cross_encoder_reranker.load_reranker()

    pipeline = {
        "retrieval_components": retrieval_components,
        "reranker": reranker,
    }

    print("\nPharmaComply AI initialized successfully.")

    return pipeline


# ---------------------------------------------------------
# 2. PROCESS USER QUESTION
# ---------------------------------------------------------

def answer_question(
    query,
    pipeline,
    top_k=TOP_K,
    candidate_k=CANDIDATE_K,
    client=None,
    evaluate=False,
    faithfulness_verifier=None,
):
    """
    Execute the complete RAG workflow.

    Optional faithfulness evaluation can be enabled
    without changing normal answer generation.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(pipeline, dict):
        raise ValueError("Invalid pipeline configuration.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive.")

    required_components = {
        "retrieval_components",
        "reranker",
    }

    if not required_components.issubset(pipeline):
        raise ValueError("Pipeline components are incomplete.")

    retrieval_components = pipeline["retrieval_components"]
    reranker = pipeline["reranker"]

    # -----------------------------------------------------
    # STEP 1: HYBRID RETRIEVAL
    # -----------------------------------------------------

    print("\n[1/5] Running hybrid retrieval...")

    hybrid_results = hybrid_retrieval.search(
        query=query,
        components=retrieval_components,
        top_k=candidate_k,
        candidate_k=candidate_k,
    )

    print("Hybrid candidates retrieved:", len(hybrid_results))

    # -----------------------------------------------------
    # STEP 2: CROSS-ENCODER RERANKING
    # -----------------------------------------------------

    print("\n[2/5] Reranking retrieved evidence...")

    reranked_results = cross_encoder_reranker.rerank(
        query=query,
        results=hybrid_results,
        model=reranker,
        top_k=top_k,
    )

    print("Final evidence passages:", len(reranked_results))

    # -----------------------------------------------------
    # STEP 3, 4 AND 5:
    # GENERATION AND CITATION VALIDATION
    # -----------------------------------------------------

    print("\n[3/5] Building grounded prompt...")
    print("[4/5] Generating answer...")
    print("[5/5] Validating source citations...")

    # Create one client and reuse it for both generation
    # and optional faithfulness evaluation.
    if client is None and reranked_results:
        client = create_llm_client()

    result = generate_answer(
        query=query,
        retrieved_results=reranked_results,
        client=client,
    )

    # -----------------------------------------------------
    # STEP 6: OPTIONAL FAITHFULNESS EVALUATION
    # -----------------------------------------------------

    result["faithfulness_evaluation"] = {
        "status": "not_requested",
        "faithfulness_score": None,
    }

    if evaluate:

        print("\n[6/6] Evaluating answer faithfulness...")

        try:
            evaluation = evaluate_faithfulness(
                answer=result.get("answer", ""),
                retrieved_results=reranked_results,
                verifier=faithfulness_verifier,
                client=client,
            )

            result["faithfulness_evaluation"] = evaluation

        except Exception as exc:

            result["faithfulness_evaluation"] = {
                "status": "evaluation_failed",
                "reason": str(exc),
                "faithfulness_score": None,
            }

    # -----------------------------------------------------
    # ATTACH RETRIEVAL METADATA
    # -----------------------------------------------------

    result["retrieval_metadata"] = {
        "hybrid_candidate_count": len(hybrid_results),
        "final_evidence_count": len(reranked_results),
        "top_k": top_k,
        "candidate_k": candidate_k,
    }

    result["retrieved_results"] = reranked_results

    return result


# ---------------------------------------------------------
# 3. DISPLAY FINAL ANSWER
# ---------------------------------------------------------

def display_answer(query, result):

    print("\n" + "=" * 90)
    print("PHARMACOMPLY AI")
    print("=" * 90)

    print("\nQUESTION:")
    print(query)

    print("\nANSWER:")
    print(result["answer"])

    print("\nABSTAINED:")
    print(result["abstained"])

    print("\nCITATION VALIDATION:")
    print(result["citation_validation"])

    print("\nFAITHFULNESS EVALUATION:")
    print(result.get("faithfulness_evaluation"))

    print("\nSOURCES:")

    for source_id, source in result["sources"].items():

        print("\n", source_id)
        print("Document:", source["document_name"])
        print("Pages:", source["page_numbers"])
        print("Headings:", source["headings"])
        print("Chunk ID:", source["chunk_id"])
        print("Citation match:", source["citation_match_type"])

    print("\nGENERATION METADATA:")
    print(result["generation_metadata"])

    print("\nRETRIEVAL METADATA:")
    print(result["retrieval_metadata"])

    print("\n" + "=" * 90)


# ---------------------------------------------------------
# 4. INTERACTIVE CLI
# ---------------------------------------------------------

def main():

    pipeline = initialize_pipeline()

    print("\nPharmaComply AI is ready.")

    while True:

        query = input(
            "\nEnter a pharmaceutical compliance question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":

            print("\nExiting PharmaComply AI.")
            break

        if not query:

            print("Please enter a question.")
            continue

        try:

            result = answer_question(
                query=query,
                pipeline=pipeline,
                evaluate=False,
            )

            display_answer(query, result)

        except Exception as exc:

            print("\nAn error occurred while processing a question.")
            print("Error:", exc)


if __name__ == "__main__":

    main()
