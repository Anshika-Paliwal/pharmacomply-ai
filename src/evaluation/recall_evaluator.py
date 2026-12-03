
import json
from pathlib import Path

from src.retrieval import (
    dense_retrieval,
    bm25_retrieval,
    hybrid_retrieval,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_eval_dataset.json"
)

TOP_K_VALUES = [1, 3, 5]
CANDIDATE_K = 20


# ---------------------------------------------------------
# 1. METRIC CALCULATIONS
# ---------------------------------------------------------

def recall_at_k(retrieved_ids, relevant_ids, k):
    """
    Fraction of relevant chunks found in the top K results.
    """

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    retrieved_top_k = set(retrieved_ids[:k])
    relevant_ids = set(relevant_ids)

    return len(retrieved_top_k & relevant_ids) / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Reciprocal rank of the first relevant retrieved chunk.
    Returns 0 if no relevant chunk is found.
    """

    relevant_ids = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def hit_at_k(retrieved_ids, relevant_ids, k):
    """
    Returns 1 if at least one relevant chunk appears in top K.
    Otherwise returns 0.
    """

    relevant_ids = set(relevant_ids)

    return int(
        any(chunk_id in relevant_ids for chunk_id in retrieved_ids[:k])
    )


# ---------------------------------------------------------
# 2. LOAD EVALUATION DATASET
# ---------------------------------------------------------

def load_evaluation_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list.")

    for index, item in enumerate(dataset):
        if not item.get("question"):
            raise ValueError(
                f"Question missing at dataset entry {index}."
            )

        if not item.get("relevant_chunk_ids"):
            raise ValueError(
                f"Relevant chunk IDs missing at dataset entry {index}."
            )

    return dataset


# ---------------------------------------------------------
# 3. EVALUATE ONE RETRIEVAL STRATEGY
# ---------------------------------------------------------

def evaluate_retriever(dataset, search_function, top_k_values=None):
    """
    Evaluates one retrieval strategy against the gold dataset.
    """

    if top_k_values is None:
        top_k_values = TOP_K_VALUES

    max_k = max(top_k_values)

    per_query_results = []

    for item in dataset:
        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        retrieved_results = search_function(question, max_k)

        retrieved_ids = [
            result["chunk_id"]
            for result in retrieved_results
        ]

        query_metrics = {
            "question": question,
            "relevant_chunk_ids": relevant_ids,
            "retrieved_chunk_ids": retrieved_ids,
            "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
            "recall": {},
            "hit_rate": {},
        }

        for k in top_k_values:
            query_metrics["recall"][k] = recall_at_k(
                retrieved_ids, relevant_ids, k
            )

            query_metrics["hit_rate"][k] = hit_at_k(
                retrieved_ids, relevant_ids, k
            )

        per_query_results.append(query_metrics)

    total_queries = len(per_query_results)

    summary = {
        "total_queries": total_queries,
        "mrr": sum(
            result["mrr"] for result in per_query_results
        ) / total_queries,
        "recall": {},
        "hit_rate": {},
        "per_query": per_query_results,
    }

    for k in top_k_values:
        summary["recall"][k] = sum(
            result["recall"][k] for result in per_query_results
        ) / total_queries

        summary["hit_rate"][k] = sum(
            result["hit_rate"][k] for result in per_query_results
        ) / total_queries

    return summary


# ---------------------------------------------------------
# 4. EVALUATE DENSE, BM25, AND HYBRID
# ---------------------------------------------------------

def run_evaluation():
    print("\nLoading evaluation dataset...")

    dataset = load_evaluation_dataset()

    print(f"Evaluation questions: {len(dataset)}")

    print("\nInitializing retrieval components...")

    # Load shared components only once.
    components = hybrid_retrieval.initialize_retrieval()

    # Each strategy receives the same query and retrieval depth.
    strategies = {
        "Dense": lambda query, k: dense_retrieval.search(
            query,
            components["index"],
            components["records"],
            components["model"],
            top_k=k,
        ),

        "BM25": lambda query, k: bm25_retrieval.search(
            query,
            components["bm25"],
            components["records"],
            top_k=k,
        ),

        "Hybrid": lambda query, k: hybrid_retrieval.search(
            query,
            components,
            top_k=k,
            candidate_k=CANDIDATE_K,
        ),
    }

    all_results = {}

    for strategy_name, search_function in strategies.items():
        print(f"\nEvaluating {strategy_name} retrieval...")

        all_results[strategy_name] = evaluate_retriever(
            dataset,
            search_function,
        )

    return all_results


# ---------------------------------------------------------
# 5. DISPLAY RESULTS
# ---------------------------------------------------------

def display_results(all_results):

    print("\n")
    print("=" * 85)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 85)

    header = (
        f"{'Strategy':<12}"
        f"{'MRR':>10}"
        f"{'Recall@1':>12}"
        f"{'Recall@3':>12}"
        f"{'Recall@5':>12}"
        f"{'Hit@5':>12}"
    )

    print(header)
    print("-" * 85)

    for strategy, metrics in all_results.items():

        print(
            f"{strategy:<12}"
            f"{metrics['mrr']:>10.4f}"
            f"{metrics['recall'][1]:>12.4f}"
            f"{metrics['recall'][3]:>12.4f}"
            f"{metrics['recall'][5]:>12.4f}"
            f"{metrics['hit_rate'][5]:>12.4f}"
        )

    print("=" * 85)


# ---------------------------------------------------------
# 6. SAVE RESULTS
# ---------------------------------------------------------

def save_results(all_results):

    output_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "retrieval_eval_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print(f"\nEvaluation results saved to: {output_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    results = run_evaluation()

    display_results(results)

    save_results(results)
