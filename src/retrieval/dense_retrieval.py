
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "artifacts" / "embeddings"
INDEX_DIR = PROJECT_ROOT / "artifacts" / "vector_index"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


def load_retrieval_components():
    index_path = INDEX_DIR / "pharma_compliance.index"
    records_path = EMBEDDING_DIR / "records.jsonl"

    index = faiss.read_index(str(index_path))

    records = []

    with records_path.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    if index.ntotal != len(records):
        raise ValueError(
            "FAISS index and record mapping are misaligned."
        )

    if index.d != 384:
        raise ValueError(
            f"Unexpected index dimension: {index.d}"
        )

    print("FAISS vectors:", index.ntotal)
    print("Records loaded:", len(records))

    return index, records


def load_embedding_model():
    print("\nLoading embedding model:", MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    return model


def embed_query(query, model):
    token_count = len(
        model.tokenizer.encode(
            query,
            add_special_tokens=True,
            truncation=False
        )
    )

    if token_count > model.max_seq_length:
        raise ValueError(
            f"Query exceeds model token limit: "
            f"{token_count} > {model.max_seq_length}"
        )

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    return query_embedding


def get_source_pages(record):
    metadata = record.get("metadata", {})

    # Structured table-row records store page numbers directly.
    page_numbers = metadata.get("page_numbers", [])

    # Text chunks store page numbers inside Docling provenance.
    if not page_numbers:
        page_numbers = []

        for item in metadata.get("doc_items", []):
            for provenance in item.get("prov", []):
                page_number = provenance.get("page_no")

                if page_number is not None:
                    page_numbers.append(page_number)

    return sorted(set(page_numbers))


def search(query, index, records, model, top_k=TOP_K):
    query_embedding = embed_query(query, model)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, record_index in zip(scores[0], indices[0]):
        if record_index < 0:
            continue

        record = records[int(record_index)]

        result = {
            "rank": len(results) + 1,
            "similarity_score": float(score),
            "chunk_id": record["chunk_id"],
            "document_name": record["document_name"],
            "record_type": record.get("record_type"),
            "text": record["text"],
            "page_numbers": get_source_pages(record),
            "metadata": record.get("metadata", {})
        }

        results.append(result)

    return results


def display_results(query, results):
    print("\n" + "=" * 80)
    print("USER QUERY:", query)
    print("=" * 80)

    for result in results:
        print("\n" + "-" * 80)
        print("RANK:", result["rank"])
        print("SIMILARITY SCORE:",
              round(result["similarity_score"], 4))
        print("CHUNK ID:", result["chunk_id"])
        print("DOCUMENT:", result["document_name"])
        print("RECORD TYPE:", result["record_type"])
        print("SOURCE PAGES:", result["page_numbers"])

        headings = result["metadata"].get(
            "headings",
            result["metadata"].get("section_headings", [])
        )

        print("HEADINGS:", headings)
        print("\nRETRIEVED TEXT:")
        print(result["text"])

    print("\n" + "=" * 80)


def main():
    index, records = load_retrieval_components()
    model = load_embedding_model()

    while True:
        query = input(
            "\nEnter a regulatory question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            print("Exiting dense retrieval.")
            break

        if not query:
            print("Please enter a question.")
            continue

        results = search(
            query=query,
            index=index,
            records=records,
            model=model,
            top_k=TOP_K
        )

        display_results(query, results)


if __name__ == "__main__":
    main()
