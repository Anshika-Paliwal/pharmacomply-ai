
import json
from pathlib import Path

import faiss
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "artifacts" / "embeddings"
INDEX_DIR = PROJECT_ROOT / "artifacts" / "vector_index"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

INDEX_NAME = "pharma_compliance.index"
CONFIG_NAME = "index_config.json"


def load_embeddings():
    """Load embeddings and their corresponding retrieval records."""

    embeddings_path = EMBEDDING_DIR / "embeddings.npy"
    records_path = EMBEDDING_DIR / "records.jsonl"

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_path}"
        )

    if not records_path.exists():
        raise FileNotFoundError(
            f"Record mapping file not found: {records_path}"
        )

    embeddings = np.load(embeddings_path)

    records = []

    with records_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    print("Embedding shape:", embeddings.shape)
    print("Record count:", len(records))

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D matrix.")

    if embeddings.shape[0] != len(records):
        raise ValueError(
            "Embedding count and record count do not match."
        )

    if embeddings.shape[0] == 0:
        raise ValueError("No embeddings found.")

    if embeddings.shape[1] == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            "Embeddings are not normalized. "
            "Normalize them before using IndexFlatIP."
        )

    return embeddings, records


def build_index(embeddings):
    """Build an exact inner-product FAISS index."""

    dimension = embeddings.shape[1]

    # Normalized vectors + inner product = cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("\n========== FAISS INDEX SUMMARY ==========")
    print("Index type:", type(index).__name__)
    print("Vector dimension:", index.d)
    print("Vectors indexed:", index.ntotal)
    print("=========================================")

    return index


def save_index(index, records):
    """Save the FAISS index and its configuration."""

    index_path = INDEX_DIR / INDEX_NAME
    config_path = INDEX_DIR / CONFIG_NAME

    faiss.write_index(index, str(index_path))

    config = {
        "index_type": "IndexFlatIP",
        "similarity_metric": "inner_product",
        "equivalent_metric_for_normalized_vectors": "cosine_similarity",
        "embedding_dimension": index.d,
        "number_of_vectors": index.ntotal,
        "number_of_records": len(records)
    }

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nIndex saved:", index_path)
    print("Configuration saved:", config_path)


def verify_saved_index(expected_count, expected_dimension):
    """Reload the saved index and verify its integrity."""

    index_path = INDEX_DIR / INDEX_NAME

    if not index_path.exists():
        raise FileNotFoundError(
            f"Saved FAISS index not found: {index_path}"
        )

    loaded_index = faiss.read_index(str(index_path))

    print("\n========== INDEX VERIFICATION ==========")
    print("Reloaded index type:", type(loaded_index).__name__)
    print("Reloaded vector count:", loaded_index.ntotal)
    print("Reloaded dimension:", loaded_index.d)

    if loaded_index.ntotal != expected_count:
        raise ValueError(
            f"Unexpected number of vectors in saved index. "
            f"Expected: {expected_count}, "
            f"Found: {loaded_index.ntotal}"
        )

    if loaded_index.d != expected_dimension:
        raise ValueError(
            f"Unexpected embedding dimension. "
            f"Expected: {expected_dimension}, "
            f"Found: {loaded_index.d}"
        )

    if not isinstance(loaded_index, faiss.IndexFlatIP):
        raise ValueError(
            "Unexpected FAISS index type. "
            "Expected IndexFlatIP."
        )

    print("FAISS index verification: PASSED")
    print("========================================")


def main():
    # 1. Load embeddings and corresponding records.
    embeddings, records = load_embeddings()

    # 2. Build the FAISS index.
    index = build_index(embeddings)

    # 3. Verify in-memory consistency.
    if index.ntotal != len(records):
        raise ValueError(
            "FAISS index and record counts differ."
        )

    # 4. Save index and configuration.
    save_index(index, records)

    # 5. Reload and verify the saved index.
    verify_saved_index(
        expected_count=len(records),
        expected_dimension=embeddings.shape[1]
    )


if __name__ == "__main__":
    main()
