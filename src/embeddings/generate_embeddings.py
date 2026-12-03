
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECORDS_DIR = (
    PROJECT_ROOT / "data" / "processed" / "retrieval_records"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


def load_records():
    records = []

    for path in sorted(RECORDS_DIR.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                records.append(json.loads(line))

    if not records:
        raise ValueError("No retrieval records found.")

    print("Total source records:", len(records))
    return records


def get_docling_labels(record):
    metadata = record.get("metadata", {})
    doc_items = metadata.get("doc_items", [])

    return {
        item.get("label")
        for item in doc_items
        if item.get("label")
    }


def get_table_refs(record):
    metadata = record.get("metadata", {})
    doc_items = metadata.get("doc_items", [])

    return {
        item.get("self_ref")
        for item in doc_items
        if item.get("label") == "table"
        and item.get("self_ref")
    }


def filter_records(records):
    # Identify tables already represented by structured row records.
    structured_table_refs = {
        record.get("metadata", {}).get("source_table_ref")
        for record in records
        if record.get("record_type") == "table_row"
        and record.get("metadata", {}).get("source_table_ref")
    }

    filtered_records = []

    excluded_toc = 0
    excluded_duplicate_tables = 0

    for record in records:
        labels = get_docling_labels(record)

        # Exclude chunks containing only document-index elements.
        if labels and labels == {"document_index"}:
            excluded_toc += 1
            continue

        # Exclude flattened table chunks if their original table
        # is already represented by structured table-row records.
        table_refs = get_table_refs(record)

        if table_refs.intersection(structured_table_refs):
            excluded_duplicate_tables += 1
            continue

        filtered_records.append(record)

    print("\n========== FILTERING SUMMARY ==========")
    print("Original records:", len(records))
    print("Excluded TOC records:", excluded_toc)
    print("Excluded duplicate table chunks:",
          excluded_duplicate_tables)
    print("Records after filtering:", len(filtered_records))
    print("=======================================")

    return filtered_records


def count_tokens(text, tokenizer):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )


def split_into_sentences(text):
    # Split after sentence-ending punctuation when followed
    # by whitespace and a likely sentence beginning.
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z(\[])",
        text.strip()
    )

    return [sentence for sentence in sentences if sentence.strip()]


def split_oversized_record(record, tokenizer, max_tokens):
    text = record["text"]

    sentences = split_into_sentences(text)

    # Greedily combine complete sentences while staying
    # within the model's token limit.
    parts = []
    current_part = ""

    for sentence in sentences:
        candidate = (
            f"{current_part} {sentence}".strip()
            if current_part
            else sentence
        )

        if count_tokens(candidate, tokenizer) <= max_tokens:
            current_part = candidate
        else:
            if current_part:
                parts.append(current_part)

            # A single sentence can itself exceed the limit.
            # In that rare case, split it at word boundaries.
            if count_tokens(sentence, tokenizer) > max_tokens:
                words = sentence.split()
                word_part = ""

                for word in words:
                    candidate_word_part = (
                        f"{word_part} {word}".strip()
                        if word_part
                        else word
                    )

                    if (
                        count_tokens(candidate_word_part, tokenizer)
                        <= max_tokens
                    ):
                        word_part = candidate_word_part
                    else:
                        if not word_part:
                            raise ValueError(
                                f"Single word exceeds token limit: {word}"
                            )

                        parts.append(word_part)
                        word_part = word

                if word_part:
                    current_part = word_part
                else:
                    current_part = ""
            else:
                current_part = sentence

    if current_part:
        parts.append(current_part)

    # Check that splitting did not discard any source text.
    original_normalized = " ".join(text.split())
    reconstructed_normalized = " ".join(" ".join(parts).split())

    if original_normalized != reconstructed_normalized:
        raise ValueError(
            f"Text preservation check failed for {record['chunk_id']}"
        )

    split_records = []

    for index, part in enumerate(parts, start=1):
        new_record = record.copy()
        new_record["chunk_id"] = (
            f"{record['chunk_id']}_part_{index}"
        )
        new_record["text"] = part

        new_metadata = record.get("metadata", {}).copy()
        new_metadata["parent_chunk_id"] = record["chunk_id"]
        new_metadata["part_index"] = index
        new_metadata["part_count"] = len(parts)

        new_record["metadata"] = new_metadata
        split_records.append(new_record)

    return split_records


def prepare_embedding_records(records, tokenizer, max_tokens):
    prepared_records = []
    split_count = 0

    for record in records:
        token_count = count_tokens(record["text"], tokenizer)

        if token_count <= max_tokens:
            prepared_records.append(record)
            continue

        print(
            f"\nSplitting oversized record: "
            f"{record['chunk_id']} ({token_count} tokens)"
        )

        split_records = split_oversized_record(
            record,
            tokenizer,
            max_tokens
        )

        for split_record in split_records:
            final_count = count_tokens(
                split_record["text"],
                tokenizer
            )

            if final_count > max_tokens:
                raise ValueError(
                    f"Split record still exceeds limit: "
                    f"{split_record['chunk_id']} "
                    f"({final_count} tokens)"
                )

        prepared_records.extend(split_records)
        split_count += 1

    print("\n========== PREPARATION SUMMARY ==========")
    print("Records requiring splitting:", split_count)
    print("Final embedding records:", len(prepared_records))
    print("=========================================")

    # Check unique IDs.
    chunk_ids = [
        record["chunk_id"]
        for record in prepared_records
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    # Final token validation.
    oversized = [
        record["chunk_id"]
        for record in prepared_records
        if count_tokens(record["text"], tokenizer) > max_tokens
    ]

    if oversized:
        raise ValueError(
            f"Records exceed model limit after preparation: {oversized}"
        )

    print("Final token validation: PASSED")

    return prepared_records


def generate_embeddings(records, model):
    texts = [record["text"] for record in records]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def save_embeddings(records, embeddings, model):
    embeddings_path = OUTPUT_DIR / "embeddings.npy"
    records_path = OUTPUT_DIR / "records.jsonl"
    config_path = OUTPUT_DIR / "embedding_config.json"

    np.save(embeddings_path, embeddings)

    with records_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    config = {
        "model_name": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "number_of_records": len(records),
        "normalized": True,
        "max_sequence_length": model.max_seq_length,
        "similarity_metric": "cosine_similarity",
        "batch_size": BATCH_SIZE
    }

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    norms = np.linalg.norm(embeddings, axis=1)

    print("\n========== EMBEDDING SUMMARY ==========")
    print("Records:", len(records))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])
    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())
    print("Embeddings saved:", embeddings_path)
    print("Record mapping saved:", records_path)
    print("Configuration saved:", config_path)
    print("=======================================")


def main():
    records = load_records()

    print("\nLoading embedding model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    print("Model maximum sequence length:", model.max_seq_length)

    filtered_records = filter_records(records)

    prepared_records = prepare_embedding_records(
        filtered_records,
        model.tokenizer,
        model.max_seq_length
    )

    embeddings = generate_embeddings(prepared_records, model)

    if embeddings.shape[0] != len(prepared_records):
        raise ValueError(
            "Embedding count does not match record count."
        )

    save_embeddings(prepared_records, embeddings, model)


if __name__ == "__main__":
    main()
