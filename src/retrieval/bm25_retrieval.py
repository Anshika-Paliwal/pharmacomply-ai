
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "artifacts" / "embeddings"

TOP_K = 5


def load_records():
    records_path = EMBEDDING_DIR / "records.jsonl"

    records = []

    with records_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("No records found.")

    print("Records loaded:", len(records))

    return records


def tokenize(text):
    """
    Normalize regulatory citations and avoid noisy standalone
    subsection numbers.

    Examples:
        §211.84(c)(2) -> 211.84(c)(2), 211.84
        §211.84       -> 211.84
        21 CFR        -> 21, cfr
        ICH Q10       -> ich, q10
    """

    text = text.lower()

    tokens = []

    # First identify complete regulatory section citations.
    citation_pattern = r"§?\d+(?:\.\d+)+(?:\([a-z0-9]+\))*"

    citations = re.findall(citation_pattern, text)

    for citation in citations:

        # Normalize: §211.84 becomes 211.84
        normalized = citation.lstrip("§")

        tokens.append(normalized)

        # Also index the base section.
        # 211.84(c)(2) -> 211.84
        base_section = normalized.split("(")[0]

        if base_section != normalized:
            tokens.append(base_section)

    # Remove citation expressions and parenthetical subsection
    # markers before extracting ordinary keywords.
    remaining_text = re.sub(citation_pattern, " ", text)

    remaining_text = re.sub(
        r"\([a-z0-9]+\)",
        " ",
        remaining_text
    )

    ordinary_tokens = re.findall(
        r"[a-z0-9]+(?:[./-][a-z0-9]+)*",
        remaining_text
    )

    tokens.extend(ordinary_tokens)

    return tokens



def get_headings(record):
    """
    Extract headings from retrieval-record metadata.
    Supports both known heading field names.
    """

    metadata = record.get("metadata", {})

    headings = metadata.get(
        "headings",
        metadata.get("section_headings", [])
    )

    if isinstance(headings, str):
        headings = [headings]

    return headings or []


def build_searchable_text(record):
    """
    Build BM25 indexing text from:
    - Document name
    - Section headings
    - Original chunk text

    Original record text remains unchanged.
    """

    document_name = record.get("document_name", "")

    headings = get_headings(record)

    original_text = record.get("text", "")

    searchable_parts = [
        document_name,
        " ".join(headings),
        original_text
    ]

    return " ".join(
        part for part in searchable_parts if part
    )


def build_bm25_index(records):

    tokenized_corpus = [
        tokenize(build_searchable_text(record))
        for record in records
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25 index created.")
    print("Documents indexed:", len(tokenized_corpus))
    print("Indexed fields: document name + headings + chunk text")

    return bm25


def get_source_pages(record):

    metadata = record.get("metadata", {})

    page_numbers = metadata.get("page_numbers", [])

    if not page_numbers:
        page_numbers = []

        for item in metadata.get("doc_items", []):
            for provenance in item.get("prov", []):

                page_number = provenance.get("page_no")

                if page_number is not None:
                    page_numbers.append(page_number)

    return sorted(set(page_numbers))


def search(query, bm25, records, top_k=TOP_K):

    query_tokens = tokenize(query)

    if not query_tokens or top_k <= 0:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1]

    results = []

    for record_index in ranked_indices:

        score = float(scores[record_index])

        # Ignore records with no matching terms.
        if score <= 0:
            continue

        record = records[int(record_index)]

        results.append({
            "rank": len(results) + 1,
            "bm25_score": score,
            "chunk_id": record["chunk_id"],
            "document_name": record["document_name"],
            "record_type": record.get("record_type"),
            "text": record["text"],
            "page_numbers": get_source_pages(record),
            "metadata": record.get("metadata", {})
        })

        if len(results) == top_k:
            break

    return results


def display_results(query, results):

    print("\n" + "=" * 80)
    print("USER QUERY:", query)
    print("=" * 80)

    if not results:
        print("No matching records found.")
        return

    for result in results:

        print("\n" + "-" * 80)

        print("RANK:", result["rank"])
        print("BM25 SCORE:", round(result["bm25_score"], 4))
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

    records = load_records()

    bm25 = build_bm25_index(records)

    while True:

        query = input(
            "\nEnter a regulatory question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            print("Exiting BM25 retrieval.")
            break

        if not query:
            print("Please enter a question.")
            continue

        results = search(
            query=query,
            bm25=bm25,
            records=records,
            top_k=TOP_K
        )

        display_results(query, results)


if __name__ == "__main__":
    main()
