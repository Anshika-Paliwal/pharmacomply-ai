
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "artifacts" / "embeddings"

TOP_K = 5


# ---------------------------------------------------------
# 1. LOAD RETRIEVAL RECORDS
# ---------------------------------------------------------

def load_records():

    records_path = EMBEDDING_DIR / "records.jsonl"

    records = []

    with records_path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("No retrieval records found.")

    print("Records loaded:", len(records))

    return records


# ---------------------------------------------------------
# 2. EXTRACT REGULATORY CITATIONS
# ---------------------------------------------------------

def extract_citations(query):
    """
    Extract regulatory section citations from a query.

    Supported examples:
        21 CFR 211.84(c)(2)
        §211.84(c)(2)
        211.84(c)(2)
        21 CFR 211.84

    Returns a list of structured citation dictionaries.
    """

    pattern = (
        r"(?:(?:21)\s*CFR\s*)?"
        r"§?\s*"
        r"(\d+(?:\.\d+)+)"
        r"((?:\s*\([a-z0-9]+\))*)"
    )

    matches = re.finditer(
        pattern,
        query,
        flags=re.IGNORECASE
    )

    citations = []

    for match in matches:

        section = match.group(1)

        subsection_text = match.group(2)

        subsections = re.findall(
            r"\(([a-z0-9]+)\)",
            subsection_text,
            flags=re.IGNORECASE
        )

        citations.append({
            "regulation": "21 CFR",
            "section": section,
            "subsections": [
                value.lower() for value in subsections
            ],
            "original": match.group(0).strip()
        })

    return citations


# ---------------------------------------------------------
# 3. GET RECORD HEADINGS
# ---------------------------------------------------------

def get_headings(record):

    metadata = record.get("metadata", {})

    headings = metadata.get(
        "headings",
        metadata.get("section_headings", [])
    )

    if isinstance(headings, str):
        headings = [headings]

    return headings or []


# ---------------------------------------------------------
# 4. MATCH SECTION HEADING
# ---------------------------------------------------------

def section_matches_record(section, record):
    """
    Match the requested section against the record's
    actual section headings.

    We deliberately do not search arbitrary body references.
    For example, a mention of §211.84 inside another section
    should not make that record an exact section match.
    """

    headings = get_headings(record)

    for heading in headings:

        pattern = (
            r"§?\s*"
            + re.escape(section)
            + r"(?![\d.])"
        )

        if re.search(
            pattern,
            heading,
            flags=re.IGNORECASE
        ):
            return True

    return False


# ---------------------------------------------------------
# 5. MATCH SUBSECTION PATH
# ---------------------------------------------------------

def subsection_matches_record(subsections, record):
    """
    Check whether the requested subsection hierarchy
    appears in the record text.

    Example:
        Requested: (c)(2)

        Source:
            (c) Samples shall be collected...
            (1) Containers shall be cleaned...
            (2) Containers shall be opened, sampled...

    The child subsection must appear after its parent
    and before the next parent-level letter subsection.
    """

    if not subsections:
        return True

    text = record.get("text", "")

    # Currently support letter -> numeric hierarchy,
    # such as (c)(2).
    if len(subsections) != 2:
        return False

    parent = re.escape(subsections[0])
    child = re.escape(subsections[1])

    # Find the requested parent subsection.
    parent_pattern = (
        r"\(\s*" + parent + r"\s*\)"
    )

    parent_match = re.search(
        parent_pattern,
        text,
        flags=re.IGNORECASE
    )

    if not parent_match:
        return False

    # Restrict the child search to the parent subsection.
    remaining_text = text[parent_match.end():]

    # Stop before the next letter-level subsection.
    next_parent = re.search(
        r"\(\s*[a-z]\s*\)",
        remaining_text,
        flags=re.IGNORECASE
    )

    if next_parent:
        remaining_text = remaining_text[:next_parent.start()]

    child_pattern = (
        r"\(\s*" + child + r"\s*\)"
    )

    return bool(
        re.search(
            child_pattern,
            remaining_text,
            flags=re.IGNORECASE
        )
    )


# ---------------------------------------------------------
# 6. GET SOURCE PAGE NUMBERS
# ---------------------------------------------------------

def get_source_pages(record):

    metadata = record.get("metadata", {})

    page_numbers = metadata.get("page_numbers", [])

    if not page_numbers:

        for item in metadata.get("doc_items", []):

            for provenance in item.get("prov", []):

                page_number = provenance.get("page_no")

                if page_number is not None:
                    page_numbers.append(page_number)

    return sorted(set(page_numbers))


# ---------------------------------------------------------
# 7. CITATION-AWARE SEARCH
# ---------------------------------------------------------

def search(query, records, top_k=TOP_K):
    """
    Search records using explicit regulatory citations.

    Exact section + subsection matches rank first.
    Section-only matches rank second.

    Records are not modified.
    """

    if top_k <= 0:
        return []

    citations = extract_citations(query)

    if not citations:
        return []

    results = []

    for citation in citations:

        section = citation["section"]

        subsections = citation["subsections"]

        for record in records:

            if not section_matches_record(section, record):
                continue

            subsection_match = subsection_matches_record(
                subsections,
                record
            )

            if subsections and subsection_match:
                match_type = "exact_match"

                match_score = 2

            elif not subsections:
                match_type = "section_match"

                match_score = 1

            else:
                match_type = "section_only"

                match_score = 0

            results.append({
                "match_score": match_score,
                "match_type": match_type,
                "citation": citation["original"],
                "section": section,
                "subsections": subsections,
                "chunk_id": record["chunk_id"],
                "document_name": record["document_name"],
                "record_type": record.get("record_type"),
                "text": record["text"],
                "page_numbers": get_source_pages(record),
                "metadata": record.get("metadata", {})
            })

    # Exact subsection matches first, then section matches.
    results.sort(
        key=lambda result: result["match_score"],
        reverse=True
    )

    # Remove duplicate chunk results.
    unique_results = []
    seen_chunk_ids = set()

    for result in results:

        chunk_id = result["chunk_id"]

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)

        result["rank"] = len(unique_results) + 1

        unique_results.append(result)

        if len(unique_results) >= top_k:
            break

    return unique_results


# ---------------------------------------------------------
# 8. DISPLAY RESULTS
# ---------------------------------------------------------

def display_results(query, citations, results):

    print("\n" + "=" * 80)
    print("USER QUERY:", query)
    print("=" * 80)

    if not citations:
        print("\nNo regulatory citation detected.")
        print("Use dense or BM25 retrieval instead.")
        return

    print("\nEXTRACTED CITATIONS:")

    for citation in citations:

        print(
            f"Section: {citation['section']} | "
            f"Subsections: {citation['subsections']}"
        )

    if not results:
        print("\nNo matching section headings found.")
        return

    for result in results:

        print("\n" + "-" * 80)

        print("RANK:", result["rank"])
        print("MATCH TYPE:", result["match_type"])
        print("MATCHED CITATION:", result["citation"])
        print("CHUNK ID:", result["chunk_id"])
        print("DOCUMENT:", result["document_name"])
        print("SOURCE PAGES:", result["page_numbers"])

        print(
            "HEADINGS:",
            get_headings({
                "metadata": result["metadata"]
            })
        )

        print("\nRETRIEVED TEXT:")
        print(result["text"])

    print("\n" + "=" * 80)


# ---------------------------------------------------------
# 9. INTERACTIVE CLI
# ---------------------------------------------------------

def main():

    records = load_records()

    print("\nCitation-aware retrieval initialized.")

    while True:

        query = input(
            "\nEnter a regulatory question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":

            print("Exiting citation retrieval.")

            break

        if not query:

            print("Please enter a question.")

            continue

        citations = extract_citations(query)

        results = search(
            query=query,
            records=records,
            top_k=TOP_K
        )

        display_results(
            query=query,
            citations=citations,
            results=results
        )


if __name__ == "__main__":
    main()
