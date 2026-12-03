
import json
import re
from pathlib import Path
from collections import defaultdict


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"

OUTPUT_DIR = PROCESSED_DIR / "retrieval_records"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DOCUMENT-SPECIFIC CONFIGURATION
# ============================================================

# Part 212 begins after the continuation of Section 211.208
# in this particular downloaded Part 211 PDF.
PART_211_LAST_CHUNK_INDEX = 142


# Merge the two substantive chunks containing Section 211.84.
CFR_21184_MERGE = {
    "cfr_part_211_52": "cfr_part_211_54"
}


# This chunk contains only a repeated heading and PDF artifacts.
CFR_ARTIFACT_ONLY_CHUNKS = {
    "cfr_part_211_53"
}


# This first chunk contains only a verified PDF production footer.
CFR_VERIFIED_EMPTY_ARTIFACTS = {
    "cfr_part_211_0": "rmajette on LAPJN3WLY3PROD with CFR"
}


# ============================================================
# FILE LOADING
# ============================================================

def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


# ============================================================
# PDF ARTIFACT CLEANUP
# ============================================================

def clean_pdf_artifacts(text, document_name, chunk_id):
    """
    Remove only verified PDF extraction artifacts.

    Uses line-based matching for known CFR headers and footers
    to avoid accidentally deleting meaningful regulatory text.
    """

    if not isinstance(text, str):
        return ""

    if document_name == "cfr_part_211":

        cleaned_lines = []

        for line in text.splitlines():

            stripped = line.strip()

            # Verified CFR production footer.
            if stripped == "rmajette on LAPJN3WLY3PROD with CFR":
                continue

            # Verified running page header.
            if stripped == "Food and Drug Administration, HHS":
                continue

            # Verified CFR publication metadata.
            if re.match(
                r"^VerDate\s+Sep(?:<11>|&lt;11&gt;)2014",
                stripped
            ):
                continue

            # Part 212 running header, only in known chunk 142.
            if (
                chunk_id == "cfr_part_211_142"
                and re.fullmatch(r"Pt\.\s*212", stripped)
            ):
                continue

            cleaned_lines.append(line)

        text = "\n".join(cleaned_lines)

    # Normalize excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# PAGE PROVENANCE
# ============================================================

def extract_page_numbers_from_items(items):
    """
    Extract unique PDF page numbers from Docling doc_items.
    """

    pages = set()

    for item in items:

        for provenance in item.get("prov", []):

            page_number = provenance.get("page_no")

            if page_number is not None:
                pages.add(page_number)

    return sorted(pages)


def extract_page_numbers(table):
    """
    Extract page numbers from a Docling table.
    """

    pages = set()

    for provenance in table.get("prov", []):

        page_number = provenance.get("page_no")

        if page_number is not None:
            pages.add(page_number)

    return sorted(pages)


# ============================================================
# SECTION 211.84 CONTINUATION MERGING
# ============================================================

def merge_21184_continuation(primary_text, continuation_text):
    """
    Join the interrupted Section 211.84(c)(2) sentence.

    Primary:
    ...prevent contamination of

    Continuation:
    - their contents and contamination of other components...

    Remove the leading Markdown bullet and join the sentence
    without flattening the remaining paragraphs.
    """

    primary_text = primary_text.rstrip()
    continuation_text = continuation_text.lstrip()

    # Remove the leading Markdown bullet from the continuation.
    continuation_text = re.sub(
        r"^\s*[-*]\s+",
        "",
        continuation_text,
        count=1
    )

    # Verify that the expected sentence is being merged.
    if (
        primary_text.endswith("contamination of")
        and continuation_text.startswith("their contents")
    ):

        return (
            primary_text
            + " "
            + continuation_text
        ).strip()

    # Do not silently perform an unexpected merge.
    raise ValueError(
        "Unexpected Section 211.84 continuation format.\n"
        f"Primary ending: {primary_text[-150:]}\n"
        f"Continuation beginning: {continuation_text[:150]}"
    )


# ============================================================
# TABLE SERIALIZATION
# ============================================================

def serialize_table(table, table_index, document_name, headings=None):
    """
    Convert a Docling table into header-aware row records.

    Each meaningful table row becomes an independent
    retrieval record while preserving column associations.
    """

    if table.get("label") == "document_index":
        return []

    table_data = table.get("data", {})
    cells = table_data.get("table_cells", [])

    if not cells:
        return []

    # Group cells by their original row position.
    rows = defaultdict(list)

    for cell in cells:

        row_index = cell.get("start_row_offset_idx", 0)

        rows[row_index].append(cell)

    # Identify column headers.
    headers = {}

    for cell in cells:

        if cell.get("column_header"):

            col = cell.get("start_col_offset_idx", 0)

            headers[col] = cell.get("text", "").strip()

    # Generate a record for each non-header row.
    records = []

    for row_index in sorted(rows):

        row_cells = rows[row_index]

        # Skip rows containing only column headers.
        if all(cell.get("column_header") for cell in row_cells):
            continue

        parts = []

        for cell in sorted(
            row_cells,
            key=lambda item: item.get(
                "start_col_offset_idx", 0
            )
        ):

            value = cell.get("text", "").strip()

            if not value:
                continue

            col = cell.get("start_col_offset_idx", 0)

            if col in headers:

                header = headers[col]

            elif table_index == 8 and col == 1:

                # Table IX has an unlabelled source column.
                # Do not invent a regulatory column heading.
                header = "Unlabelled source column 2"

            else:

                header = f"Column {col + 1}"

            parts.append(f"{header}: {value}")

        if not parts:
            continue

        table_text = (
            f"Document: {document_name}\n"
            f"Table: {table_index + 1}\n"
            f"Section: {', '.join(headings or [])}\n"
            f"Table row:\n"
            + "\n".join(parts)
        )

        records.append({

            "chunk_id": (
                f"{document_name}_table_{table_index}_row_{row_index}"
            ),

            "document_name": document_name,

            "record_type": "table_row",

            "text": table_text,

            "metadata": {

                "table_index": table_index,

                "row_index": row_index,

                "page_numbers": extract_page_numbers(table),

                "section_headings": headings or [],

                "source_table_ref": table.get("self_ref"),

                "table_label": table.get("label"),

                "cells": [
                    {
                        "text": cell.get("text"),
                        "row": cell.get("start_row_offset_idx"),
                        "column": cell.get("start_col_offset_idx"),
                        "row_span": cell.get("row_span"),
                        "col_span": cell.get("col_span")
                    }
                    for cell in row_cells
                ]
            }
        })

    return records


# ============================================================
# BUILD DOCUMENT RETRIEVAL RECORDS
# ============================================================

def build_document_records(document_name):

    print(f"\nProcessing: {document_name}")

    json_path = PROCESSED_DIR / f"{document_name}.json"

    chunks_path = (
        CHUNKS_DIR / f"{document_name}_chunks.jsonl"
    )

    document = load_json(json_path)
    chunks = load_jsonl(chunks_path)

    records = []

    excluded_chunks = 0
    empty_chunks = 0

    # Allow us to retrieve continuation chunks by their IDs.
    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    # ========================================================
    # 1. PRESERVE VALID TEXT CHUNKS
    # ========================================================

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        # ----------------------------------------------------
        # Exclude the known artifact-only CFR chunk.
        # ----------------------------------------------------

        if (
            document_name == "cfr_part_211"
            and chunk_id in CFR_ARTIFACT_ONLY_CHUNKS
        ):

            excluded_chunks += 1
            continue

        # ----------------------------------------------------
        # Skip the continuation because it will be merged
        # into its primary Section 211.84 record.
        # ----------------------------------------------------

        if (
            document_name == "cfr_part_211"
            and chunk_id in CFR_21184_MERGE.values()
        ):

            continue

        # ----------------------------------------------------
        # Exclude Part 212 content from the Part 211 corpus.
        # Keep chunk 142 because it continues Section 211.208.
        # ----------------------------------------------------

        if document_name == "cfr_part_211":

            chunk_index = int(
                chunk_id.rsplit("_", 1)[-1]
            )

            if chunk_index > PART_211_LAST_CHUNK_INDEX:

                excluded_chunks += 1
                continue

        # ----------------------------------------------------
        # Clean verified PDF artifacts.
        # ----------------------------------------------------

        original_text = chunk.get(
            "contextualized_text", ""
        )

        record_text = clean_pdf_artifacts(
            text=original_text,
            document_name=document_name,
            chunk_id=chunk_id
        )

        # ----------------------------------------------------
        # Handle the verified artifact-only first CFR chunk.
        # ----------------------------------------------------

        if (
            document_name == "cfr_part_211"
            and chunk_id in CFR_VERIFIED_EMPTY_ARTIFACTS
        ):

            expected_artifact = (
                CFR_VERIFIED_EMPTY_ARTIFACTS[chunk_id]
            )

            if original_text.strip() != expected_artifact:

                raise ValueError(
                    f"Unexpected content in {chunk_id}. "
                    "Inspect before excluding this chunk."
                )

            if record_text:

                raise ValueError(
                    f"Known PDF artifact was not cleaned correctly: "
                    f"{chunk_id}"
                )

            excluded_chunks += 1

            print(
                "Excluded verified PDF artifact-only chunk:",
                chunk_id
            )

            continue

        # ----------------------------------------------------
        # Do not silently discard unexpected source content.
        # ----------------------------------------------------

        if not record_text:

            if original_text and original_text.strip():

                raise ValueError(
                    f"Cleanup removed all text from a "
                    f"non-empty source chunk: {chunk_id}"
                )

            empty_chunks += 1

            print(
                f"Skipping genuinely empty source chunk: "
                f"{chunk_id}"
            )

            continue

        # Copy metadata so the original chunk is not modified.
        metadata = dict(chunk.get("metadata", {}))

        # ----------------------------------------------------
        # Merge complete Section 211.84 continuation.
        # ----------------------------------------------------

        if (
            document_name == "cfr_part_211"
            and chunk_id in CFR_21184_MERGE
        ):

            continuation_id = CFR_21184_MERGE[chunk_id]

            continuation = chunk_lookup.get(continuation_id)

            if continuation is None:

                raise ValueError(
                    f"Required continuation chunk missing: "
                    f"{continuation_id}"
                )

            continuation_original_text = continuation.get(
                "contextualized_text", ""
            )

            continuation_text = clean_pdf_artifacts(
                text=continuation_original_text,
                document_name=document_name,
                chunk_id=continuation_id
            )

            if not continuation_text:

                raise ValueError(
                    f"Continuation chunk is empty: "
                    f"{continuation_id}"
                )

            # Join the interrupted regulatory sentence.
            record_text = merge_21184_continuation(
                primary_text=record_text,
                continuation_text=continuation_text
            )

            # Preserve provenance from both source chunks.
            primary_items = metadata.get("doc_items", [])

            continuation_items = (
                continuation.get("metadata", {}).get(
                    "doc_items", []
                )
            )

            metadata["doc_items"] = (
                primary_items + continuation_items
            )

            metadata["source_chunk_ids"] = [
                chunk_id,
                continuation_id
            ]

            # Preserve page provenance from both chunks.
            page_numbers = set(
                metadata.get("page_numbers", [])
            )

            page_numbers.update(
                extract_page_numbers_from_items(
                    primary_items + continuation_items
                )
            )

            metadata["page_numbers"] = sorted(page_numbers)

            print(
                "Merged continuation:",
                chunk_id,
                "+",
                continuation_id
            )

        # ----------------------------------------------------
        # Restore the correct parent section heading for
        # the continuation of Section 211.208.
        # ----------------------------------------------------

        if (
            document_name == "cfr_part_211"
            and chunk_id == "cfr_part_211_142"
        ):

            metadata["headings"] = [
                "§211.208 Drug product salvaging."
            ]

        # ----------------------------------------------------
        # Save normalized text record.
        # ----------------------------------------------------

        records.append({

            "chunk_id": chunk_id,

            "document_name": document_name,

            "record_type": "text_chunk",

            "text": record_text,

            "metadata": metadata
        })

    # ========================================================
    # 2. ASSOCIATE TABLE REFERENCES WITH CHUNK HEADINGS
    # ========================================================

    table_headings = {}

    for chunk in chunks:

        metadata = chunk.get("metadata", {})

        headings = metadata.get("headings", [])

        for item in metadata.get("doc_items", []):

            if item.get("label", "").lower() == "table":

                table_ref = item.get("self_ref")

                if table_ref:

                    table_headings[table_ref] = headings

    # ========================================================
    # 3. CONVERT MEANINGFUL ORIGINAL TABLES INTO ROW RECORDS
    # ========================================================

    table_count = 0
    table_row_count = 0

    for index, table in enumerate(
        document.get("tables", [])
    ):

        if table.get("label") == "document_index":
            continue

        table_ref = table.get("self_ref")

        headings = table_headings.get(
            table_ref, []
        )

        table_records = serialize_table(
            table=table,
            table_index=index,
            document_name=document_name,
            headings=headings
        )

        records.extend(table_records)

        if table_records:

            table_count += 1

            table_row_count += len(table_records)

    # ========================================================
    # 4. CHECK RECORD INTEGRITY BEFORE SAVING
    # ========================================================

    seen_ids = set()

    for record in records:

        chunk_id = record["chunk_id"]

        if chunk_id in seen_ids:

            raise ValueError(
                f"Duplicate retrieval record ID: {chunk_id}"
            )

        seen_ids.add(chunk_id)

        if not record["text"].strip():

            raise ValueError(
                f"Empty retrieval record detected: {chunk_id}"
            )

    # ========================================================
    # 5. SAVE NORMALIZED RETRIEVAL RECORDS
    # ========================================================

    output_path = (
        OUTPUT_DIR / f"{document_name}_records.jsonl"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    # ========================================================
    # 6. DOCUMENT SUMMARY
    # ========================================================

    print("\n---------- DOCUMENT SUMMARY ----------")

    print("Original chunks:", len(chunks))

    print("Excluded unrelated/artifact chunks:", excluded_chunks)

    print("Genuinely empty chunks skipped:", empty_chunks)

    print("Meaningful tables serialized:", table_count)

    print("Structured table rows:", table_row_count)

    print("Total retrieval records:", len(records))

    print("Saved:", output_path)

    return len(records)


# ============================================================
# MAIN
# ============================================================

def main():

    documents = [
        "cfr_part_211",
        "fda_data_integrity",
        "ich_q10"
    ]

    total_records = 0

    for document_name in documents:

        total_records += build_document_records(
            document_name
        )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total retrieval records:", total_records)

    print("Output directory:", OUTPUT_DIR)

    print("===========================================")


if __name__ == "__main__":
    main()
