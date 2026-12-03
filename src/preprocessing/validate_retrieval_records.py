
import json
import re
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECORDS_DIR = (
    PROJECT_ROOT / "data" / "processed" / "retrieval_records"
)

EXPECTED_RECORDS = {
    "cfr_part_211_records": 140,
    "fda_data_integrity_records": 69,
    "ich_q10_records": 109,
}

EXPECTED_TABLE_ROWS = {
    "cfr_part_211_records": 0,
    "fda_data_integrity_records": 0,
    "ich_q10_records": 10,
}


def load_records(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def validate_document(file_name, expected_count, expected_table_rows):

    path = RECORDS_DIR / f"{file_name}.jsonl"

    print("\n" + "=" * 65)
    print("DOCUMENT:", file_name)
    print("=" * 65)

    if not path.exists():
        print("ERROR: Retrieval records file not found:", path)
        return False

    records = load_records(path)

    errors = []

    # 1. Validate total record count.
    print("Total records:", len(records))

    if len(records) != expected_count:
        errors.append(
            f"Expected {expected_count} records, found {len(records)}"
        )

    # 2. Validate record types.
    type_counts = Counter(
        record.get("record_type") for record in records
    )

    print("Record types:", dict(type_counts))

    table_row_count = type_counts.get("table_row", 0)

    print("Structured table rows:", table_row_count)

    if table_row_count != expected_table_rows:
        errors.append(
            f"Expected {expected_table_rows} table rows, "
            f"found {table_row_count}"
        )

    # 3. Validate required fields and non-empty text.
    invalid_records = []

    for record in records:

        required_fields = [
            "chunk_id",
            "document_name",
            "record_type",
            "text",
            "metadata"
        ]

        missing_fields = [
            field for field in required_fields
            if field not in record
        ]

        if missing_fields:
            invalid_records.append({
                "chunk_id": record.get("chunk_id", "UNKNOWN"),
                "problem": f"Missing fields: {missing_fields}"
            })
            continue

        if not isinstance(record["text"], str) or not record["text"].strip():
            invalid_records.append({
                "chunk_id": record["chunk_id"],
                "problem": "Empty or invalid text"
            })

        if not isinstance(record["metadata"], dict):
            invalid_records.append({
                "chunk_id": record["chunk_id"],
                "problem": "Metadata must be a dictionary"
            })

    print("Invalid records:", len(invalid_records))

    for item in invalid_records:
        print("  ", item)

    if invalid_records:
        errors.append("Invalid records detected")

    # 4. Validate unique chunk IDs.
    chunk_ids = [
        record.get("chunk_id")
        for record in records
    ]

    duplicate_ids = [
        chunk_id
        for chunk_id, count in Counter(chunk_ids).items()
        if count > 1
    ]

    print("Duplicate chunk IDs:", len(duplicate_ids))

    if duplicate_ids:
        print("Duplicate IDs:", duplicate_ids)
        errors.append("Duplicate chunk IDs detected")

    # 5. CFR-specific checks.
    if file_name == "cfr_part_211_records":

        record_lookup = {
            record["chunk_id"]: record
            for record in records
        }

        # Confirm the merged Section 211.84 record exists.
        merged_record = record_lookup.get("cfr_part_211_52")

        if merged_record is None:
            errors.append("Merged Section 211.84 record is missing")

        else:
            merged_text = merged_record["text"]

            normalized_text = re.sub(
                r"\s+",
                " ",
                merged_text
            )

            required_sentence = (
                "prevent contamination of their contents and "
                "contamination of other components, drug product "
                "containers, or closures."
            )

            if required_sentence not in normalized_text:
                errors.append(
                    "Complete Section 211.84 paragraph (c)(2) "
                    "was not found in the merged record"
                )
            else:
                print("Section 211.84 continuation: PASSED")

            expected_source_ids = [
                "cfr_part_211_52",
                "cfr_part_211_54"
            ]

            actual_source_ids = merged_record.get(
                "metadata", {}
            ).get("source_chunk_ids", [])

            if actual_source_ids != expected_source_ids:
                errors.append(
                    "Section 211.84 source chunk provenance is incorrect"
                )
            else:
                print("Section 211.84 source provenance: PASSED")

        # Confirm the artifact-only and continuation chunks
        # were not retained as independent records.
        forbidden_ids = {
            "cfr_part_211_53",
            "cfr_part_211_54"
        }

        present_forbidden_ids = forbidden_ids.intersection(
            set(chunk_ids)
        )

        if present_forbidden_ids:
            errors.append(
                f"Unexpected standalone chunks: {present_forbidden_ids}"
            )
        else:
            print("Standalone artifact/continuation chunks: PASSED")

        # Check for known PDF artifacts.
        artifact_patterns = [
            r"VerDate\s+Sep",
            r"rmajette on LAPJN3WLY3PROD with CFR",
            r"Food and Drug Administration, HHS",
            r"(?m)^\s*Pt\.\s*212\s*$"
        ]

        artifact_records = []

        for record in records:

            for pattern in artifact_patterns:

                if re.search(
                    pattern,
                    record["text"],
                    flags=re.IGNORECASE
                ):
                    artifact_records.append(
                        record["chunk_id"]
                    )
                    break

        print(
            "Records containing known PDF artifacts:",
            len(artifact_records)
        )

        if artifact_records:
            print("Affected records:", artifact_records)
            errors.append("Known PDF artifacts remain in CFR records")

    # 6. Final result.
    if errors:
        print("\nVALIDATION: FAILED")

        for error in errors:
            print("ERROR:", error)

        return False

    print("\nVALIDATION: PASSED")
    return True


def main():

    print("\n========== RETRIEVAL RECORD VALIDATION ==========")

    all_passed = True
    total_records = 0

    for file_name, expected_count in EXPECTED_RECORDS.items():

        expected_table_rows = EXPECTED_TABLE_ROWS[file_name]

        passed = validate_document(
            file_name=file_name,
            expected_count=expected_count,
            expected_table_rows=expected_table_rows
        )

        if not passed:
            all_passed = False

        path = RECORDS_DIR / f"{file_name}.jsonl"

        # Count records for the final summary.
        if path.exists():
            total_records += len(load_records(path))

    print("\n========== FINAL VALIDATION SUMMARY ==========")
    print("Expected total records:", sum(EXPECTED_RECORDS.values()))
    print("Actual total records:", total_records)

    if all_passed:
        print("Overall validation: ALL CHECKS PASSED")
    else:
        print("Overall validation: FAILED")

    print("===============================================")


if __name__ == "__main__":
    main()
