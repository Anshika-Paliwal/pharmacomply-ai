
import pytest

from src.retrieval.citation_retrieval import (
    extract_citations,
    section_matches_record,
    subsection_matches_record,
    search,
)



@pytest.fixture
def sample_records():
    """
    Small sample regulatory records.

    These imitate the structure of our actual retrieval records
    without loading the embedding model or FAISS index.
    """

    return [
        {
            "chunk_id": "section_a",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": (
                "(a) Each component shall be tested.\n"
                "(b) Samples shall be representative."
            ),
            "metadata": {
                "headings": ["§211.84 Testing and approval of components"],
                "page_numbers": [7],
            },
        },
        {
            "chunk_id": "section_c",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": (
                "(c) Samples shall be examined and tested as follows:\n"
                "(1) At least one test shall be conducted.\n"
                "(2) Containers shall be opened, sampled, and resealed "
                "to prevent contamination.\n"
                "(d) Special handling requirements shall apply."
            ),
            "metadata": {
                "headings": ["§211.84 Testing and approval of components"],
                "page_numbers": [8],
            },
        },
        {
            "chunk_id": "section_other",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": (
                "This record mentions §211.84(c)(2), "
                "but it belongs to a different regulatory section."
            ),
            "metadata": {
                "headings": ["§211.82 Receipt and storage of components"],
                "page_numbers": [6],
            },
        },
    ]



# --------------------------------------------------
# 1. CITATION EXTRACTION
# --------------------------------------------------

@pytest.mark.parametrize(
    "query, expected_section, expected_subsections",
    [
        (
            "What does 21 CFR 211.84(c)(2) require?",
            "211.84",
            ["c", "2"],
        ),
        (
            "Explain §211.84(c)(2)",
            "211.84",
            ["c", "2"],
        ),
        (
            "Explain 211.84(c)(2)",
            "211.84",
            ["c", "2"],
        ),
        (
            "What does 21 CFR 211.84 cover?",
            "211.84",
            [],
        ),
    ],
)
def test_extract_citations(
    query,
    expected_section,
    expected_subsections,
):
    citations = extract_citations(query)

    assert len(citations) == 1
    assert citations[0]["section"] == expected_section
    assert citations[0]["subsections"] == expected_subsections


def test_extract_citations_returns_empty_for_normal_question():
    query = "How should incoming pharmaceutical components be sampled?"

    citations = extract_citations(query)

    assert citations == []


# --------------------------------------------------
# 2. SECTION MATCHING
# --------------------------------------------------

def test_section_matches_record_by_heading(sample_records):
    record = sample_records[0]

    assert section_matches_record("211.84", record) is True


def test_section_does_not_match_unrelated_heading(sample_records):
    record = sample_records[2]

    assert section_matches_record("211.84", record) is False


# --------------------------------------------------
# 3. SUBSECTION MATCHING
# --------------------------------------------------

def test_exact_subsection_matches_record(sample_records):
    record = sample_records[1]

    assert subsection_matches_record(["c", "2"], record) is True


def test_missing_subsection_does_not_match(sample_records):
    record = sample_records[0]

    assert subsection_matches_record(["c", "2"], record) is False


# --------------------------------------------------
# 4. CITATION-AWARE SEARCH
# --------------------------------------------------

def test_exact_match_ranks_above_section_only_matches(sample_records):
    results = search(
        "What does 21 CFR 211.84(c)(2) require?",
        sample_records,
        top_k=5,
    )

    assert len(results) >= 1

    # The exact subsection should be ranked first.
    assert results[0]["chunk_id"] == "section_c"
    assert results[0]["match_type"] == "exact_match"

    # Other chunks under the same section may be returned
    # as section-only matches.
    for result in results[1:]:
        assert result["match_type"] == "section_only"


def test_missing_subsection_never_produces_exact_match(sample_records):
    results = search(
        "What does 21 CFR 211.84(c)(99) require?",
        sample_records,
        top_k=5,
    )

    assert len(results) >= 1

    assert all(
        result["match_type"] != "exact_match"
        for result in results
    )


def test_body_reference_does_not_create_false_section_match(sample_records):
    results = search(
        "What does 21 CFR 211.84 cover?",
        sample_records,
        top_k=5,
    )

    result_ids = [record["chunk_id"] for record in results]

    # This record mentions 211.84 in its text but its heading
    # belongs to 211.82. It must not be retrieved.
    assert "section_other" not in result_ids


def test_search_returns_empty_for_question_without_citation(sample_records):
    results = search(
        "How should incoming components be sampled?",
        sample_records,
        top_k=5,
    )

    assert results == []
