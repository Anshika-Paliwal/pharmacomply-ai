
import pytest

from src.generation.prompt_builder import (
    format_evidence,
    build_prompt,
)


@pytest.fixture
def sample_results():

    return [
        {
            "document_name": "cfr_part_211",
            "page_numbers": [7, 8],
            "citation_match_type": "exact_match",
            "text": "Containers must be opened and resealed safely.",
            "metadata": {
                "headings": ["211.84 Testing and approval"],
            },
        }
    ]


def test_format_evidence_includes_source_label(sample_results):

    evidence = format_evidence(sample_results)

    assert "SOURCE [S1]" in evidence


def test_format_evidence_includes_document_name(sample_results):

    evidence = format_evidence(sample_results)

    assert "cfr_part_211" in evidence


def test_format_evidence_includes_page_numbers(sample_results):

    evidence = format_evidence(sample_results)

    assert "7, 8" in evidence


def test_format_evidence_includes_retrieved_text(sample_results):

    evidence = format_evidence(sample_results)

    assert "opened and resealed safely" in evidence


def test_format_evidence_empty_results():

    assert format_evidence([]) == ""


def test_build_prompt_includes_question(sample_results):

    prompt = build_prompt(
        "What does section 211.84 require?",
        sample_results,
    )

    assert "What does section 211.84 require?" in prompt


def test_build_prompt_includes_citation_instructions(sample_results):

    prompt = build_prompt(
        "What does section 211.84 require?",
        sample_results,
    )

    assert "[S1]" in prompt


def test_build_prompt_includes_abstention_instruction(sample_results):

    prompt = build_prompt(
        "What does section 211.84 require?",
        sample_results,
    )

    assert "insufficient" in prompt.lower()


def test_build_prompt_empty_query_raises_error():

    with pytest.raises(ValueError):

        build_prompt("", [])


def test_build_prompt_without_evidence():

    prompt = build_prompt(
        "What are the requirements?",
        [],
    )

    assert "No supporting evidence was retrieved." in prompt
