
import pytest

from unittest.mock import Mock

from src.generation.answer_generator import (
    generate_answer,
    extract_citations,
    build_source_map,
    validate_citations,
    ABSTENTION_MESSAGE,
)


@pytest.fixture
def sample_results():
    return [
        {
            "chunk_id": "cfr_part_211_52_part_2",
            "document_name": "cfr_part_211",
            "page_numbers": [8],
            "text": "Components shall be tested before use.",
            "citation_match_type": "exact_match",
            "metadata": {
                "headings": ["211.84 Testing and approval"]
            },
        },
        {
            "chunk_id": "fda_data_integrity_42",
            "document_name": "fda_data_integrity",
            "page_numbers": [11],
            "text": "Access to computer systems should be restricted.",
            "citation_match_type": "not_applicable",
            "metadata": {
                "headings": ["Access to systems"]
            },
        },
    ]


@pytest.fixture
def mock_client():
    client = Mock()

    client.generate.return_value = {
        "answer": (
            "Components must be tested before use [S1]. "
            "Access should be restricted [S2]."
        ),
        "model": "llama3.2:latest",
        "done": True,
        "total_duration": 1000000,
        "prompt_eval_count": 100,
        "eval_count": 50,
    }

    return client


def test_extract_citations():
    answer = "First claim [S1]. Second claim [S2]. Another [S1]."

    result = extract_citations(answer)

    assert result == ["S1", "S2"]


def test_extract_citations_without_references():
    assert extract_citations("No citations here.") == []


def test_build_source_map(sample_results):
    result = build_source_map(sample_results)

    assert "S1" in result
    assert "S2" in result

    assert result["S1"]["chunk_id"] == (
        "cfr_part_211_52_part_2"
    )

    assert result["S2"]["document_name"] == (
        "fda_data_integrity"
    )


def test_valid_citations(sample_results):
    source_map = build_source_map(sample_results)

    answer = "Components must be tested [S1]."

    result = validate_citations(answer, source_map)

    assert result["status"] == "valid"
    assert result["valid_citations"] == ["S1"]
    assert result["invalid_citations"] == []


def test_invalid_citations(sample_results):
    source_map = build_source_map(sample_results)

    answer = "This requirement is mentioned in [S7]."

    result = validate_citations(answer, source_map)

    assert result["status"] == "invalid_citations"
    assert result["invalid_citations"] == ["S7"]


def test_missing_citations(sample_results):
    source_map = build_source_map(sample_results)

    answer = "Components must be tested before use."

    result = validate_citations(answer, source_map)

    assert result["status"] == "missing_citations"


def test_generate_answer_success(
    sample_results,
    mock_client,
):
    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    assert result["abstained"] is False

    assert result["answer"].startswith(
        "Components must be tested"
    )

    assert result["citation_validation"]["status"] == "valid"

    assert result["sources"]["S1"]["chunk_id"] == (
        "cfr_part_211_52_part_2"
    )

    assert result["generation_metadata"]["model"] == (
        "llama3.2:latest"
    )

    mock_client.generate.assert_called_once()


def test_generate_answer_without_evidence(mock_client):
    result = generate_answer(
        query="What does the regulation require?",
        retrieved_results=[],
        client=mock_client,
    )

    assert result["abstained"] is True
    assert result["abstention_reason"] == "no_retrieved_evidence"
    assert result["answer"] == ABSTENTION_MESSAGE

    mock_client.generate.assert_not_called()


def test_empty_query_raises_error(mock_client):
    with pytest.raises(ValueError):
        generate_answer(
            query="",
            retrieved_results=[],
            client=mock_client,
        )


def test_invalid_results_type_raises_error(mock_client):
    with pytest.raises(ValueError):
        generate_answer(
            query="Test question",
            retrieved_results=None,
            client=mock_client,
        )


def test_generation_metadata_is_preserved(
    sample_results,
    mock_client,
):
    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    metadata = result["generation_metadata"]

    assert metadata["total_duration"] == 1000000
    assert metadata["prompt_eval_count"] == 100
    assert metadata["eval_count"] == 50


def test_invalid_citation_is_flagged(
    sample_results,
    mock_client,
):
    mock_client.generate.return_value["answer"] = (
        "The requirement is [S1]. Another source [S9]."
    )

    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    assert result["citation_validation"]["status"] == (
        "invalid_citations"
    )

    assert result["citation_validation"]["invalid_citations"] == [
        "S9"
    ]


def test_citation_recovery_success(sample_results, mock_client):
    mock_client.generate.side_effect = [
        {
            "answer": "Components must be tested before use.",
            "model": "llama3.2:latest",
            "total_duration": 1000000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
        {
            "answer": (
                "Components must be tested before use [S1]."
            ),
            "model": "llama3.2:latest",
            "total_duration": 2000000,
            "prompt_eval_count": 150,
            "eval_count": 60,
        },
    ]

    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    assert result["initial_answer"] == (
        "Components must be tested before use."
    )

    assert result["answer"] == (
        "Components must be tested before use [S1]."
    )

    assert result["citation_validation"]["status"] == "valid"

    assert result["citation_recovery"]["retry_attempted"] is True
    assert result["citation_recovery"]["retry_succeeded"] is True
    assert result["citation_recovery"]["attempts"] == 2

    assert mock_client.generate.call_count == 2


def test_citation_recovery_failure(sample_results, mock_client):
    mock_client.generate.side_effect = [
        {
            "answer": "No citations in the first answer.",
            "model": "llama3.2:latest",
            "total_duration": 1000000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
        {
            "answer": "Still no citations in the second answer.",
            "model": "llama3.2:latest",
            "total_duration": 2000000,
            "prompt_eval_count": 150,
            "eval_count": 60,
        },
    ]

    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    assert result["citation_validation"]["status"] == (
        "missing_citations"
    )

    assert result["citation_recovery"]["retry_attempted"] is True
    assert result["citation_recovery"]["retry_succeeded"] is False

    assert result["citation_recovery"]["attempts"] == 2
    assert mock_client.generate.call_count == 2


def test_valid_initial_citations_do_not_trigger_retry(
    sample_results,
    mock_client,
):
    result = generate_answer(
        query="What are the requirements?",
        retrieved_results=sample_results,
        client=mock_client,
    )

    assert result["citation_validation"]["status"] == "valid"

    assert result["citation_recovery"]["retry_attempted"] is False
    assert result["citation_recovery"]["retry_succeeded"] is False

    assert result["citation_recovery"]["attempts"] == 1
    assert mock_client.generate.call_count == 1
