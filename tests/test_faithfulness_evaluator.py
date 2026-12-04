
import pytest

import json

from unittest.mock import Mock

from src.evaluation.faithfulness_evaluator import (
    extract_claims,
    build_evidence,
    evaluate_faithfulness,
    llm_batch_claim_verifier,
)


# ---------------------------------------------------------
# CLAIM EXTRACTION TESTS
# ---------------------------------------------------------

def test_extract_claims():
    answer = """
    Answer:

    The manufacturer must establish written procedures
    for the receipt of drug product components.

    Each container must be appropriately identified.

    Sources:
    [S1] - CFR Part 211
    """

    claims = extract_claims(answer)

    assert len(claims) == 2
    assert "written procedures" in claims[0]
    assert "appropriately identified" in claims[1]


def test_extract_claims_handles_markdown_bullets_and_numbering():
    answer = """
    - The manufacturer must establish written procedures.
    * Each container must be appropriately identified.
    • Components must be sampled according to approved procedures.
    1. Quality control records must be reviewed.
    2) Deviations must be investigated promptly.
    """

    claims = extract_claims(answer)

    assert len(claims) == 5

    assert "written procedures" in claims[0]
    assert "appropriately identified" in claims[1]
    assert "sampled according to approved procedures" in claims[2]
    assert "records must be reviewed" in claims[3]
    assert "investigated promptly" in claims[4]


def test_extract_claims_ignores_markdown_headings_and_sources():
    answer = """
    # Answer

    The manufacturer must establish written procedures
    for pharmaceutical manufacturing operations.

    ## Regulatory Sources

    [S1] - CFR Part 211
    [S2] - FDA Data Integrity Guidance
    """

    claims = extract_claims(answer)

    assert len(claims) == 1
    assert "written procedures" in claims[0]
    assert not any("CFR Part 211" in claim for claim in claims)


def test_extract_claims_preserves_regulatory_references():
    answer = """
    Under 21 CFR 211.84(c)(2), each component must be
    sampled according to appropriate procedures.

    Section 211.192 requires production and control records
    to be reviewed and approved.
    """

    claims = extract_claims(answer)

    assert len(claims) == 2
    assert "211.84(c)(2)" in claims[0]
    assert "211.192" in claims[1]


# ---------------------------------------------------------
# EVIDENCE RETRIEVAL TESTS
# ---------------------------------------------------------

def test_build_evidence_uses_cited_source():
    results = [
        {
            "chunk_id": "chunk_1",
            "document_name": "CFR",
            "page_numbers": [10],
            "text": "Evidence one",
        },
        {
            "chunk_id": "chunk_2",
            "document_name": "FDA",
            "page_numbers": [5],
            "text": "Evidence two",
        },
    ]

    evidence = build_evidence(
        "The requirement applies [S2].",
        results,
    )

    assert len(evidence) == 1
    assert evidence[0]["chunk_id"] == "chunk_2"


# ---------------------------------------------------------
# FAITHFULNESS EVALUATION TESTS
# ---------------------------------------------------------

def test_faithfulness_score():
    answer = """
    The manufacturer must establish written procedures [S1].

    Each container must be identified [S1].

    This statement is not established by the evidence [S1].
    """

    results = [
        {
            "chunk_id": "chunk_1",
            "document_name": "CFR",
            "page_numbers": [10],
            "text": "Relevant regulatory evidence.",
        }
    ]

    verdicts = [
        "SUPPORTED",
        "SUPPORTED",
        "NOT_SUPPORTED",
    ]

    def mock_verifier(claim, evidence):
        verdict = verdicts.pop(0)

        return {
            "verdict": verdict,
            "reason": "Mock evaluation.",
        }

    result = evaluate_faithfulness(
        answer,
        results,
        verifier=mock_verifier,
    )

    assert result["status"] == "completed"
    assert result["total_claims"] == 3
    assert result["supported_claims"] == 2
    assert result["unsupported_claims"] == 1
    assert result["faithfulness_score"] == 2 / 3


def test_empty_answer():
    result = evaluate_faithfulness(
        "",
        [],
        verifier=lambda claim, evidence: {},
    )

    assert result["status"] == "not_evaluated"
    assert result["faithfulness_score"] is None


def test_no_factual_claims():
    answer = """
    # Answer

    Sources:

    [S1] - CFR Part 211
    """

    result = evaluate_faithfulness(
        answer,
        [],
        verifier=lambda claim, evidence: {},
    )

    assert result["status"] == "not_evaluated"
    assert result["reason"] == "No factual claims could be extracted."
    assert result["claims"] == []
    assert result["faithfulness_score"] is None


# ---------------------------------------------------------
# BATCH VERIFIER TESTS
# ---------------------------------------------------------

def test_batch_verifier_returns_individual_claim_results():

    batch = [
        {
            "claim_index": 1,
            "claim": "The manufacturer must establish procedures.",
            "evidence": [
                {
                    "document_name": "CFR",
                    "chunk_id": "chunk_1",
                    "page_numbers": [10],
                    "text": "Written procedures must be established.",
                }
            ],
        },
        {
            "claim_index": 2,
            "claim": "Each container must be identified.",
            "evidence": [
                {
                    "document_name": "CFR",
                    "chunk_id": "chunk_2",
                    "page_numbers": [11],
                    "text": "Each container must be identified.",
                }
            ],
        },
    ]

    client = Mock()

    client.generate.return_value = {
        "answer": """
        {
            "results": [
                {
                    "claim_index": 1,
                    "verdict": "SUPPORTED",
                    "reason": "Evidence supports the claim."
                },
                {
                    "claim_index": 2,
                    "verdict": "NOT_SUPPORTED",
                    "reason": "Evidence does not establish the claim."
                }
            ]
        }
        """
    }

    results = llm_batch_claim_verifier(
        batch=batch,
        client=client,
    )

    assert len(results) == 2

    assert results[1]["verdict"] == "SUPPORTED"
    assert results[2]["verdict"] == "NOT_SUPPORTED"

    client.generate.assert_called_once()


def test_batch_verifier_ignores_missing_and_invalid_results():

    batch = [
        {
            "claim_index": 1,
            "claim": "Claim one.",
            "evidence": [],
        },
        {
            "claim_index": 2,
            "claim": "Claim two.",
            "evidence": [],
        },
    ]

    client = Mock()

    client.generate.return_value = {
        "answer": """
        {
            "results": [
                {
                    "claim_index": 1,
                    "verdict": "INVALID_VERDICT",
                    "reason": "Invalid verdict."
                },
                {
                    "claim_index": 999,
                    "verdict": "SUPPORTED",
                    "reason": "Unknown claim."
                }
            ]
        }
        """
    }

    results = llm_batch_claim_verifier(
        batch=batch,
        client=client,
    )

    assert results == {}


def test_batch_verifier_rejects_invalid_json():

    batch = [
        {
            "claim_index": 1,
            "claim": "Claim one.",
            "evidence": [],
        }
    ]

    client = Mock()

    client.generate.return_value = {
        "answer": "This is not valid JSON"
    }

    with pytest.raises(ValueError, match="invalid batch JSON"):

        llm_batch_claim_verifier(
            batch=batch,
            client=client,
        )


def test_batch_verifier_rejects_missing_results_list():

    batch = [
        {
            "claim_index": 1,
            "claim": "Claim one.",
            "evidence": [],
        }
    ]

    client = Mock()

    client.generate.return_value = {
        "answer": '{"message": "No results returned"}'
    }

    with pytest.raises(ValueError, match="results list"):

        llm_batch_claim_verifier(
            batch=batch,
            client=client,
        )


def test_batch_verifier_empty_batch():

    client = Mock()

    results = llm_batch_claim_verifier(
        batch=[],
        client=client,
    )

    assert results == {}

    client.generate.assert_not_called()


def test_evaluation_uses_batches_of_five():

    answer = "\n".join([
        "The manufacturer must establish written procedures [S1].",
        "Each container must be identified [S1].",
        "Components must be sampled according to procedures [S1].",
        "Quality control records must be reviewed [S1].",
        "Deviations must be investigated promptly [S1].",
        "Production records must be maintained [S1].",
        "Equipment must be cleaned appropriately [S1].",
    ])

    results = [
        {
            "chunk_id": "chunk_1",
            "document_name": "CFR",
            "page_numbers": [10],
            "text": "Relevant regulatory evidence.",
        }
    ]

    client = Mock()

    client.generate.side_effect = [
        {
            "answer": json.dumps({
                "results": [
                    {
                        "claim_index": index,
                        "verdict": "SUPPORTED",
                        "reason": "Supported by evidence.",
                    }
                    for index in range(1, 6)
                ]
            })
        },
        {
            "answer": json.dumps({
                "results": [
                    {
                        "claim_index": index,
                        "verdict": "SUPPORTED",
                        "reason": "Supported by evidence.",
                    }
                    for index in range(6, 8)
                ]
            })
        },
    ]

    evaluation = evaluate_faithfulness(
        answer,
        results,
        client=client,
    )

    assert evaluation["status"] == "completed"
    assert evaluation["total_claims"] == 7
    assert evaluation["supported_claims"] == 7
    assert evaluation["faithfulness_score"] == 1.0

    # Seven claims should require only two LLM requests.
    assert client.generate.call_count == 2


def test_failed_batch_does_not_trigger_individual_requests():

    answer = """
    The manufacturer must establish written procedures [S1].

    Each container must be identified [S1].
    """

    results = [
        {
            "chunk_id": "chunk_1",
            "document_name": "CFR",
            "page_numbers": [10],
            "text": "Relevant regulatory evidence.",
        }
    ]

    client = Mock()

    client.generate.side_effect = RuntimeError(
        "Simulated API rate limit."
    )

    evaluation = evaluate_faithfulness(
        answer,
        results,
        client=client,
    )

    assert evaluation["status"] == "completed_with_errors"
    assert evaluation["evaluation_errors"] == 2

    # The failed batch must not cause individual retries.
    assert client.generate.call_count == 1
