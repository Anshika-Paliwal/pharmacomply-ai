
import pytest

from unittest.mock import Mock, patch

from src.generation.rag_pipeline import (
    initialize_pipeline,
    answer_question,
)


@pytest.fixture
def sample_pipeline():
    return {
        "retrieval_components": {
            "index": Mock(),
            "records": [],
            "model": Mock(),
            "bm25": Mock(),
        },
        "reranker": Mock(),
    }


@pytest.fixture
def sample_results():
    return [
        {
            "chunk_id": "cfr_part_211_52_part_2",
            "document_name": "cfr_part_211",
            "record_type": "text_chunk",
            "text": "Components must be tested before use.",
            "page_numbers": [8],
            "metadata": {
                "headings": ["211.84 Testing and approval"]
            },
            "citation_match_type": "exact_match",
            "rank": 1,
            "cross_encoder_score": 5.5,
            "rerank_position": 1,
        }
    ]


@pytest.fixture
def sample_answer():
    return {
        "answer": (
            "Components must be tested before use [S1]."
        ),
        "abstained": False,
        "abstention_reason": None,
        "sources": {
            "S1": {
                "document_name": "cfr_part_211",
                "page_numbers": [8],
                "headings": ["211.84 Testing and approval"],
                "chunk_id": "cfr_part_211_52_part_2",
                "citation_match_type": "exact_match",
            }
        },
        "citation_validation": {
            "status": "valid",
            "citations_found": ["S1"],
            "valid_citations": ["S1"],
            "invalid_citations": [],
        },
        "generation_metadata": {
            "model": "llama3.2:latest",
            "total_duration": 1000000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
    }


@patch(
    "src.generation.rag_pipeline.cross_encoder_reranker.load_reranker"
)
@patch(
    "src.generation.rag_pipeline.hybrid_retrieval.initialize_retrieval"
)
def test_initialize_pipeline(
    mock_initialize_retrieval,
    mock_load_reranker,
):

    mock_components = {
        "index": Mock(),
        "records": [],
        "model": Mock(),
        "bm25": Mock(),
    }

    mock_reranker = Mock()

    mock_initialize_retrieval.return_value = mock_components
    mock_load_reranker.return_value = mock_reranker

    pipeline = initialize_pipeline()

    assert pipeline["retrieval_components"] == mock_components
    assert pipeline["reranker"] == mock_reranker

    mock_initialize_retrieval.assert_called_once()
    mock_load_reranker.assert_called_once()


@patch("src.generation.rag_pipeline.generate_answer")
@patch(
    "src.generation.rag_pipeline.cross_encoder_reranker.rerank"
)
@patch(
    "src.generation.rag_pipeline.hybrid_retrieval.search"
)
def test_answer_question_success(
    mock_search,
    mock_rerank,
    mock_generate,
    sample_pipeline,
    sample_results,
    sample_answer,
):

    mock_search.return_value = sample_results
    mock_rerank.return_value = sample_results
    mock_generate.return_value = sample_answer

    result = answer_question(
        query="What does 21 CFR 211.84 require?",
        pipeline=sample_pipeline,
    )

    assert result["answer"] == (
        "Components must be tested before use [S1]."
    )

    assert result["citation_validation"]["status"] == "valid"

    assert result["retrieval_metadata"]["hybrid_candidate_count"] == 1

    assert result["retrieval_metadata"]["final_evidence_count"] == 1

    assert len(result["retrieved_results"]) == 1

    mock_search.assert_called_once()
    mock_rerank.assert_called_once()
    mock_generate.assert_called_once()


@patch("src.generation.rag_pipeline.generate_answer")
@patch(
    "src.generation.rag_pipeline.cross_encoder_reranker.rerank"
)
@patch(
    "src.generation.rag_pipeline.hybrid_retrieval.search"
)
def test_answer_question_passes_correct_arguments(
    mock_search,
    mock_rerank,
    mock_generate,
    sample_pipeline,
    sample_results,
    sample_answer,
):

    mock_search.return_value = sample_results
    mock_rerank.return_value = sample_results
    mock_generate.return_value = sample_answer

    answer_question(
        query="Test question",
        pipeline=sample_pipeline,
        top_k=3,
        candidate_k=15,
    )

    search_kwargs = mock_search.call_args.kwargs

    assert search_kwargs["top_k"] == 15
    assert search_kwargs["candidate_k"] == 15

    rerank_kwargs = mock_rerank.call_args.kwargs

    assert rerank_kwargs["top_k"] == 3
    assert rerank_kwargs["model"] == sample_pipeline["reranker"]


@patch("src.generation.rag_pipeline.generate_answer")
@patch(
    "src.generation.rag_pipeline.cross_encoder_reranker.rerank"
)
@patch(
    "src.generation.rag_pipeline.hybrid_retrieval.search"
)
def test_answer_question_passes_llm_client(
    mock_search,
    mock_rerank,
    mock_generate,
    sample_pipeline,
    sample_results,
    sample_answer,
):

    mock_search.return_value = sample_results
    mock_rerank.return_value = sample_results
    mock_generate.return_value = sample_answer

    custom_client = Mock()

    answer_question(
        query="Test question",
        pipeline=sample_pipeline,
        client=custom_client,
    )

    assert mock_generate.call_args.kwargs["client"] == custom_client


def test_empty_query_raises_error(sample_pipeline):

    with pytest.raises(ValueError):
        answer_question(
            query="",
            pipeline=sample_pipeline,
        )


def test_invalid_pipeline_raises_error():

    with pytest.raises(ValueError):
        answer_question(
            query="Test question",
            pipeline=None,
        )


def test_incomplete_pipeline_raises_error():

    with pytest.raises(ValueError):
        answer_question(
            query="Test question",
            pipeline={"reranker": Mock()},
        )


def test_invalid_top_k_raises_error(sample_pipeline):

    with pytest.raises(ValueError):
        answer_question(
            query="Test question",
            pipeline=sample_pipeline,
            top_k=0,
        )


def test_invalid_candidate_k_raises_error(sample_pipeline):

    with pytest.raises(ValueError):
        answer_question(
            query="Test question",
            pipeline=sample_pipeline,
            candidate_k=0,
        )


@patch("src.generation.rag_pipeline.generate_answer")
@patch(
    "src.generation.rag_pipeline.cross_encoder_reranker.rerank"
)
@patch(
    "src.generation.rag_pipeline.hybrid_retrieval.search"
)
def test_empty_retrieval_results(
    mock_search,
    mock_rerank,
    mock_generate,
    sample_pipeline,
):

    mock_search.return_value = []
    mock_rerank.return_value = []

    mock_generate.return_value = {
        "answer": "Insufficient evidence.",
        "abstained": True,
        "sources": {},
        "citation_validation": {
            "status": "not_applicable"
        },
        "generation_metadata": None,
    }

    result = answer_question(
        query="Unsupported question",
        pipeline=sample_pipeline,
    )

    assert result["abstained"] is True
    assert result["retrieved_results"] == []
    assert result["retrieval_metadata"]["final_evidence_count"] == 0

    mock_generate.assert_called_once()
