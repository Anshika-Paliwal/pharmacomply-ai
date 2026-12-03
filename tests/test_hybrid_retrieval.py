
import pytest

from src.retrieval.hybrid_retrieval import (
    reciprocal_rank_fusion,
    get_citation_weight,
)


@pytest.fixture
def sample_dense_results():
    return [
        {
            "rank": 1,
            "similarity_score": 0.90,
            "chunk_id": "chunk_a",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": "Dense result A",
            "page_numbers": [1],
            "metadata": {},
        },
        {
            "rank": 2,
            "similarity_score": 0.80,
            "chunk_id": "chunk_b",
            "document_name": "ICH Q10",
            "record_type": "text_chunk",
            "text": "Dense result B",
            "page_numbers": [2],
            "metadata": {},
        },
    ]


@pytest.fixture
def sample_bm25_results():
    return [
        {
            "rank": 1,
            "bm25_score": 15.5,
            "chunk_id": "chunk_b",
            "document_name": "ICH Q10",
            "record_type": "text_chunk",
            "text": "BM25 result B",
            "page_numbers": [2],
            "metadata": {},
        },
        {
            "rank": 2,
            "bm25_score": 12.5,
            "chunk_id": "chunk_c",
            "document_name": "FDA Guidance",
            "record_type": "text_chunk",
            "text": "BM25 result C",
            "page_numbers": [3],
            "metadata": {},
        },
    ]


@pytest.fixture
def sample_citation_results():
    return [
        {
            "rank": 1,
            "match_score": 2,
            "match_type": "exact_match",
            "citation": "21 CFR 211.84(c)(2)",
            "chunk_id": "chunk_c",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": "Exact citation result C",
            "page_numbers": [3],
            "metadata": {},
        },
        {
            "rank": 2,
            "match_score": 0,
            "match_type": "section_only",
            "citation": "21 CFR 211.84(c)(2)",
            "chunk_id": "chunk_d",
            "document_name": "21 CFR Part 211",
            "record_type": "text_chunk",
            "text": "Section-only result D",
            "page_numbers": [4],
            "metadata": {},
        },
    ]


# --------------------------------------------------
# 1. CITATION WEIGHTS
# --------------------------------------------------

def test_exact_citation_has_highest_weight():

    assert get_citation_weight("exact_match") > (
        get_citation_weight("section_match")
    )

    assert get_citation_weight("section_match") > (
        get_citation_weight("section_only")
    )


def test_unknown_citation_type_has_zero_weight():

    assert get_citation_weight("unknown") == 0.0


# --------------------------------------------------
# 2. RRF RANKING
# --------------------------------------------------

def test_rrf_returns_results_in_descending_score_order(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
    )

    scores = [result["rrf_score"] for result in results]

    assert scores == sorted(scores, reverse=True)


def test_multiple_retrieval_sources_are_combined(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=10,
    )

    chunk_b = next(
        result for result in results
        if result["chunk_id"] == "chunk_b"
    )

    assert set(chunk_b["retrieval_sources"]) == {
        "dense",
        "bm25",
    }

    assert chunk_b["source_ranks"]["dense"] == 2
    assert chunk_b["source_ranks"]["bm25"] == 1


def test_duplicate_chunks_are_merged(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=10,
    )

    chunk_ids = [result["chunk_id"] for result in results]

    assert len(chunk_ids) == len(set(chunk_ids))


# --------------------------------------------------
# 3. CITATION PRIORITY
# --------------------------------------------------

def test_exact_citation_match_is_preserved(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=10,
    )

    chunk_c = next(
        result for result in results
        if result["chunk_id"] == "chunk_c"
    )

    assert chunk_c["citation_match_type"] == "exact_match"


def test_exact_citation_match_receives_more_weight(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=10,
    )

    chunk_c = next(
        result for result in results
        if result["chunk_id"] == "chunk_c"
    )

    chunk_d = next(
        result for result in results
        if result["chunk_id"] == "chunk_d"
    )

    assert chunk_c["rrf_score"] > chunk_d["rrf_score"]


# --------------------------------------------------
# 4. RESULT LIMITS
# --------------------------------------------------

def test_top_k_limits_results(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=2,
    )

    assert len(results) == 2


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_returns_empty(top_k):

    results = reciprocal_rank_fusion(
        [],
        [],
        [],
        top_k=top_k,
    )

    assert results == []


def test_empty_retrieval_results_return_empty():

    results = reciprocal_rank_fusion(
        [],
        [],
        [],
        top_k=5,
    )

    assert results == []


# --------------------------------------------------
# 5. SOURCE INFORMATION
# --------------------------------------------------

def test_source_scores_are_preserved(
    sample_dense_results,
    sample_bm25_results,
    sample_citation_results,
):

    results = reciprocal_rank_fusion(
        sample_dense_results,
        sample_bm25_results,
        sample_citation_results,
        top_k=10,
    )

    chunk_a = next(
        result for result in results
        if result["chunk_id"] == "chunk_a"
    )

    assert chunk_a["source_scores"]["dense"] == 0.90

    assert chunk_a["document_name"] == "21 CFR Part 211"

    assert chunk_a["page_numbers"] == [1]
