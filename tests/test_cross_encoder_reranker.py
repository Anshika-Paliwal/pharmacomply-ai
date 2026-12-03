
import pytest

from src.retrieval.cross_encoder_reranker import rerank


# ---------------------------------------------------------
# MOCK CROSS-ENCODER
# ---------------------------------------------------------

class MockCrossEncoder:

    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def predict(self, pairs, show_progress_bar=False):

        self.received_pairs = pairs

        return self.scores


# ---------------------------------------------------------
# SAMPLE RESULTS
# ---------------------------------------------------------

@pytest.fixture
def sample_results():

    return [
        {
            "chunk_id": "chunk_a",
            "text": "Unrelated medical gas requirements.",
            "rank": 1,
            "citation_match_type": None,
        },
        {
            "chunk_id": "chunk_b",
            "text": "Exact requirements for opening and resealing containers.",
            "rank": 2,
            "citation_match_type": "exact_match",
        },
        {
            "chunk_id": "chunk_c",
            "text": "Related section requirements.",
            "rank": 3,
            "citation_match_type": "section_only",
        },
    ]


# ---------------------------------------------------------
# 1. BASIC RERANKING
# ---------------------------------------------------------

def test_results_are_sorted_by_cross_encoder_score(sample_results):

    model = MockCrossEncoder([1.0, 3.0, 2.0])

    results = rerank(
        query="What are the requirements?",
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert [
        result["chunk_id"] for result in results
    ] == [
        "chunk_b",
        "chunk_c",
        "chunk_a",
    ]


def test_cross_encoder_scores_are_preserved(sample_results):

    model = MockCrossEncoder([1.5, 2.5, 0.5])

    results = rerank(
        query="What are the requirements?",
        results=sample_results,
        model=model,
        top_k=3,
    )

    scores = {
        result["chunk_id"]: result["cross_encoder_score"]
        for result in results
    }

    assert scores["chunk_a"] == 1.5
    assert scores["chunk_b"] == 2.5
    assert scores["chunk_c"] == 0.5


# ---------------------------------------------------------
# 2. CITATION PRESERVATION
# ---------------------------------------------------------

def test_exact_citation_match_is_protected(sample_results):

    model = MockCrossEncoder([5.0, 1.0, 3.0])

    results = rerank(
        query=(
            "What does 21 CFR 211.84(c)(2) "
            "require when opening containers?"
        ),
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert results[0]["chunk_id"] == "chunk_b"

    assert results[0]["citation_match_type"] == "exact_match"


def test_section_only_match_is_not_protected(sample_results):

    model = MockCrossEncoder([5.0, 3.0, 1.0])

    results = rerank(
        query=(
            "What does 21 CFR 211.84(c)(2) "
            "require when opening containers?"
        ),
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert results[0]["chunk_id"] == "chunk_b"

    assert results[1]["chunk_id"] == "chunk_a"

    assert results[2]["chunk_id"] == "chunk_c"


def test_multiple_exact_matches_are_sorted_by_score():

    results_input = [
        {
            "chunk_id": "exact_a",
            "text": "First exact citation passage.",
            "citation_match_type": "exact_match",
        },
        {
            "chunk_id": "exact_b",
            "text": "Second exact citation passage.",
            "citation_match_type": "exact_match",
        },
        {
            "chunk_id": "other",
            "text": "Unrelated passage.",
            "citation_match_type": None,
        },
    ]

    model = MockCrossEncoder([2.0, 4.0, 10.0])

    results = rerank(
        query="What does 21 CFR 211.84(c)(2) require?",
        results=results_input,
        model=model,
        top_k=3,
    )

    assert [
        result["chunk_id"] for result in results
    ] == [
        "exact_b",
        "exact_a",
        "other",
    ]


# ---------------------------------------------------------
# 3. RESULT LIMITS AND EMPTY INPUT
# ---------------------------------------------------------

def test_top_k_limits_results(sample_results):

    model = MockCrossEncoder([1.0, 2.0, 3.0])

    results = rerank(
        query="What are the requirements?",
        results=sample_results,
        model=model,
        top_k=2,
    )

    assert len(results) == 2


@pytest.mark.parametrize(
    "query, results, top_k",
    [
        ("", [], 5),
        ("   ", [], 5),
        ("valid question", [], 5),
        ("valid question", [{"text": "sample"}], 0),
        ("valid question", [{"text": "sample"}], -1),
    ],
)
def test_invalid_or_empty_input_returns_empty(
    query,
    results,
    top_k,
):

    model = MockCrossEncoder([])

    output = rerank(
        query=query,
        results=results,
        model=model,
        top_k=top_k,
    )

    assert output == []


# ---------------------------------------------------------
# 4. RESULT METADATA
# ---------------------------------------------------------

def test_rerank_positions_are_assigned(sample_results):

    model = MockCrossEncoder([1.0, 3.0, 2.0])

    results = rerank(
        query="What are the requirements?",
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert [
        result["rerank_position"] for result in results
    ] == [1, 2, 3]


def test_original_results_are_not_modified(sample_results):

    original_ranks = [
        result["rank"] for result in sample_results
    ]

    model = MockCrossEncoder([1.0, 3.0, 2.0])

    rerank(
        query="What are the requirements?",
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert [
        result["rank"] for result in sample_results
    ] == original_ranks


def test_model_receives_query_document_pairs(sample_results):

    model = MockCrossEncoder([1.0, 2.0, 3.0])

    query = "What are the requirements?"

    rerank(
        query=query,
        results=sample_results,
        model=model,
        top_k=3,
    )

    assert model.received_pairs == [
        (query, result["text"])
        for result in sample_results
    ]
