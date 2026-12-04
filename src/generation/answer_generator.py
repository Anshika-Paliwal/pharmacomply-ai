
import re

from src.generation.llm_client import create_llm_client
from src.generation.prompt_builder import build_prompt


ABSTENTION_MESSAGE = (
    "I cannot provide a reliable answer because the retrieved "
    "documents do not contain sufficient supporting evidence. "
    "Please consult the relevant regulatory source or provide "
    "additional documentation."
)


def extract_citations(answer):
    """
    Extract unique source labels such as [S1], [S2]
    in appearance order.
    """

    matches = re.findall(r"\[S(\d+)\]", answer)

    citations = []

    for number in matches:
        label = f"S{number}"

        if label not in citations:
            citations.append(label)

    return citations


def build_source_map(results):
    """
    Build the source mapping using the same ordering
    as prompt_builder.
    """

    sources = {}

    for index, result in enumerate(results, start=1):
        source_id = f"S{index}"
        metadata = result.get("metadata", {})

        sources[source_id] = {
            "document_name": result.get(
                "document_name",
                "Unknown document",
            ),
            "page_numbers": result.get("page_numbers", []),
            "headings": metadata.get(
                "headings",
                metadata.get("section_headings", []),
            ),
            "chunk_id": result.get("chunk_id"),
            "citation_match_type": result.get(
                "citation_match_type",
                "not_applicable",
            ),
        }

    return sources


def validate_citations(answer, source_map):
    """
    Check whether generated citation labels refer
    to retrieved sources.

    This validates citation references, not factual faithfulness.
    """

    citations = extract_citations(answer)

    valid_citations = [
        citation
        for citation in citations
        if citation in source_map
    ]

    invalid_citations = [
        citation
        for citation in citations
        if citation not in source_map
    ]

    if invalid_citations:
        status = "invalid_citations"

    elif not citations:
        status = "missing_citations"

    else:
        status = "valid"

    return {
        "status": status,
        "citations_found": citations,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
    }


def build_citation_recovery_prompt(
    original_prompt,
    previous_answer,
    source_map,
):
    """
    Build a second-attempt prompt when citations are
    missing or refer to unavailable source labels.
    """

    available_sources = ", ".join(source_map.keys())

    return f"""
{original_prompt}

=========================================================
CITATION CORRECTION - SECOND ATTEMPT
=========================================================

Your previous answer did not satisfy the citation requirements.

PREVIOUS ANSWER:
{previous_answer}

AVAILABLE SOURCE LABELS:
{available_sources}

Rewrite the answer using the retrieved evidence.

Requirements:

1. Every important factual claim must have a citation
   immediately after the sentence that it supports.

2. Use only the available source labels listed above.

3. Never invent a source label.

4. Only cite a source when its evidence supports
   the associated claim.

5. If the evidence does not support a claim,
   remove that claim or explicitly communicate
   that the evidence is insufficient.

6. Include the required output sections:
   Answer, Regulatory requirement,
   Plain-language explanation, and Sources.

7. Do not merely append citations to the previous answer.
   Reconsider the evidence and rewrite the answer.

Return only the corrected answer.
""".strip()


def _get_generation_metadata(generation_result):
    """
    Extract the generation metadata exposed by OllamaClient.
    """

    return {
        "model": generation_result.get("model"),
        "total_duration": generation_result.get(
            "total_duration"
        ),
        "prompt_eval_count": generation_result.get(
            "prompt_eval_count"
        ),
        "eval_count": generation_result.get(
            "eval_count"
        ),
    }


def generate_answer(query, retrieved_results, client=None):
    """
    Generate an evidence-grounded answer.

    If citation validation detects missing or invalid
    source labels, retry generation once.

    Note:
    Citation validation checks source references only.
    It does not establish factual support or faithfulness.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(retrieved_results, list):
        raise ValueError("Retrieved results must be a list.")

    # -------------------------------------------------
    # 1. ABSTAIN WHEN NO EVIDENCE IS AVAILABLE
    # -------------------------------------------------

    if not retrieved_results:
        return {
            "answer": ABSTENTION_MESSAGE,
            "initial_answer": None,
            "abstained": True,
            "abstention_reason": "no_retrieved_evidence",
            "sources": {},
            "citation_validation": {
                "status": "not_applicable",
                "citations_found": [],
                "valid_citations": [],
                "invalid_citations": [],
            },
            "citation_recovery": {
                "retry_attempted": False,
                "retry_succeeded": False,
                "attempts": 0,
            },
            "generation_metadata": None,
        }

    # -------------------------------------------------
    # 2. BUILD SOURCE MAP AND PROMPT
    # -------------------------------------------------

    source_map = build_source_map(retrieved_results)

    prompt = build_prompt(
        query=query,
        results=retrieved_results,
    )

    if client is None:
        client = create_llm_client()

    # -------------------------------------------------
    # 3. FIRST GENERATION ATTEMPT
    # -------------------------------------------------

    first_generation = client.generate(prompt)

    initial_answer = first_generation["answer"]

    initial_validation = validate_citations(
        answer=initial_answer,
        source_map=source_map,
    )

    final_generation = first_generation
    final_answer = initial_answer
    final_validation = initial_validation

    retry_attempted = False

    # -------------------------------------------------
    # 4. RETRY IF CITATIONS ARE MISSING OR INVALID
    # -------------------------------------------------

    if initial_validation["status"] != "valid":

        retry_attempted = True

        retry_prompt = build_citation_recovery_prompt(
            original_prompt=prompt,
            previous_answer=initial_answer,
            source_map=source_map,
        )

        retry_generation = client.generate(retry_prompt)

        retry_answer = retry_generation["answer"]

        retry_validation = validate_citations(
            answer=retry_answer,
            source_map=source_map,
        )

        final_generation = retry_generation
        final_answer = retry_answer
        final_validation = retry_validation

    # -------------------------------------------------
    # 5. RETURN STRUCTURED RESPONSE
    # -------------------------------------------------

    return {
        "answer": final_answer,
        "initial_answer": initial_answer,
        "abstained": False,
        "abstention_reason": None,
        "sources": source_map,
        "citation_validation": final_validation,
        "citation_recovery": {
            "retry_attempted": retry_attempted,
            "retry_succeeded": (
                retry_attempted
                and final_validation["status"] == "valid"
            ),
            "attempts": 2 if retry_attempted else 1,
            "initial_validation": initial_validation,
        },
        "generation_metadata": _get_generation_metadata(
            final_generation
        ),
    }
