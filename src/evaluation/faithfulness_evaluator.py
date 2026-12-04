
import json
import re

from src.generation.llm_client import (
    OllamaClient,
    create_llm_client,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

VALID_VERDICTS = {
    "SUPPORTED",
    "NOT_SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT_EVIDENCE",
}

# Maximum number of claims evaluated in one LLM request.
MAX_CLAIMS_PER_BATCH = 5


# ---------------------------------------------------------
# 1. EXTRACT FACTUAL CLAIMS
# ---------------------------------------------------------

def extract_claims(answer):
    """
    Split an answer into individual factual statements.

    This is a lightweight sentence splitter, not a full NLP
    claim extraction model.
    """

    if not answer or not answer.strip():
        return []

    lines = answer.splitlines()
    content_lines = []

    ignored_headings = {
        "answer:",
        "regulatory requirement:",
        "plain-language explanation:",
        "sources:",
    }

    for line in lines:
        cleaned = line.strip()

        if not cleaned:
            continue

        if cleaned.lower() in ignored_headings:
            continue

        if cleaned.startswith("#"):
            continue

        if re.match(r"^\[S\d+\]\s*[-:]", cleaned):
            continue

        cleaned = re.sub(r"^[-*•]\s*", "", cleaned)
        cleaned = re.sub(r"^\d+[.)]\s*", "", cleaned)

        if cleaned:
            content_lines.append(cleaned)

    text = " ".join(content_lines)

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text
    )

    claims = []

    for sentence in sentences:
        sentence = sentence.strip()

        without_citations = re.sub(
            r"\[S\d+\]",
            "",
            sentence
        ).strip()

        if len(without_citations) < 15:
            continue

        claims.append(sentence)

    return claims


# ---------------------------------------------------------
# 2. BUILD EVIDENCE FOR A CLAIM
# ---------------------------------------------------------

def build_evidence(claim, retrieved_results):
    """
    Select evidence associated with citations in a claim.

    If the claim has no citation labels, use all retrieved
    passages. This allows us to assess uncited claims too.
    """

    cited_labels = re.findall(r"\[S(\d+)\]", claim)

    if cited_labels:
        selected_indices = {
            int(label) - 1
            for label in cited_labels
            if label.isdigit()
        }

        selected_results = [
            result
            for index, result in enumerate(retrieved_results)
            if index in selected_indices
        ]
    else:
        selected_results = retrieved_results

    evidence = []

    for result in selected_results:
        text = result.get("text", "")

        if not text:
            continue

        evidence.append({
            "document_name": result.get(
                "document_name",
                "Unknown document"
            ),
            "chunk_id": result.get(
                "chunk_id",
                "Unknown chunk"
            ),
            "page_numbers": result.get(
                "page_numbers",
                []
            ),
            "text": text,
        })

    return evidence


# ---------------------------------------------------------
# 3. BUILD A SINGLE-CLAIM VERIFICATION PROMPT
# ---------------------------------------------------------

def build_verification_prompt(claim, evidence):
    evidence_text = []

    for index, item in enumerate(evidence, start=1):
        evidence_text.append(
            f"""
[EVIDENCE {index}]
Document: {item["document_name"]}
Chunk ID: {item["chunk_id"]}
Pages: {item["page_numbers"]}
Text:
{item["text"]}
"""
        )

    formatted_evidence = "\n".join(evidence_text)

    return f"""
You are a strict evidence verification evaluator
for pharmaceutical regulatory documents.

Your task is to determine whether ONE factual claim
is supported by the supplied evidence.

CLAIM:
{claim}

EVIDENCE:
{formatted_evidence}

RULES:
1. Use only the supplied evidence.
2. Do not use outside knowledge.
3. Do not assume missing regulatory requirements.
4. Preserve regulatory meaning and conditions.
5. A claim is SUPPORTED only when the evidence
   sufficiently supports its factual meaning.
6. A claim is NOT_SUPPORTED when the evidence does
   not establish the claim.
7. A claim is CONTRADICTED when the evidence directly
   conflicts with the claim.
8. Use INSUFFICIENT_EVIDENCE when the evidence is
   missing, irrelevant, or too incomplete to judge.

Return ONLY valid JSON in this exact structure:

{{
    "verdict": "SUPPORTED",
    "reason": "Brief explanation based on the evidence."
}}

The verdict must be exactly one of:
SUPPORTED, NOT_SUPPORTED, CONTRADICTED,
INSUFFICIENT_EVIDENCE.
"""


# ---------------------------------------------------------
# 4. BUILD A BATCH VERIFICATION PROMPT
# ---------------------------------------------------------

def build_batch_verification_prompt(batch):
    """
    Build one prompt containing multiple claims and their
    corresponding evidence.
    """

    claim_sections = []

    for item in batch:
        evidence_sections = []

        for index, evidence in enumerate(
            item["evidence"],
            start=1
        ):
            evidence_sections.append(
                f"""
[EVIDENCE {index}]
Document: {evidence["document_name"]}
Chunk ID: {evidence["chunk_id"]}
Pages: {evidence["page_numbers"]}
Text:
{evidence["text"]}
"""
            )

        formatted_evidence = "\n".join(evidence_sections)

        claim_sections.append(
            f"""
==================================================
CLAIM INDEX: {item["claim_index"]}
==================================================

CLAIM:
{item["claim"]}

EVIDENCE:
{formatted_evidence}
"""
        )

    formatted_claims = "\n".join(claim_sections)

    return f"""
You are a strict evidence verification evaluator
for pharmaceutical regulatory documents.

Evaluate every factual claim independently using
only the evidence supplied for that claim.

CLAIMS AND EVIDENCE:
{formatted_claims}

RULES:
1. Evaluate every claim separately.
2. Use only the evidence supplied for that claim.
3. Never use outside knowledge.
4. Do not assume missing regulatory requirements.
5. Preserve regulatory meaning and conditions.
6. SUPPORTED means the evidence sufficiently
   supports the factual meaning of the claim.
7. NOT_SUPPORTED means the evidence does not
   establish the claim.
8. CONTRADICTED means the evidence directly
   conflicts with the claim.
9. INSUFFICIENT_EVIDENCE means the evidence is
   missing, irrelevant, or too incomplete to judge.
10. Do not combine claims or reuse evidence from
    another claim.
11. Return exactly one result for every claim index.
12. Do not omit any claim.

Return ONLY valid JSON in this structure:

{{
    "results": [
        {{
            "claim_index": 1,
            "verdict": "SUPPORTED",
            "reason": "Brief explanation based on the evidence."
        }}
    ]
}}

The verdict must be exactly one of:
SUPPORTED, NOT_SUPPORTED, CONTRADICTED,
INSUFFICIENT_EVIDENCE.

The claim_index must match the index supplied above.
"""


# ---------------------------------------------------------
# 5. PROVIDER-INDEPENDENT SINGLE-CLAIM VERIFIER
# ---------------------------------------------------------

def llm_claim_verifier(claim, evidence, client):
    """
    Verify one claim using the configured LLM provider.

    Supports both Ollama and Groq through the shared
    LLM client interface.
    """

    if not evidence:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "reason": "No usable evidence was provided.",
        }

    prompt = build_verification_prompt(claim, evidence)

    generation_result = client.generate(
        prompt,
        response_format={"type": "json_object"},
    )

    raw_output = generation_result.get("answer", "")

    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned invalid JSON: {raw_output}"
        ) from exc

    verdict = str(
        result.get("verdict", "")
    ).strip().upper()

    if verdict not in VALID_VERDICTS:
        raise ValueError(
            f"Invalid faithfulness verdict: {verdict}"
        )

    return {
        "verdict": verdict,
        "reason": str(result.get("reason", "")).strip(),
    }


# ---------------------------------------------------------
# 6. PROVIDER-INDEPENDENT BATCH VERIFIER
# ---------------------------------------------------------

def llm_batch_claim_verifier(batch, client):
    """
    Verify multiple claims using one LLM request.

    Returns a dictionary keyed by claim_index.
    """

    if not batch:
        return {}

    prompt = build_batch_verification_prompt(batch)

    generation_result = client.generate(
        prompt,
        response_format={"type": "json_object"},
    )

    raw_output = generation_result.get("answer", "")

    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned invalid batch JSON: {raw_output}"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            "Batch verifier returned an invalid response structure."
        )

    results = result.get("results")

    if not isinstance(results, list):
        raise ValueError(
            "Batch verifier response must contain a results list."
        )

    batch_results = {}

    valid_indices = {
        item["claim_index"]
        for item in batch
    }

    for item in results:
        if not isinstance(item, dict):
            continue

        try:
            claim_index = int(item.get("claim_index"))
        except (TypeError, ValueError):
            continue

        if claim_index not in valid_indices:
            continue

        if claim_index in batch_results:
            continue

        verdict = str(
            item.get("verdict", "")
        ).strip().upper()

        if verdict not in VALID_VERDICTS:
            continue

        batch_results[claim_index] = {
            "verdict": verdict,
            "reason": str(
                item.get("reason", "")
            ).strip(),
        }

    return batch_results


def ollama_claim_verifier(claim, evidence):
    """
    Backward-compatible Ollama-only verifier.
    """

    return llm_claim_verifier(
        claim=claim,
        evidence=evidence,
        client=OllamaClient(),
    )


# ---------------------------------------------------------
# 7. BUILD A STANDARD CLAIM RESULT
# ---------------------------------------------------------

def _build_claim_result(
    claim,
    evidence,
    verdict,
    reason,
):
    return {
        "claim": claim,
        "verdict": verdict,
        "reason": reason,
        "evidence_count": len(evidence),
        "evidence_chunk_ids": [
            item["chunk_id"]
            for item in evidence
        ],
    }


# ---------------------------------------------------------
# 8. EVALUATE ANSWER FAITHFULNESS
# ---------------------------------------------------------

def evaluate_faithfulness(
    answer,
    retrieved_results,
    verifier=None,
    client=None,
):
    """
    Evaluate factual claims against retrieved evidence.

    When a custom verifier is provided, retain the original
    one-claim-at-a-time behavior.

    Otherwise, evaluate claims in batches using the
    configured LLM provider.
    """

    if not answer or not answer.strip():
        return {
            "status": "not_evaluated",
            "reason": "Answer is empty.",
            "claims": [],
            "faithfulness_score": None,
        }

    claims = extract_claims(answer)

    if not claims:
        return {
            "status": "not_evaluated",
            "reason": "No factual claims could be extracted.",
            "claims": [],
            "faithfulness_score": None,
        }

    retrieved_results = retrieved_results or []

    claim_results = []

    # -----------------------------------------------------
    # CUSTOM VERIFIER: PRESERVE EXISTING TEST/CALLER BEHAVIOR
    # -----------------------------------------------------

    if verifier is not None:

        for claim in claims:
            evidence = build_evidence(
                claim,
                retrieved_results,
            )

            try:
                verification = verifier(claim, evidence)

                verdict = str(
                    verification.get("verdict", "")
                ).strip().upper()

                if verdict not in VALID_VERDICTS:
                    raise ValueError(
                        f"Invalid verdict: {verdict}"
                    )

                claim_results.append(
                    _build_claim_result(
                        claim=claim,
                        evidence=evidence,
                        verdict=verdict,
                        reason=verification.get("reason", ""),
                    )
                )

            except Exception as exc:
                claim_results.append(
                    _build_claim_result(
                        claim=claim,
                        evidence=evidence,
                        verdict="EVALUATION_ERROR",
                        reason=str(exc),
                    )
                )

    # -----------------------------------------------------
    # DEFAULT LLM VERIFIER: BATCH PROCESSING
    # -----------------------------------------------------

    else:

        if client is None:
            client = create_llm_client()

        prepared_claims = []

        for claim_index, claim in enumerate(claims, start=1):
            evidence = build_evidence(
                claim,
                retrieved_results,
            )

            # No API request is needed when there is no evidence.
            if not evidence:
                claim_results.append(
                    _build_claim_result(
                        claim=claim,
                        evidence=evidence,
                        verdict="INSUFFICIENT_EVIDENCE",
                        reason="No usable evidence was provided.",
                    )
                )
                continue

            prepared_claims.append({
                "claim_index": claim_index,
                "claim": claim,
                "evidence": evidence,
            })

        # Split claims into manageable batches.
        for start in range(
            0,
            len(prepared_claims),
            MAX_CLAIMS_PER_BATCH,
        ):
            batch = prepared_claims[
                start:start + MAX_CLAIMS_PER_BATCH
            ]

            try:
                batch_results = llm_batch_claim_verifier(
                    batch=batch,
                    client=client,
                )

                for item in batch:
                    claim_index = item["claim_index"]

                    verification = batch_results.get(
                        claim_index
                    )

                    if verification is None:
                        claim_results.append(
                            _build_claim_result(
                                claim=item["claim"],
                                evidence=item["evidence"],
                                verdict="EVALUATION_ERROR",
                                reason=(
                                    "Batch response did not contain "
                                    "a valid result for this claim."
                                ),
                            )
                        )
                        continue

                    claim_results.append(
                        _build_claim_result(
                            claim=item["claim"],
                            evidence=item["evidence"],
                            verdict=verification["verdict"],
                            reason=verification["reason"],
                        )
                    )

            except Exception as exc:
                # A failed batch marks its claims as errors.
                # We do not fall back to individual API calls,
                # as that could trigger further rate-limit errors.
                for item in batch:
                    claim_results.append(
                        _build_claim_result(
                            claim=item["claim"],
                            evidence=item["evidence"],
                            verdict="EVALUATION_ERROR",
                            reason=str(exc),
                        )
                    )

    # Restore the original answer order.
    claim_order = {
        claim: index
        for index, claim in enumerate(claims)
    }

    claim_results.sort(
        key=lambda item: claim_order[item["claim"]]
    )

    # -----------------------------------------------------
    # CALCULATE METRICS
    # -----------------------------------------------------

    supported = sum(
        item["verdict"] == "SUPPORTED"
        for item in claim_results
    )

    not_supported = sum(
        item["verdict"] == "NOT_SUPPORTED"
        for item in claim_results
    )

    contradicted = sum(
        item["verdict"] == "CONTRADICTED"
        for item in claim_results
    )

    insufficient = sum(
        item["verdict"] == "INSUFFICIENT_EVIDENCE"
        for item in claim_results
    )

    errors = sum(
        item["verdict"] == "EVALUATION_ERROR"
        for item in claim_results
    )

    evaluated_count = (
        supported + not_supported + contradicted
    )

    faithfulness_score = (
        supported / evaluated_count
        if evaluated_count > 0
        else None
    )

    return {
        "status": (
            "completed"
            if errors == 0
            else "completed_with_errors"
        ),
        "total_claims": len(claim_results),
        "supported_claims": supported,
        "unsupported_claims": not_supported,
        "contradicted_claims": contradicted,
        "insufficient_evidence_claims": insufficient,
        "evaluation_errors": errors,
        "evaluated_claims": evaluated_count,
        "faithfulness_score": faithfulness_score,
        "claims": claim_results,
    }
