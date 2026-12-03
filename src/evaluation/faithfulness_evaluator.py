
import json
import re
import requests


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:latest"

VALID_VERDICTS = {
    "SUPPORTED",
    "NOT_SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT_EVIDENCE",
}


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

        # Ignore standalone Markdown headings.
        if cleaned.startswith("#"):
            continue

        # Ignore source-list entries.
        if re.match(r"^\[S\d+\]\s*[-:]", cleaned):
            continue

        # Remove common bullet and numbering prefixes.
        cleaned = re.sub(r"^[-*•]\s*", "", cleaned)
        cleaned = re.sub(r"^\d+[.)]\s*", "", cleaned)

        if cleaned:
            content_lines.append(cleaned)

    text = " ".join(content_lines)

    # Split at sentence boundaries without splitting decimal
    # regulatory references such as 211.84(c)(2).
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text
    )

    claims = []

    for sentence in sentences:
        sentence = sentence.strip()

        # Remove sentences that contain only citation labels.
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
# 3. BUILD THE VERIFICATION PROMPT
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
# 4. LOCAL OLLAMA CLAIM VERIFIER
# ---------------------------------------------------------

def ollama_claim_verifier(claim, evidence):
    """
    Verify one claim using the local Ollama model.

    This function is deliberately separate so tests can
    replace it with a mock verifier.
    """

    if not evidence:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "reason": "No usable evidence was provided.",
        }

    prompt = build_verification_prompt(claim, evidence)

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
            },
        },
        timeout=180,
    )

    response.raise_for_status()

    response_data = response.json()
    raw_output = response_data.get("response", "")

    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Ollama returned invalid JSON: {raw_output}"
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
# 5. EVALUATE ANSWER FAITHFULNESS
# ---------------------------------------------------------

def evaluate_faithfulness(
    answer,
    retrieved_results,
    verifier=None,
):
    """
    Evaluate factual claims against retrieved evidence.

    verifier:
        Optional callable accepting (claim, evidence).

    If no verifier is supplied, the local Ollama verifier
    is used.
    """

    if not answer or not answer.strip():
        return {
            "status": "not_evaluated",
            "reason": "Answer is empty.",
            "claims": [],
            "faithfulness_score": None,
        }

    if verifier is None:
        verifier = ollama_claim_verifier

    claims = extract_claims(answer)

    if not claims:
        return {
            "status": "not_evaluated",
            "reason": "No factual claims could be extracted.",
            "claims": [],
            "faithfulness_score": None,
        }

    claim_results = []

    for claim in claims:
        evidence = build_evidence(
            claim,
            retrieved_results or [],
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

            claim_results.append({
                "claim": claim,
                "verdict": verdict,
                "reason": verification.get("reason", ""),
                "evidence_count": len(evidence),
                "evidence_chunk_ids": [
                    item["chunk_id"]
                    for item in evidence
                ],
            })

        except Exception as exc:
            claim_results.append({
                "claim": claim,
                "verdict": "EVALUATION_ERROR",
                "reason": str(exc),
                "evidence_count": len(evidence),
                "evidence_chunk_ids": [
                    item["chunk_id"]
                    for item in evidence
                ],
            })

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
