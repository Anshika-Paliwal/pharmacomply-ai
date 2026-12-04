
# 💊 PharmaComply AI

An evidence-grounded pharmaceutical regulatory assistant built using Retrieval-Augmented Generation (RAG).

PharmaComply AI helps users explore pharmaceutical regulatory requirements by retrieving relevant evidence from public regulatory documents and generating answers with source citations.

The project combines hybrid information retrieval, semantic reranking, citation validation, and optional LLM-as-judge faithfulness evaluation to improve the reliability and traceability of generated answers.

---

## Overview

PharmaComply AI currently supports questions based on three regulatory references:

- **21 CFR Part 211** — Current Good Manufacturing Practice for Finished Pharmaceuticals.
- **FDA Data Integrity Guidance** — Data Integrity and Compliance With Drug CGMP: Questions and Answers.
- **ICH Q10** — Pharmaceutical Quality System.

The application provides:

- Evidence-grounded answers using retrieved regulatory passages.
- Hybrid retrieval combining semantic and keyword search.
- Citation-aware retrieval and source reference validation.
- Cross-encoder reranking of retrieved evidence.
- Optional claim-level faithfulness evaluation.
- Source metadata, including document references and page provenance.
- A Streamlit interface for interactive question answering.

---

## Architecture

The application follows a modular RAG architecture.

### Knowledge Base Construction

1. **Document ingestion:** Docling extracts structured content from regulatory PDF documents.
2. **Preprocessing:** Extracted documents are cleaned and converted into structure-aware chunks using Docling HybridChunker.
3. **Retrieval records:** Text chunks and structured table rows are normalized into retrieval records while preserving document metadata and page provenance.
4. **Embedding preparation:** Duplicate table chunks and document-index records are filtered. Oversized records are split to fit the embedding model's sequence limit.
5. **Embedding generation:** Sentence Transformers generates normalized 384-dimensional embeddings.
6. **Vector indexing:** FAISS builds an exact inner-product index for semantic similarity search.

### Question Answering Pipeline

1. **Query processing:** The user submits a pharmaceutical regulatory question.
2. **Dense retrieval:** FAISS retrieves semantically relevant passages.
3. **Keyword retrieval:** BM25 retrieves passages using lexical matching.
4. **Citation-aware retrieval:** Regulatory references receive additional retrieval consideration.
5. **Hybrid fusion:** Weighted Reciprocal Rank Fusion combines retrieval rankings.
6. **Reranking:** A CrossEncoder reranks candidate passages based on query relevance.
7. **Answer generation:** Llama 3.2 generates an answer using the retrieved regulatory evidence.
8. **Citation validation:** Generated source references are checked against the available retrieved sources.
9. **Faithfulness evaluation:** An optional LLM-as-judge evaluator assesses individual factual claims against retrieved evidence.

### Architecture Diagram

```mermaid
flowchart TD
    A[Regulatory PDF Documents] --> B[Docling Ingestion]
    B --> C[Document Chunking]
    C --> D[Retrieval Record Preparation]
    D --> E[Embedding Generation]
    E --> F[FAISS Vector Index]

    U[User Question] --> G[Dense Retrieval]
    U --> H[BM25 Retrieval]

    F --> G
    G --> I[Hybrid Retrieval]
    H --> I

    I --> J[Weighted RRF]
    J --> K[CrossEncoder Reranking]
    K --> L[Retrieved Evidence]
    L --> M[Llama 3.2 via Ollama]
    M --> N[Generated Answer]
    N --> O[Citation Validation]
    N --> P[Optional Faithfulness Evaluation]

    O --> Q[Streamlit Interface]
    P --> Q
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Document Ingestion | Docling |
| Document Chunking | Docling HybridChunker |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding Dimension | 384 |
| Vector Database / Index | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Weighted Reciprocal Rank Fusion |
| Reranking | CrossEncoder |
| Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Language Model | Llama 3.2 |
| Local LLM Runtime | Ollama |
| Application Interface | Streamlit |
| Testing | pytest |

---

## Retrieval Evaluation

The retrieval pipeline was evaluated using a manually labelled dataset of 18 pharmaceutical regulatory questions.

Three retrieval strategies were compared:

- Dense retrieval
- BM25 keyword retrieval
- Hybrid retrieval

### Benchmark Results

| Metric | Dense | BM25 | Hybrid |
|---|---:|---:|---:|
| MRR | 0.6250 | 0.7222 | **0.7639** |
| Recall@1 | 0.3889 | 0.4722 | **0.5000** |
| Recall@3 | 0.6111 | 0.6667 | **0.6944** |
| Recall@5 | 0.7222 | **0.8056** | **0.8056** |
| Hit Rate@5 | 0.8333 | **0.8889** | **0.8889** |

### Observations

Hybrid retrieval achieved the highest Mean Reciprocal Rank (MRR) and Recall@1 among the evaluated strategies.

This indicates improved ranking quality in the initial evaluation, particularly in placing relevant regulatory evidence closer to the top of the retrieved results.

BM25 and hybrid retrieval achieved the same Recall@5 and Hit Rate@5.

**Evaluation note:** These results are based on 18 manually labelled questions. They represent an initial retrieval benchmark and should not be interpreted as proof of production-level retrieval performance.

Evaluation data and results are available in:

```text
data/
└── evaluation/
    ├── retrieval_eval_dataset.json
    └── retrieval_eval_results.json
```

---

## Faithfulness Evaluation

PharmaComply AI includes an optional claim-level faithfulness evaluator.

It uses an LLM-as-judge approach to assess whether individual factual claims in a generated answer are supported by the retrieved regulatory evidence.

The evaluator classifies claims into the following categories:

- **SUPPORTED:** The retrieved evidence supports the claim.
- **NOT_SUPPORTED:** The retrieved evidence does not establish the claim.
- **CONTRADICTED:** The retrieved evidence conflicts with the claim.
- **INSUFFICIENT_EVIDENCE:** The available evidence is insufficient to make a reliable determination.
- **EVALUATION_ERROR:** The evaluation could not be completed for the claim.

The application reports:

- Overall faithfulness score.
- Number of supported claims.
- Number of unsupported claims.
- Number of contradicted claims.
- Number of claims with insufficient evidence.
- Individual claim-level evaluation results.

The faithfulness score is calculated using:

```text
Faithfulness Score =
Supported Claims /
(Supported + Not Supported + Contradicted Claims)
```

Claims classified as insufficient evidence or evaluation errors are excluded from the score denominator.

**Important:** Faithfulness evaluation is an automated LLM-based assessment. It is not a substitute for independent regulatory or domain-expert review.

---

### Source attribution

The ICH Q10 material is sourced from the International Council for Harmonisation (ICH).
ICH copyright is acknowledged. The extracted and chunked content has been adapted
for this project's retrieval pipeline. This project is independent and is not
endorsed or sponsored by ICH.

## Project Structure

```text
pharmacomply-ai/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-local.txt
├── requirements-dev.txt
├── .gitignore
│
├── data/
│   └── evaluation/
│       ├── retrieval_eval_dataset.json
│       └── retrieval_eval_results.json
│
├── artifacts/
│   ├── embeddings/
│   └── vector_index/
│
├── src/
│   ├── ingestion/
│   │   └── pdf_loader.py
│   │
│   ├── preprocessing/
│   │   ├── chunk_documents.py
│   │   ├── build_retrieval_records.py
│   │   └── ...
│   │
│   ├── embeddings/
│   │   └── generate_embeddings.py
│   │
│   ├── retrieval/
│   │   ├── dense_retrieval.py
│   │   ├── bm25_retrieval.py
│   │   ├── citation_retrieval.py
│   │   ├── hybrid_retrieval.py
│   │   ├── cross_encoder_reranker.py
│   │   └── build_faiss_index.py
│   │
│   ├── generation/
│   │   ├── llm_client.py
│   │   ├── prompt_builder.py
│   │   ├── answer_generator.py
│   │   └── rag_pipeline.py
│   │
│   └── evaluation/
│       ├── recall_evaluator.py
│       └── faithfulness_evaluator.py
│
└── tests/
    └── ...
```

Generated artifacts and downloaded regulatory documents are excluded from version control.

---

## Running Locally

### Prerequisites

- Python 3.11
- Git
- Ollama
- Sufficient memory and disk space for the embedding and reranking models

### 1. Clone the Repository

```bash
git clone git@github.com:Anshika-Paliwal/pharmacomply-ai.git
cd pharmacomply-ai
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install the full application and document-ingestion dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt
```

For development and testing dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Install and Configure Ollama

Install Ollama from:

https://ollama.com/

Download the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Ensure the Ollama service is running before launching the application.

---

## Rebuilding the Knowledge Base

The original regulatory PDFs, processed documents, embeddings, and FAISS index are excluded from version control.

To rebuild the knowledge base from scratch:

### 1. Download the source documents

Download the following official regulatory documents:

- 21 CFR Part 211 - https://www.govinfo.gov/content/pkg/CFR-2025-title21-vol4/xhtml/CFR-2025-title21-vol4-part211.html?utm_source=chatgpt.com
- FDA Data Integrity and Compliance With Drug CGMP: Questions and Answers - https://www.fda.gov/regulatory-information/search-fda-guidance-documents/data-integrity-and-compliance-drug-cgmp-questions-and-answers?utm_source=chatgpt.com
- ICH Q10 Pharmaceutical Quality System - https://ich.org/guidelines/q10/?utm_source=chatgpt.com

Place them in `data/raw/` using these exact filenames:

- `cfr_part_211.pdf`
- `fda_data_integrity.pdf`
- `ich_q10.pdf`

### 2. Run document ingestion

Extract structured content from the source PDFs using Docling.

```bash
python -m src.ingestion.pdf_loader
```

This generates Markdown and structured JSON representations in `data/processed/`.

### 3. Generate document chunks

Use Docling's HybridChunker to create structure-aware document chunks.

```bash
python -m src.preprocessing.chunk_documents
```

Generated chunks are stored in `data/processed/chunks/`.

### 4. Build retrieval records

Clean extracted content, remove verified PDF artifacts, preserve page provenance, merge the identified CFR section continuation, and serialize meaningful table rows.

```bash
python -m src.preprocessing.build_retrieval_records
```

The resulting retrieval records are saved in `data/processed/retrieval_records/`.

### 5. Generate embeddings

Generate normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2`.

This step also filters table duplicates and document-index records, and splits oversized records to fit the embedding model's sequence limit.

```bash
python -m src.embeddings.generate_embeddings
```

Generated embeddings and their corresponding records are saved in `artifacts/embeddings/`.

### 6. Build the FAISS index

Construct and verify the vector index using FAISS IndexFlatIP.

```bash
python -m src.retrieval.build_faiss_index
```

The resulting vector index is saved in `artifacts/vector_index/`.

After successful completion, the application can load the generated retrieval artifacts and answer questions using the RAG pipeline.

---

## Launching the Application

After installing dependencies, configuring Ollama, and generating the required knowledge-base artifacts, launch the Streamlit application:

```bash
streamlit run app.py
```

The application will be available at the local address provided by Streamlit, typically:

```text
http://localhost:8501
```

---

## Testing

The project includes automated tests for core retrieval, generation, citation validation, and evaluation components.

Run the complete test suite:

```bash
python -m pytest -v
```

The development dependencies, including pytest, can be installed using:

```bash
python -m pip install -r requirements-dev.txt
```

---

## Limitations

- The retrieval evaluation dataset currently contains 18 manually labelled questions.
- Faithfulness evaluation relies on an LLM-as-judge and may produce incorrect classifications.
- Citation validation checks source references but does not establish complete factual entailment.
- Retrieval quality depends on the coverage and quality of the underlying regulatory documents.
- Local CPU-based LLM inference can introduce significant response latency.
- The current knowledge base covers only three regulatory references.
- Regulatory document updates and version management are not yet automated.
- The application has not undergone formal GxP validation or 21 CFR Part 11 validation.

---

## Future Improvements

- Expand the regulatory knowledge base.
- Increase the size and diversity of the retrieval evaluation dataset.
- Evaluate retrieval with additional metrics, including context precision and context recall.
- Improve query understanding and retrieval through query expansion.
- Explore more advanced reranking strategies.
- Introduce regulatory document versioning and update tracking.
- Improve evaluation reliability through expert-labelled datasets.
- Optimize inference latency and deployment architecture.
- Deploy a publicly accessible demonstration.

---

## Disclaimer

PharmaComply AI is an experimental AI research and portfolio project intended for educational and demonstration purposes.

It is not a validated GxP system, a certified regulatory compliance solution, or a substitute for qualified regulatory and pharmaceutical quality professionals.

All generated answers and regulatory interpretations must be independently verified against authoritative source documents before being used for operational, quality, or compliance decisions.
