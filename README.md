# AI-Powered Customer Support Intelligence & Ticket Resolution System

An end-to-end customer support triage and grounded resolution system combining classical NLP classification, deterministic business-rule decision routing, and a citation-verified Retrieval-Augmented Generation (RAG) pipeline.

## Overview

The system processes incoming customer support tickets through three core stages:

1. **Data Preparation & ML Triage (`src/data/`, `src/labeling/`, `src/models/`):**
   - Validates and samples customer support ticket data with PII and feature-leakage safeguards.
   - Predicts ticket **Intent** (`Billing`, `Technical`, `Account`, `Service`, `General`), **Sentiment** (`Positive`, `Neutral`, `Negative`), and **Priority** (`Low`, `Medium`, `High`, `Critical`) using TF-IDF + linear classifiers.
2. **Decision Engine (`src/decision/`):**
   - Applies deterministic routing and escalation rules on top of ML predictions.
3. **Grounded RAG Resolution Pipeline (`src/rag/`):**
   - **Knowledge Base (`knowledge_base.py`, `schemas.py`):** 18 structured internal support articles across 5 domains.
   - **Retriever (`retriever.py`):** Deterministic TF-IDF + cosine similarity ranking.
   - **Evidence Sufficiency (`evidence.py`):** Multi-signal abstention and escalation gate (`ANSWER`, `ABSTAIN`, `ESCALATE`).
   - **Grounded Generator (`generator.py`):** Evidence-gated response generation with claim and citation validation.
   - **Pipeline (`pipeline.py`):** Unified `RAGPipeline.resolve(query)` interface with zero external API or LLM key dependencies.

## Project Structure

```text
├── data/                  # Sampled, processed, and knowledge-base evaluation datasets
├── models/                # Trained ML model artifacts
├── reports/               # Data quality, EDA, model, decision, and RAG evaluation reports
├── src/
│   ├── data/              # Data preparation and EDA scripts
│   ├── decision/          # Deterministic ticket routing rules
│   ├── labeling/          # Weak labeling and label quality audits
│   ├── models/            # Intent, sentiment, and priority training/evaluation
│   └── rag/               # KB, TF-IDF retriever, evidence gate, grounded generator, pipeline
└── tests/                 # Automated pytest suite
```

## Quick Start

Run the full automated test suite from the repository root:

```bash
pytest -q
```

Run RAG pipeline tests specifically:

```bash
pytest -q tests/test_rag_knowledge_base.py tests/test_rag_retriever.py tests/test_rag_evidence.py tests/test_rag_generator.py tests/test_rag_pipeline.py
```

Example usage of the end-to-end RAG resolution pipeline:

```python
from src.rag import RAGPipeline

pipeline = RAGPipeline()
result = pipeline.resolve("How long does a password reset link remain valid?")
print(result.status, result.response, result.citations)
```
