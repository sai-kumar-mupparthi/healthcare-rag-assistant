# Healthcare RAG Knowledge Assistant

**Repo name on GitHub:** `healthcare-rag-assistant`
**Context:** Machine Learning Engineer @ Kaiser Permanente (Feb 2024 – Present)

> Case study of production work. This repo describes the system design and results — it contains no employer code or data.

> ▶ **Includes a runnable demo on synthetic data:** see [Run the demo](#run-the-demo) below.

## What it is
A Retrieval-Augmented Generation (RAG) system that gives clinical staff self-serve, semantic access to healthcare policies and clinical guidelines — instead of manually searching documents.

## What I built
- RAG workflows for semantic retrieval over healthcare policies and clinical guidelines
- Embedding + vector search pipeline using FAISS and Pinecone
- LLM-powered internal knowledge assistant integrated into healthcare operations

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Policy & clinical guideline documents] --> B[Chunking]
        B --> C[Embeddings]
        C --> D[(Vector store<br/>FAISS / Pinecone)]
    end
    subgraph Query
        U[Clinical staff question] --> API[FastAPI endpoint]
        API --> R[Retriever<br/>LangChain / LlamaIndex]
        R -->|semantic search| D
        D -->|top-k chunks| R
        R --> L[LLM]
        L --> ANS[Answer with source citations]
    end
```

The runnable demo (`rag_demo.py`) follows the same flow at laptop scale: paragraph chunking, a TF-IDF index instead of embeddings + FAISS/Pinecone, cosine-similarity retrieval, extractive answers with a `[source: ...]` citation on every line, and a confidence guardrail that says "I couldn't find this" for low-similarity questions.

## Results
- **40% reduction** in information search time
- Serves **500+ clinical staff** members

## Tech stack
Python · LangChain · LlamaIndex · LLMs · Embeddings · FAISS · Pinecone · FastAPI

## Skills demonstrated
RAG architecture · Semantic search · Vector databases · Prompt engineering · LLM application development

---

## Run the demo

[![tests](https://github.com/sai-kumar-mupparthi/healthcare-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/sai-kumar-mupparthi/healthcare-rag-assistant/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

> **About this demo.** The production system above is described as a case study and contains no employer code or data. This repo also includes a small, runnable demo that applies the same approach at laptop scale on **synthetic / sample data**. Its numbers come from that synthetic data and are not the production results.

```bash
pip install -r requirements-demo.txt
python rag_demo.py "How much notice is needed to swap a shift?"
python rag_demo.py --eval
pytest -q
```

**Sample output**

```text
$ python rag_demo.py "How much notice is needed to swap a shift?"
- Shift swaps require 48 hours notice and approval from the charge nurse. [source: staffing]
- Swaps that would create more than 60 hours in one week are not permitted. [source: staffing]
$ python rag_demo.py --eval
 hit@1: 1.00
 hit@3: 1.00
   mrr: 1.00
```

**What's inside `rag_demo.py`**

- Paragraph chunking of policy documents (`sample_docs/`: four short **sample** policies written for this demo)
- TF-IDF vector index with light stemming and cosine-similarity search (swap in sentence embeddings + FAISS/Pinecone to scale)
- Grounded, extractive answers with a `[source: ...]` citation on every line
- A confidence guardrail: low-similarity questions get *"I couldn't find this"* instead of a made-up answer
- Retrieval evaluation on a labelled question set: hit@1, hit@3 and MRR
