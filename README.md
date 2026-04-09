# RAG Knowledge Assistant — Demo

A Retrieval-Augmented Generation (RAG) system built from scratch on Google Colab, using open-source models to demonstrate how external knowledge can be injected into a language model at query time.

---

## Overview

Large language models answer from training memory alone. RAG fixes this by retrieving relevant passages from an external knowledge base and injecting them into the prompt before generation. This demo shows the before and after: the same model answering 54 benchmark questions with and without retrieval, on a corpus of RAG research papers and technical documentation.

---

## Demo

**Without RAG** — the model answers from training memory. For questions with specific numbers, model names, or acronym expansions, it produces vague or incorrect answers.

**With RAG** — the model retrieves the relevant passage and answers correctly with specific facts it could not have known from training alone.

Example:

```
Q: What accuracy score did page-level chunking achieve in NVIDIA's 2024 chunking benchmark?

Without RAG: "Page-level chunking typically performs well but exact figures vary..."

With RAG:    "0.648, with a standard deviation of 0.107 — the lowest variance
              of all seven strategies tested."
              Source: nvidia_chunking.txt (NVIDIA Technical Blog)
```

---

## Pipeline

```
25+ source documents (arxiv PDFs + technical blog posts)
        ↓
Fetch and save to Google Drive
        ↓
Chunk into 1024-token pieces with 100-token overlap
        ↓
Embed each chunk using Qwen3-Embedding-8B → 4096-dimensional vectors
        ↓
Store in ChromaDB (persistent, cosine similarity)
        ↓
Question → embed → retrieve top-4 chunks → inject into prompt → LLM generates answer
```

---

## Stack

| Component | Tool | Notes |
|---|---|---|
| LLM | Qwen3.5-0.8B | Thinking mode enabled; `<think>` blocks stripped from output |
| Embedding model | Qwen3-Embedding-8B | #1 MTEB multilingual leaderboard (score 70.58) |
| RAG framework | LlamaIndex | Chunking, retrieval, prompt assembly |
| Vector database | ChromaDB | Persistent to Google Drive; cosine similarity |
| Runtime | Google Colab A100 | ~18GB VRAM for both models simultaneously |

---

## Key Implementation Details

**Thinking mode** — Qwen3.5-0.8B supports chain-of-thought reasoning. The model generates a `<think>...</think>` block before its final answer. This is stripped from the output before display, keeping responses clean while benefiting from the reasoning internally. Generation parameters follow Qwen's official recommendations: `temperature=0.6`, `top_p=0.95`, `top_k=20`.

**Embedding model selection** — Qwen3-Embedding-8B was chosen specifically because the production use case requires multilingual retrieval (English + Vietnamese) and code retrieval. It ranks #1 on both the MTEB multilingual leaderboard and the MTEB-Code benchmark.

**Chunk size** — 1024 tokens with 100-token overlap, rather than the common 512-token default. Research papers and technical documentation have long explanatory paragraphs that get cut awkwardly at 512 tokens, losing context needed for accurate retrieval.

**Task instruction** — Qwen3-Embedding-8B supports user-defined task instructions prepended to queries. The instruction is tailored to this retrieval scenario: `Instruct: Given a question about Retrieval-Augmented Generation, retrieve relevant passages from technical documents and research papers that answer the question\nQuery:`

**Google Drive persistence** — ChromaDB index and source documents are saved to Google Drive, so the 10-20 minute embedding process only runs once. Subsequent sessions load the existing index instantly.

---

## Benchmark

54 questions across 14 categories with verified ground-truth answers and source citations.

| Category | Example question |
|---|---|
| Original RAG Paper | What retrieval method does the 2020 RAG paper use to index Wikipedia? |
| NVIDIA Chunking Benchmark | What accuracy score did page-level chunking achieve? |
| Reranking | How many transformer layers does the NVIDIA reranking NIM use? |
| Evaluation Metrics | What does nDCG measure in RAG evaluation? |
| Retrieval Methods | What is HyDE and how does it improve retrieval? |
| Anthropic Contextual Retrieval | What does Anthropic add to each chunk before embedding? |
| Advanced Techniques | How does the 2020 RAG paper differ from CRAG? |
| LlamaIndex | What is the role of VectorStoreIndex? |
| ChromaDB | What distance metric does cosine similarity use in ChromaDB? |
| HuggingFace Transformers | What does `device_map='auto'` do when loading a model? |

Questions with specific numbers (0.648 accuracy, 0.107 standard deviation, 16 transformer layers) are the strongest demonstration questions — the model cannot produce these from training memory, but retrieves them correctly from the source documents.

The full benchmark with answers and sources is available in `benchmark_qa.json` and `benchmark_qa.csv`.

---

## Sources

The knowledge base covers 25+ documents including:

- Original RAG paper (Lewis et al., 2020) and 9 follow-up survey papers
- NVIDIA technical blogs on chunking strategies and reranking
- Anthropic's contextual retrieval approach
- LlamaIndex, ChromaDB, and sentence-transformers documentation
- Advanced RAG technique overviews from Neo4j, Stack Overflow, and Towards AI

---

## Files

| File | Description |
|---|---|
| `venera_rag_demo.ipynb` | Main Colab notebook — run cells in order |
| `benchmark_qa.json` | 54 benchmark Q&A pairs with ground-truth answers and sources |
| `benchmark_qa.csv` | Same benchmark in CSV format |

---

## Requirements

- Google Colab with **A100 GPU** runtime (Runtime > Change runtime type > A100)
- Google Drive for persistence
- No API keys required — all models are open-source (Apache 2.0)
