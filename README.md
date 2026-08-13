# Keyboard Manual Assistant

A grounded RAG system for answering questions about keyboard synthesizers using their official manuals as the source of truth.

The system retrieves relevant manual excerpts via vector search and generates answers constrained to that evidence. When the retrieved context doesn't cover the question, the system refuses rather than hallucinating.

## Demo

[Watch the walkthrough](https://www.loom.com/share/d0b6df37b0514febab2706f1488a3a84)

## Stack

| Component | Role |
|-----------|------|
| **FastAPI** | Backend API (upload, ask, streaming responses) |
| **Qdrant** | Vector database for chunk storage and retrieval |
| **sentence-transformers** (all-MiniLM-L6-v2) | Embedding model |
| **[Docker Model Runner](https://docs.docker.com/ai/model-runner/)** + Qwen 3.5 35B-A3B | Metal-accelerated local answer generation |
| **Langfuse** | End-to-end request tracing and observability |
| **Docker Compose** | Container orchestration |

## Architecture

```
User Question
    │
    ▼
Embed question (sentence-transformers)
    │
    ▼
Vector search (Qdrant) → 20 dense candidates
    │
    ▼
Lexical rerank → best 2 chunks above the relevance floor
    │
    ▼
Build prompt: system instructions + retrieved chunks + question
    │
    ▼
Generate answer (Qwen 3.5 via Docker Model Runner) → streamed to frontend
    │
    ▼
Trace full request in Langfuse (retrieval, generation, token usage, latency)
```

Every request is traced end-to-end in Langfuse (retrieval span, generation span, stage timings, token usage), and degraded or failed requests are classified by failure category (retrieval miss, wrong document, LLM timeout) alongside structured logs with request IDs.

## Running Locally

Needs Docker Desktop with [Docker Model Runner enabled](https://docs.docker.com/ai/model-runner/), and optionally a [Langfuse](https://langfuse.com) account for tracing.

```bash
git clone https://github.com/dandiggas/keyboard-manual-assistant.git
cd keyboard-manual-assistant
docker model pull ai/qwen3.5:35B-A3B-Q4_K_M
docker compose up -d
```

Compose connects the backend to Model Runner and starts Qwen with an 8K context window. The frontend is at `http://localhost:8888`: upload a manual PDF, ask questions, and click "View trace in Langfuse" under any answer to inspect the request.

For tracing, add to `.env`:

```bash
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

### API

```bash
# Upload a PDF
curl -X POST -F "file=@manual.pdf" http://localhost:9000/upload

# Ask a question
curl -X POST http://localhost:9000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I split the keyboard?", "pdf_id": "pdf_manual.pdf"}'

# Get a specific chunk
curl http://localhost:9000/pdfs/pdf_manual.pdf/chunks/101
```

### Evals

Ten Level 1 LLM unit tests run known questions through the complete RAG workflow and use simple assertions for required strings, response length, sources, and exact refusal behaviour:

```bash
.venv/bin/python evals/test_llm_units.py
```

The tests automatically find locally indexed FANTOM and MONTAGE collections. Set `FANTOM_PDF_ID` or `MONTAGE_PDF_ID` to test specific collections.

The same canonical dataset also runs through Promptfoo. It keeps deterministic answer, retrieval-term, citation, and refusal checks as release gates, then records context relevance, context faithfulness, and answer relevance on selected representative cases with the local Qwen model:

```bash
npm install
npm run eval:promptfoo -- --max-concurrency 1 --no-share
npm run eval:promptfoo:view
```

Promptfoo wraps the live Python API rather than replacing the pytest suite. Keep the stack running before starting either live eval command.

## Project Structure

```
├── pdf_qa_server.py          # FastAPI backend (upload, ask, retrieval, tracing)
├── embeddings_server.py      # Embedding service (sentence-transformers)
├── index.html                # Frontend UI
├── evals/
│   ├── basic_eval_cases.json # Eval dataset (positive + refusal cases)
│   ├── promptfoo_cases.py     # Promptfoo tests generated from the canonical dataset
│   ├── promptfoo_judge.py     # Optional local-Qwen RAG quality scorer
│   ├── promptfoo_provider.py  # Adapter for the live /ask API
│   ├── run_basic_eval.py     # Shared live API client and legacy CLI runner
│   └── test_llm_units.py     # Ten assertion-based LLM unit tests
├── promptfooconfig.yaml       # Promptfoo provider and test configuration
├── package.json               # Pinned Promptfoo tooling
├── requirements-dev.txt       # Reproducible local Python test environment
├── docker-compose.yml        # Service orchestration
├── Dockerfile.pdfqa          # Backend container
├── Dockerfile.embeddings     # Embedding service container
├── Dockerfile.frontend       # Frontend container
└── models/                   # Cached embedding and legacy local model files (gitignored)
```
