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
| **LocalAI** + Llama 3.1 8B | Local LLM for answer generation |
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
Vector search (Qdrant) → top-k chunks from the selected PDF
    │
    ▼
Build prompt: system instructions + retrieved chunks + question
    │
    ▼
Generate answer (Llama 3.1 via LocalAI) → streamed to frontend
    │
    ▼
Trace full request in Langfuse (retrieval, generation, token usage, latency)
```

## What This Demonstrates

- **Evidence-backed answers**: responses are tied to retrieved manual chunks, not general model knowledge
- **Observability**: every request is traced end-to-end in Langfuse — retrieval span, generation span, stage timings, token usage
- **Failure categorisation**: degraded or failed requests are classified (retrieval miss, wrong document, LLM timeout, etc.)
- **Grounded refusal**: the system refuses out-of-scope questions rather than guessing
- **Eval harness**: a basic evaluation loop checks positive cases (should answer) and refusal cases (should refuse)
- **Request debugging**: structured logs with request IDs, stage timings, and failure categories

## Running Locally

### Prerequisites

- Docker and Docker Compose
- (Optional) [Langfuse](https://langfuse.com) account for tracing

### Setup

1. Clone the repo:
```bash
git clone https://github.com/dandiggas/keyboard-manual-assistant.git
cd keyboard-manual-assistant
```

2. Create a `.env` file (optional, for Langfuse tracing):
```bash
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

3. Add a LocalAI model config in `models/`. Example for Llama 3.1 8B:
```yaml
# models/llama-3.1-8b-instruct.yaml
name: llama-3.1-8b-instruct
parameters:
  model: llama-3.1-8b-instruct.gguf
  format: gguf
backend: llama-cpp
context_size: 8192
gpu_layers: 99
threads: 8
batch_size: 128
f16: true
download_files:
  - filename: llama-3.1-8b-instruct.gguf
    uri: https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q6_K.gguf
```

4. Start the stack:
```bash
docker compose up -d
```

LocalAI will download the model on first start (~6.6GB). The frontend is at `http://localhost:8888`.

### Usage

1. Upload a keyboard manual PDF through the UI
2. Ask questions about the manual
3. Click "View trace in Langfuse" under any answer to inspect the full request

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

A basic eval harness tests positive cases (should answer from the manual) and refusal cases (should refuse out-of-scope questions):

```bash
python evals/run_basic_eval.py --pdf-id "pdf_your_manual.pdf" --manual fantom
```

## Project Structure

```
├── pdf_qa_server.py          # FastAPI backend (upload, ask, retrieval, tracing)
├── embeddings_server.py      # Embedding service (sentence-transformers)
├── index.html                # Frontend UI
├── evals/
│   ├── basic_eval_cases.json # Eval dataset (positive + refusal cases)
│   └── run_basic_eval.py     # Eval runner
├── docker-compose.yml        # Service orchestration
├── Dockerfile.pdfqa          # Backend container
├── Dockerfile.embeddings     # Embedding service container
├── Dockerfile.frontend       # Frontend container
└── models/                   # LocalAI model configs (gitignored)
```
