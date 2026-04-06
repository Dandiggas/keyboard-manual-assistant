# Keyboard Manual Assistant MVP

## Goal
Build a grounded chatbot that answers questions about specific keyboard models using the official manuals as the source of truth.

## Product Outcome
A user can ask natural language questions about a supported keyboard model and get an answer grounded in that keyboard’s actual manual, not generic internet knowledge.

## Core Principle
This is not a general music chatbot.

It should answer:
- model-specific questions
- workflow questions based on the manual
- setup / feature / menu / mode questions for supported keyboards

It should not rely on vague general model knowledge when the manual is the authoritative source.

## Why This Is Useful
General models may produce plausible but unreliable answers about gear.

This system is valuable because it:
- uses the official manual
- retrieves the relevant section
- grounds the answer in the source
- reduces hallucination
- is tailored to the exact model

## MVP Scope
Start small.

Include:
- 2 keyboard models max
- official PDF manuals only
- document ingestion
- chunking + embeddings + retrieval
- grounded question answering
- simple interface (CLI or minimal web UI)

Do not include yet:
- studio gear beyond keyboards
- general music production advice
- broad internet search
- multi-modal image understanding
- complex user accounts
- model comparison features

## User Story
As a keyboard player, I want to ask questions about a specific keyboard model and get accurate answers from the official manual so I can quickly figure out how to use the instrument.

## Example Questions
- How do I create a split on this keyboard?
- How do I save a patch?
- How do I change MIDI settings?
- Where do I assign effects?
- How do I transpose the keyboard?
- How do I store a performance setup?

## Success Criteria
- Answers are grounded in the correct manual
- Retrieval uses the exact keyboard model selected
- User can ask natural language questions
- System returns a concise answer plus supporting manual excerpt
- Supported models feel reliable enough that I would actually use this instead of searching manually

## MVP Product Shape
User flow:
1. Choose keyboard model
2. Ask question
3. System retrieves relevant chunks from that model’s manual
4. LLM answers using only retrieved context
5. Show answer + citation / excerpt

## High-Level Flow
1. Collect official PDF manuals
2. Extract text
3. Chunk documents
4. Generate embeddings
5. Store embeddings in vector DB
6. User selects a keyboard model
7. User asks a question
8. Query embedding is created
9. Retrieve relevant chunks only from that model’s manual
10. Pass retrieved context into LLM
11. Return grounded answer with reference text

## Important Design Rule
Filter retrieval by keyboard model first.

Do not search across all manuals blindly for MVP.

Why:
- reduces wrong-model confusion
- improves retrieval quality
- makes answers more trustworthy

## Task Breakdown

### 1. Choose first keyboard models
Start with 2 keyboards max.

Selection criteria:
- keyboards you actually use or care about
- official manuals easy to obtain
- enough real questions to test the system

Tasks:
- choose first 2 models
- download official manuals
- store PDFs in a docs folder

Deliverable:
- 2 official PDF manuals ready for ingestion

### 2. Define document metadata
Each manual should have metadata attached.

Suggested fields:
- model_name
- brand
- document_type
- source_url
- file_name
- version if known

Tasks:
- create metadata file for each manual
- ensure model name is used consistently everywhere

Deliverable:
- clean metadata for each manual

### 3. Extract manual text
Pull text from the PDF manuals.

Tasks:
- extract text from PDFs
- inspect extracted output for:
  - broken formatting
  - missing headings
  - table issues
- decide whether extracted text is good enough for MVP

Deliverable:
- raw extracted manual text

### 4. Chunk the manual
Split the manual into useful pieces for retrieval.

Goal:
Chunks should preserve enough local meaning to answer workflow/setup questions.

Tasks:
- pick initial chunking strategy
- include overlap if useful
- keep section boundaries where possible
- attach metadata to each chunk:
  - model_name
  - section heading if available
  - page number if available

Deliverable:
- chunked documents with metadata

### 5. Generate embeddings
Convert chunks into vectors.

Tasks:
- choose embedding model
- generate embeddings for all chunks
- make sure embeddings are associated with metadata

Deliverable:
- embedded chunks

### 6. Store in vector database
Persist the manual chunks for retrieval.

Tasks:
- choose vector store
- create collection
- store:
  - chunk text
  - embedding
  - metadata

Deliverable:
- queryable manual knowledge base

### 7. Build retrieval layer
Retrieve relevant chunks for a question.

Important MVP rule:
- retrieval should be scoped to the chosen keyboard model

Tasks:
- embed user query
- filter by model
- retrieve top-k chunks
- inspect returned results manually

Deliverable:
- model-specific retrieval working

### 8. Build grounded answer generation
Use an LLM to answer from retrieved context only.

Prompt requirements:
- answer only from provided manual context
- if context is insufficient, say so
- do not invent button names or steps
- prefer concise, step-by-step answers when possible

Tasks:
- create system prompt
- pass retrieved chunks into context
- return:
  - answer
  - supporting excerpt(s)
  - page or section if available

Deliverable:
- grounded responses

### 9. Create a simple interface
Keep this basic for MVP.

Options:
- CLI
- minimal Streamlit app
- minimal local web page

Suggested MVP interaction:
- dropdown for keyboard model
- question input
- answer box
- supporting excerpt section

Deliverable:
- usable interface for testing

### 10. Test with real questions
Use actual musician questions, not toy prompts.

Test categories:
- patch / preset
- split / layer
- MIDI
- effects
- save / recall
- transpose / tuning
- performance setup

Tasks:
- create 10–20 test questions per keyboard
- evaluate:
  - relevance
  - correctness
  - whether answer cites the right manual section

Deliverable:
- first evaluation set

## MVP Deliverables
- 2 keyboard manuals ingested
- chunking + embeddings
- vector retrieval scoped by model
- grounded Q&A
- basic interface
- test questions for validation

## Folder Structure Suggestion
```text
keyboard-manual-assistant/
  docs/
    manuals/
  data/
    extracted/
    chunks/
  src/
    ingest/
    embeddings/
    retrieval/
    prompts/
    app/
  config/
  tests/
  README.md
```

## Technical Decisions to Make
- first 2 keyboard models
- PDF extraction approach
- chunking strategy
- embedding model
- vector database choice
- interface choice
- hosted vs local model for answer generation

## Good MVP Constraints
- 2 keyboard models only
- official manuals only
- no general web search
- no studio gear yet
- no multi-model blending
- answer must be grounded in retrieved context
- if unsure, say so

## Non-Goals for MVP
- teaching keyboard in general
- replacing YouTube tutorials
- giving broad sound design advice
- reasoning beyond the manual
- cross-brand comparison engine

## Expansion Path
After MVP works:
- add more keyboard models
- add synths / studio gear
- add citations by page
- add manual comparison
- add “common tasks” presets
- add image/page screenshots for diagrams if needed
- add conversation history
- add “show me where in the manual this came from”

## Immediate Next Tasks
1. Pick first 2 keyboard models
2. Download official manuals
3. Extract text from one manual
4. Inspect extraction quality
5. Chunk and embed one manual
6. Run first retrieval test
7. Build grounded answer step
8. Add second keyboard

## Definition of Done for MVP
I can select one of two supported keyboard models, ask a real usage question, and get a grounded answer based on the official manual with supporting source text.
