---
type: strategy
title: "AI Engineering Learning Plan"
description: "Durable strategy doc on AI backend/platform specialization."
tags: [career-strategy, desktop-sweep]
timestamp: "2026-07-19T08:00:00Z"
---

# AI Engineering Learning Plan

Yeah — but don’t learn them as five separate trendy topics.

Your lane should be:

“Backend/platform engineer who can make AI systems reliable, observable, governed, and useful.”

So the order I’d put them in for you is:

## 1. Evals

This is the highest-leverage one.

Learn:
- golden test sets
- regression evals
- groundedness checks
- refusal checks
- retrieval quality
- tool-call success/failure
- cost/latency tracking

Why:
This separates toy AI apps from production AI systems.

Project:
Add a real eval suite to Keyboard RAG:
- 20 good questions
- 10 trick/bad questions
- expected source docs
- expected refusals
- pass/fail report

## 2. Context Engineering

This is basically “how do I feed the model the right stuff, in the right shape, at the right time?”

Learn:
- chunking
- metadata filters
- hybrid search: BM25 + vector
- reranking
- context compression
- source attribution
- memory vs retrieval vs tool state

Project:
Upgrade Keyboard RAG from simple retrieval to:
- BM25 + vector
- reranker
- metadata filters
- trace showing why each chunk was selected

## 3. Token Optimization

This is cost/performance engineering.

Learn:
- prompt length control
- context pruning
- caching
- model routing
- summarisation
- structured outputs
- cheap model vs expensive model routing

Project:
Build a small LLM gateway:
- receives request
- chooses model
- trims context
- caches repeated calls
- logs tokens/cost/latency

## 4. Multi-Agent Workflows

Do this only after you understand tools/evals/context.

Don’t start with CrewAI theatre.

Learn:
- supervisor/worker patterns
- planner/executor/reviewer
- tool permissions
- handoff state
- failure recovery
- human approval gates
- audit logs

Project:
Build a “research brief agent”:
- planner agent picks sources
- retrieval/tool agent fetches evidence
- writer agent drafts
- reviewer agent checks claims against sources
- eval script catches hallucinations

## 5. Multimodal Apps

Useful, but for your current career lane it’s probably fifth.

Learn:
- OCR
- audio transcription
- image/video understanding
- multimodal RAG
- document pipelines
- using vision models safely with source evidence

Project:
Studio Agent / music workflow angle:
- upload/email stems or screenshots
- extract metadata
- transcribe notes
- classify project state
- generate a delivery checklist

## The 8-week version

Week 1:
Keyboard RAG eval set.
No new app. Just measure quality.

Week 2:
Hybrid search: BM25 + vector + RRF.

Week 3:
Reranking + metadata filters.

Week 4:
Langfuse-style tracing: prompt, retrieved chunks, model, tokens, latency, result.

Week 5:
LLM gateway: routing, caching, token budget, fallback model.

Week 6:
Governed tool calling: typed tools, permission scopes, approval gate.

Week 7:
Small multi-agent workflow: planner → executor → reviewer.

Week 8:
Package it:
- README
- architecture diagram
- eval results
- “what failed / what I changed”
- short Loom demo

## What I would not do

- Don’t buy a generic “AI Engineer 2026” course and follow it blindly.
- Don’t start with fine-tuning.
- Don’t waste time building random chatbot SaaS clones.
- Don’t build fake multi-agent demos with no evals or real tools.
- Don’t learn “prompt engineering” as a standalone thing.

Your actual learning spine should be:

Build tiny AI systems.
Trace them.
Evaluate them.
Break them.
Constrain them.
Explain the trade-offs.

That is the AI platform engineer path.
