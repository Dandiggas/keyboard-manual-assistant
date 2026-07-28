# Video Series Plan — Keyboard RAG

## Why this series exists (Dan's words, 2026-07-28)
The videos signal membership: knowing what a trace is, what an eval is, and being
able to formulate the sentence that explains it puts you on the same plane as the
people who already speak the language. The signal is "I do the work and I know what
things mean" — not "another guy trying something." Fluent language + real artifacts
together are the proof; either alone is not.

## The spine every episode inherits
1. WHY — the problem observed (in traces/evals, not vibes)
2. WHAT — the change, implemented behind a flag where possible
3. MEASURED — eval suite before/after; the numbers carry the claim

## Gates before recording any episode
- Teach-bar: every glossary term for that episode explained cold to Claude,
  days after studying, no notes, surviving a "but why?" follow-up
  (see GLOSSARY.md — v1 terms for episode 1, v2 terms for episode 2).
- Foolproof pass: the full demo flow run end-to-end on the day.
- Cut goes through the video-qa loop before posting.

## Episodes
1. **Grounded + inspectable** (ready now): evidence-backed answers, Langfuse
   traces/sessions, failure categories, eval loop, the similarity-floor
   before/after (65s + ~2k tokens -> 148ms + 0 tokens). Script: VIDEO_CHECKLIST.md.
2. **Hybrid search** (build first): BM25 + vector + RRF. Dan steers the decisions
   (k, fusion weights, eval gate), Claude implements; gate = Dan explains the
   diff back cold. New terms learned DURING the build.
3. (candidates, same spine) Reranker + metadata filters; fatter eval set
   (20 good + 10 trick per the learning plan); LLM gateway.

## Format rule
Learning the terms in the abstract evaporates; learning them because you watched
them operate in your own system sticks. Terms are introduced in the episode where
they become load-bearing, never before.
