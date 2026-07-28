# Teach-It Glossary — Keyboard RAG

The bar for recording: explain each term cold, in 2-3 plain-English sentences,
WITH the anchor — where it lives in THIS system and why it matters here.
Being able to follow a definition is not the bar. Teaching it is.
(Test protocol: Claude quizzes cold, days after studying, no notes. A term
passes when the explanation would survive a junior dev asking "but why?")

## Video 1 terms (current system — must be solid before recording)

| Term | Anchor in this system |
|---|---|
| RAG (retrieval-augmented generation) | the whole app: manual in, grounded answers out |
| Chunking | TokenTextSplitter, 1000 tokens; why size changed answer quality (LEARNING_LOG) |
| Embedding | all-MiniLM-L6-v2, 384 dims; question AND chunks become vectors |
| Vector search / cosine similarity | Qdrant top-2; what 0.385 vs 0.243 actually measures |
| Retrieval | the retriever span; "wrong chunks = retrieval problem" |
| Similarity threshold / relevance floor | MIN_RETRIEVAL_SCORE=0.35; deterministic refusal |
| Groundedness | "ONLY the excerpts" prompt + evidence block; answer tied to sources |
| Refusal (scripted exit) | the exact refusal sentence; why deterministic beats trusting the LLM |
| Trace / span / observation types | chain, embedding, retriever, generation in Langfuse |
| Session (observability) | langfuse.session.id; one sitting = one timeline |
| Eval / golden set / regression | evals/basic_eval_cases.json; before/after numbers (65s→148ms) |
| Failure category | retrieval_miss vs llm_service etc.; naming failures vs "it broke" |
| Token usage / cost awareness | ~2,000 tokens per trusted-LLM refusal vs 0 with the floor |

## Video 2 terms (learn DURING the hybrid-search build — not before)

| Term | Will anchor to |
|---|---|
| BM25 / lexical search | exact-token matching; why "SPLIT button" beats semantics |
| Hybrid search | running BM25 + vector in parallel, neither trusted alone |
| RRF (reciprocal rank fusion) | weight/(60+rank); merging two ranked lists without comparable scores |
| Reranker | small model rescoring top-k; precision pass after recall pass |
| Metadata filters | scoping retrieval by page/section/manual |
| Recall vs precision (retrieval) | cast-wide-then-trim; which stage owns which |

## Known trap (why this file exists)
Langfuse ≠ LangGraph. Langfuse = observability (traces). LangGraph = agent
orchestration framework. Saying one for the other on camera undercuts the
whole "I can teach this" positioning.
