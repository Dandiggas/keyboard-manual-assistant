"""Unit regression tests for pdf_qa_server helpers.

Run: python tests/test_units.py  (needs pdf_qa_requirements.txt installed)

Each test targets a specific fixed bug:
- safe_temp_path: path traversal via client-controlled filename (was /tmp/{filename})
- partition_results_by_score: relevance floor incl. disabled mode + scoreless results
- LLM timeout: FAILURE_LLM_TIMEOUT was unreachable (no client timeout configured)
- Model Runner: chat-completions requests and streaming delta parsing
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pdf_qa_server as server  # noqa: E402


def test_safe_temp_path_blocks_traversal():
    for hostile in ("../../etc/cron.d/evil.pdf", "..\\..\\evil.pdf", "/etc/passwd.pdf"):
        path = server.safe_temp_path(hostile)
        resolved = os.path.normpath(path)
        assert resolved.startswith("/tmp/"), f"{hostile!r} escaped /tmp: {resolved}"
        assert ".." not in resolved, f"{hostile!r} kept traversal: {resolved}"


def test_safe_temp_path_unique_per_call():
    a = server.safe_temp_path("manual.pdf")
    b = server.safe_temp_path("manual.pdf")
    assert a != b, "same filename must not collide across concurrent uploads"


def test_partition_rejects_below_floor():
    results = [SimpleNamespace(score=0.9), SimpleNamespace(score=0.1)]
    kept, rejected = server.partition_results_by_score(results, 0.35)
    assert [r.score for r in kept] == [0.9]
    assert [r.score for r in rejected] == [0.1]


def test_partition_disabled_keeps_negative_cosines():
    results = [SimpleNamespace(score=-0.2), SimpleNamespace(score=0.05)]
    kept, rejected = server.partition_results_by_score(results, 0.0)
    assert len(kept) == 2 and not rejected, "min_score<=0 must disable the floor entirely"


def test_partition_fails_open_without_scores():
    results = [SimpleNamespace(payload={})]  # no .score attribute
    kept, rejected = server.partition_results_by_score(results, 0.35)
    assert len(kept) == 1 and not rejected, "scoreless results must not be silently refused"


def test_reranker_promotes_specific_manual_term_over_generic_dense_match():
    results = [
        SimpleNamespace(
            score=0.43,
            payload={"text": "Use the keyboard as a master keyboard for external devices."},
        ),
        SimpleNamespace(
            score=0.39,
            payload={"text": "Layer and split sounds across the keyboard."},
        ),
        SimpleNamespace(
            score=0.36,
            payload={
                "text": "Hold SHIFT and press OCTAVE minus or plus to transpose the keyboard."
            },
        ),
    ]

    reranked = server.rerank_retrieval_results(
        "How do I transpose the keyboard?", results, limit=2
    )

    assert reranked[0] is results[2]
    assert results[0] in reranked


def test_reranker_preserves_dense_order_when_no_specific_term_matches():
    results = [
        SimpleNamespace(score=0.43, payload={"text": "First candidate."}),
        SimpleNamespace(score=0.39, payload={"text": "Second candidate."}),
        SimpleNamespace(score=0.36, payload={"text": "Third candidate."}),
    ]

    assert server.rerank_retrieval_results(
        "How do I transpose the keyboard?", results, limit=2
    ) == results[:2]


def test_search_qdrant_points_uses_current_query_points_api():
    class CurrentClient:
        def query_points(self, **kwargs):
            assert kwargs == {
                "collection_name": "manual",
                "query": [0.1, 0.2],
                "limit": 2,
            }
            return SimpleNamespace(points=["current-result"])

    assert server.search_qdrant_points(CurrentClient(), "manual", [0.1, 0.2], 2) == [
        "current-result"
    ]


def test_search_qdrant_points_keeps_legacy_client_compatibility():
    class LegacyClient:
        def search(self, **kwargs):
            assert kwargs == {
                "collection_name": "manual",
                "query_vector": [0.1, 0.2],
                "limit": 2,
            }
            return ["legacy-result"]

    assert server.search_qdrant_points(LegacyClient(), "manual", [0.1, 0.2], 2) == [
        "legacy-result"
    ]


def test_sanitize_session_id():
    assert server.sanitize_session_id("web_abc123") == "web_abc123"
    assert server.sanitize_session_id("<script>alert(1)</script>") == "scriptalert1script"
    assert server.sanitize_session_id("x" * 200) == "x" * 64, "must cap length at 64"
    assert server.sanitize_session_id("") is None
    assert server.sanitize_session_id(None) is None
    assert server.sanitize_session_id("!!!") is None, "all-junk input must not become a session"


def test_llm_timeout_configured():
    assert server.LLM_TIMEOUT_SECONDS > 0, "LLM timeout must exist so FAILURE_LLM_TIMEOUT is reachable"


def test_model_runner_default_endpoint_is_chat_api():
    assert server.LLM_BASE_URL.endswith("/engines/v1")


def test_llm_request_uses_chat_messages():
    request = server.build_llm_request("How do I split?", "Press SPLIT.")
    assert "messages" in request
    assert "prompt" not in request, "Model Runner must receive chat messages, not a Llama prompt"
    assert request["messages"][0]["role"] == "system"
    assert "Press SPLIT." in request["messages"][0]["content"]
    assert request["messages"][1] == {"role": "user", "content": "How do I split?"}


def test_llm_request_disables_reasoning_for_fast_answers():
    request = server.build_llm_request("How do I split?", "Press SPLIT.")
    assert request["chat_template_kwargs"] == {"enable_thinking": False}


def test_chat_completion_chunk_extracts_delta_content():
    chunk = {"choices": [{"delta": {"content": "Press SPLIT."}}]}
    assert server.extract_stream_content(chunk) == "Press SPLIT."


def test_stream_content_ignores_role_only_chunk():
    chunk = {"choices": [{"delta": {"role": "assistant"}}]}
    assert server.extract_stream_content(chunk) == ""


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
