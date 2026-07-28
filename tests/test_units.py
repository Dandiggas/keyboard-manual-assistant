"""Unit regression tests for pdf_qa_server helpers.

Run: python tests/test_units.py  (needs pdf_qa_requirements.txt installed)

Each test targets a specific fixed bug:
- safe_temp_path: path traversal via client-controlled filename (was /tmp/{filename})
- partition_results_by_score: relevance floor incl. disabled mode + scoreless results
- LLM timeout: FAILURE_LLM_TIMEOUT was unreachable (no client timeout configured)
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


def test_sanitize_session_id():
    assert server.sanitize_session_id("web_abc123") == "web_abc123"
    assert server.sanitize_session_id("<script>alert(1)</script>") == "scriptalert1script"
    assert server.sanitize_session_id("x" * 200) == "x" * 64, "must cap length at 64"
    assert server.sanitize_session_id("") is None
    assert server.sanitize_session_id(None) is None
    assert server.sanitize_session_id("!!!") is None, "all-junk input must not become a session"


def test_llm_timeout_configured():
    assert server.LLM_TIMEOUT_SECONDS > 0, "LLM timeout must exist so FAILURE_LLM_TIMEOUT is reachable"


def test_localai_default_port_is_real():
    assert ":808/" not in server.LOCALAI_URL, "regression: truncated port typo (808)"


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
