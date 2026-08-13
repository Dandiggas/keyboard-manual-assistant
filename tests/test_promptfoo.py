"""Regression tests for the Promptfoo live-RAG integration."""

import json
from types import SimpleNamespace

from evals import promptfoo_cases, promptfoo_judge, promptfoo_provider


def test_promptfoo_cases_include_retrieval_regression() -> None:
    cases = promptfoo_cases.generate_tests()

    assert len(cases) == 10
    montage = next(
        case for case in cases if case["description"] == "montage_transpose_answer"
    )
    retrieval_terms = {
        assertion["value"]
        for assertion in montage["assert"]
        if assertion.get("metric") == "retrieval_expected_terms"
    }
    assert retrieval_terms == {"shift", "octave"}
    model_metrics = {
        assertion.get("metric")
        for assertion in montage["assert"]
        if assertion.get("metric", "").endswith("_baseline")
    }
    assert model_metrics == {
        "context_relevance_baseline",
        "context_faithfulness_baseline",
        "answer_relevance_baseline",
    }


def test_promptfoo_provider_preserves_answer_context_and_sources(monkeypatch) -> None:
    monkeypatch.setattr(promptfoo_provider, "resolve_pdf_id", lambda manual, url: "pdf-1")
    monkeypatch.setattr(
        promptfoo_provider,
        "call_ask_api",
        lambda base_url, pdf_id, prompt: {
            "answer": "Press SHIFT and OCTAVE.",
            "metadata": {
                "context": "[SHIFT] + OCTAVE changes transpose.",
                "sources": [{"chunk_id": 111}],
                "request_id": "ask-1",
            },
            "completion": {},
        },
    )

    result = promptfoo_provider.call_api(
        "How do I transpose?",
        {"config": {"base_url": "http://api", "qdrant_url": "http://qdrant"}},
        {"vars": {"manual": "montage"}},
    )

    assert result["output"]["answer"] == "Press SHIFT and OCTAVE."
    assert result["output"]["context"].startswith("[SHIFT]")
    assert result["output"]["sources"] == [{"chunk_id": 111}]


def test_promptfoo_provider_scores_deterministic_refusal_without_judge(monkeypatch) -> None:
    monkeypatch.setattr(promptfoo_provider, "resolve_pdf_id", lambda manual, url: "pdf-1")
    monkeypatch.setattr(
        promptfoo_provider,
        "call_ask_api",
        lambda base_url, pdf_id, prompt: {
            "answer": (
                "I couldn't find that in the manual. "
                "Try rephrasing or ask about a specific feature."
            ),
            "metadata": {
                "context": "Unrelated manual text.",
                "sources": [{"chunk_id": 92}],
                "request_id": "ask-2",
            },
            "completion": {},
        },
    )
    monkeypatch.setattr(
        promptfoo_provider,
        "score_rag",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("judge should not run")),
    )

    result = promptfoo_provider.call_api(
        "How do I transpose?",
        {"config": {"base_url": "http://api", "qdrant_url": "http://qdrant"}},
        {"vars": {"manual": "montage", "model_graded": True}},
    )

    assert result["output"]["metrics"] == {
        "context_relevance": 0.0,
        "context_faithfulness": 1.0,
        "answer_relevance": 0.0,
    }


def test_promptfoo_judge_flattens_chat_and_invokes_model_runner(monkeypatch) -> None:
    prompt = json.dumps(
        [
            {"role": "system", "content": "Grade faithfully."},
            {"role": "user", "content": "Return JSON."},
        ]
    )
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        return SimpleNamespace(stdout='{"pass": true}')

    monkeypatch.setattr(promptfoo_judge.subprocess, "run", fake_run)
    result = promptfoo_judge.call_api(
        prompt,
        {"config": {"model": "local-judge", "timeout_seconds": 30}},
        {},
    )

    assert observed["command"][:4] == ["docker", "model", "run", "local-judge"]
    assert "SYSTEM: Grade faithfully." in observed["command"][4]
    assert observed["kwargs"]["timeout"] == 30
    assert result == {"output": '{"pass": true}'}


def test_promptfoo_judge_parses_and_clamps_rag_scores(monkeypatch) -> None:
    monkeypatch.setattr(
        promptfoo_judge,
        "run_model",
        lambda prompt, model, timeout: (
            'Result: {"context_relevance": 1.2, '
            '"context_faithfulness": 0.75, "answer_relevance": -0.2}'
        ),
    )

    scores = promptfoo_judge.score_rag(
        "question",
        "context",
        "answer",
        "local-judge",
        30,
    )

    assert scores == {
        "context_relevance": 1.0,
        "context_faithfulness": 0.75,
        "answer_relevance": 0.0,
    }
