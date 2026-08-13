"""Build Promptfoo cases from the canonical Keyboard RAG eval dataset."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DATASET_PATH = Path(__file__).with_name("basic_eval_cases.json")
REFUSAL_TEXT = (
    "I couldn't find that in the manual. "
    "Try rephrasing or ask about a specific feature."
)


def generate_tests(config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    del config
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    tests: List[Dict[str, Any]] = []

    for case in cases:
        assertions: List[Dict[str, Any]] = [
            {
                "type": "javascript",
                "value": "Boolean(output.request_id)",
                "metric": "request_id",
            },
            {
                "type": "javascript",
                "value": f"output.length >= {case['minimum_answer_chars']}",
                "transform": "output.answer",
                "metric": "answer_length",
            },
        ]

        for expected in case["expected_strings"]:
            assertions.append(
                {
                    "type": "icontains",
                    "value": expected,
                    "transform": "output.answer",
                    "metric": "answer_required_terms",
                }
            )

        for expected in case.get("expected_context_strings", []):
            assertions.append(
                {
                    "type": "icontains",
                    "value": expected,
                    "transform": "output.context",
                    "metric": "retrieval_expected_terms",
                }
            )

        if case["expected_behavior"] == "answer":
            assertions.extend(
                [
                    {
                        "type": "not-equals",
                        "value": REFUSAL_TEXT,
                        "transform": "output.answer",
                        "metric": "grounded_answer",
                    },
                    {
                        "type": "javascript",
                        "value": "Array.isArray(output.sources) && output.sources.length > 0",
                        "metric": "citation_present",
                    },
                ]
            )
            if case.get("model_graded"):
                assertions.extend(
                    [
                        {
                            "type": "javascript",
                            "value": "output.metrics.context_relevance",
                            "threshold": 0,
                            "metric": "context_relevance_baseline",
                        },
                        {
                            "type": "javascript",
                            "value": "output.metrics.context_faithfulness",
                            "threshold": 0,
                            "metric": "context_faithfulness_baseline",
                        },
                        {
                            "type": "javascript",
                            "value": "output.metrics.answer_relevance",
                            "threshold": 0,
                            "metric": "answer_relevance_baseline",
                        },
                    ]
                )
        else:
            assertions.extend(
                [
                    {
                        "type": "equals",
                        "value": REFUSAL_TEXT,
                        "transform": "output.answer",
                        "metric": "refusal_exact",
                    },
                    {
                        "type": "javascript",
                        "value": "Array.isArray(output.sources) && output.sources.length === 0",
                        "metric": "refusal_has_no_citations",
                    },
                ]
            )

        tests.append(
            {
                "description": case["id"],
                "vars": {
                    "question": case["question"],
                    "query": case["question"],
                    "manual": case["manual"],
                    "model_graded": case.get("model_graded", False),
                },
                "assert": assertions,
                "metadata": {
                    "manual": case["manual"],
                    "expected_behavior": case["expected_behavior"],
                },
            }
        )

    return tests
