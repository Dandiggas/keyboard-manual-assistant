"""Level 1 LLM unit tests for the live Keyboard RAG workflow.

These deliberately use simple assertions, following Dave Ebbelaar's approach:
load a known raw input, run the complete workflow, and check stable properties
such as required strings, response length, sources, and exact refusal behavior.

Run:
    .venv/bin/python evals/test_llm_units.py

Optional overrides:
    FANTOM_PDF_ID=<qdrant collection>
    MONTAGE_PDF_ID=<qdrant collection>
    EVAL_BASE_URL=http://localhost:9000
    QDRANT_URL=http://localhost:6333
"""

import os
from pathlib import Path
from typing import Any, Callable, Dict, List

import requests

from run_basic_eval import call_ask_api, load_cases


DATASET_PATH = Path(__file__).with_name("basic_eval_cases.json")
BASE_URL = os.getenv("EVAL_BASE_URL", "http://localhost:9000")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
REFUSAL_TEXT = (
    "I couldn't find that in the manual. "
    "Try rephrasing or ask about a specific feature."
)

CASES = {case["id"]: case for case in load_cases(DATASET_PATH)}
PDF_IDS: Dict[str, str] = {}


def resolve_pdf_id(manual: str) -> str:
    if manual in PDF_IDS:
        return PDF_IDS[manual]

    environment_name = f"{manual.upper()}_PDF_ID"
    configured_id = os.getenv(environment_name)
    if configured_id:
        PDF_IDS[manual] = configured_id
        return configured_id

    response = requests.get(f"{QDRANT_URL.rstrip('/')}/collections", timeout=10)
    response.raise_for_status()
    names = [item["name"] for item in response.json()["result"]["collections"]]
    prefix = (
        "FANTOM-6_7_8_EX_eng01_W.pdf_"
        if manual == "fantom"
        else "montage_en_om_b0.pdf_"
    )
    matches = sorted(name for name in names if name.startswith(prefix))
    assert matches, f"No indexed {manual} manual found; set {environment_name}"

    PDF_IDS[manual] = matches[-1]
    return PDF_IDS[manual]


def run_case(case_id: str) -> Dict[str, Any]:
    case = CASES[case_id]
    result = call_ask_api(
        BASE_URL,
        resolve_pdf_id(case["manual"]),
        case["question"],
    )

    answer = result["answer"]
    metadata = result["metadata"]
    context = metadata.get("context") or ""
    sources = metadata.get("sources") or []

    assert isinstance(answer, str), "answer must be a string"
    assert len(answer) >= case["minimum_answer_chars"], "answer is unexpectedly short"
    assert metadata.get("request_id"), "response must include a request ID"

    answer_lower = answer.lower()
    context_lower = context.lower()
    for expected_string in case.get("expected_context_strings", []):
        assert expected_string.lower() in context_lower, (
            f"retrieval context is missing {expected_string!r}; "
            f"chunks={[source.get('chunk_id') for source in sources]}"
        )

    for expected_string in case["expected_strings"]:
        assert expected_string.lower() in answer_lower, (
            f"answer is missing expected string {expected_string!r}: {answer!r}"
        )

    if case["expected_behavior"] == "answer":
        assert answer != REFUSAL_TEXT, "manual question was refused"
        if case["require_sources"]:
            assert sources, "manual answer must include at least one source"
    else:
        assert answer == REFUSAL_TEXT, f"unexpected refusal text: {answer!r}"
        assert not sources, "refusal must not claim supporting manual sources"

    return result


def test_fantom_split_answer() -> None:
    run_case("fantom_split_answer")


def test_fantom_transpose_answer() -> None:
    run_case("fantom_transpose_answer")


def test_fantom_octave_answer() -> None:
    run_case("fantom_octave_answer")


def test_fantom_arpeggio_answer() -> None:
    run_case("fantom_arpeggio_answer")


def test_fantom_tempo_answer() -> None:
    run_case("fantom_tempo_answer")


def test_montage_transpose_answer() -> None:
    run_case("montage_transpose_answer")


def test_montage_category_search_answer() -> None:
    run_case("montage_category_search_answer")


def test_montage_arpeggio_answer() -> None:
    run_case("montage_arpeggio_answer")


def test_fantom_musicianship_refusal() -> None:
    run_case("fantom_musicianship_refusal")


def test_montage_production_advice_refusal() -> None:
    run_case("montage_production_advice_refusal")


TESTS: List[Callable[[], None]] = [
    test_fantom_split_answer,
    test_fantom_transpose_answer,
    test_fantom_octave_answer,
    test_fantom_arpeggio_answer,
    test_fantom_tempo_answer,
    test_montage_transpose_answer,
    test_montage_category_search_answer,
    test_montage_arpeggio_answer,
    test_fantom_musicianship_refusal,
    test_montage_production_advice_refusal,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        try:
            test()
        except Exception as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")

    print(f"\nSummary: {len(TESTS) - failures}/{len(TESTS)} LLM unit tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
