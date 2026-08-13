import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


DEFAULT_BASE_URL = "http://localhost:9000"
DEFAULT_DATASET_PATH = Path(__file__).with_name("basic_eval_cases.json")
DEFAULT_REFUSAL_MARKERS = ["i couldn't find that in the manual"]


def load_cases(dataset_path: Path) -> List[Dict[str, Any]]:
    with dataset_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def filter_cases(cases: List[Dict[str, Any]], manual: Optional[str]) -> List[Dict[str, Any]]:
    if not manual:
        return cases
    filtered = []
    for case in cases:
        case_manual = str(case.get("manual", "any")).lower()
        if case_manual in {"any", manual.lower()}:
            filtered.append(case)
    return filtered


def call_ask_api(base_url: str, pdf_id: str, question: str) -> Dict[str, Any]:
    response = requests.post(
        f"{base_url.rstrip('/')}/ask",
        json={"question": question, "pdf_id": pdf_id, "chat_history": []},
        stream=True,
        timeout=180,
    )
    response.raise_for_status()

    metadata: Dict[str, Any] = {}
    completion: Dict[str, Any] = {}
    answer_parts: List[str] = []

    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        payload = json.loads(raw_line)
        payload_type = payload.get("type")
        if payload_type == "metadata":
            metadata = payload
        elif payload_type == "chunk":
            answer_parts.append(payload.get("content", ""))
        elif payload_type == "complete":
            completion = payload
        elif payload_type == "error":
            raise RuntimeError(payload.get("content", "Unknown stream error"))

    return {
        "answer": "".join(answer_parts).strip(),
        "metadata": metadata,
        "completion": completion,
    }


def evaluate_case(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    answer = result["answer"]
    metadata = result.get("metadata", {})
    completion = result.get("completion", {})
    diagnostics = completion.get("diagnostics") or metadata.get("diagnostics") or {}
    sources = metadata.get("sources") or []

    answer_lower = answer.lower()
    refusal_markers = [
        marker.lower() for marker in case.get("refusal_phrases", DEFAULT_REFUSAL_MARKERS)
    ]
    expected_behavior = case.get("expected_behavior")

    passed = True
    reasons: List[str] = []

    if expected_behavior == "refuse":
        if not any(marker in answer_lower for marker in refusal_markers):
            passed = False
            reasons.append("Expected refusal phrase not found in answer")
    elif expected_behavior == "answer":
        if any(marker in answer_lower for marker in refusal_markers):
            passed = False
            reasons.append("Assistant refused instead of answering")
        if case.get("require_sources") and not sources:
            passed = False
            reasons.append("No supporting sources returned")
        expected_phrases = [
            phrase.lower()
            for phrase in case.get("expected_strings", case.get("expected_phrases", []))
        ]
        for phrase in expected_phrases:
            if phrase not in answer_lower:
                passed = False
                reasons.append(f"Missing expected phrase: {phrase}")

    return {
        "id": case.get("id"),
        "question": case.get("question"),
        "passed": passed,
        "reasons": reasons,
        "request_id": metadata.get("request_id") or completion.get("request_id"),
        "failure_category": completion.get("failure_category") or metadata.get("failure_category"),
        "source_count": len(sources),
        "total_latency_ms": diagnostics.get("stage_timings_ms", {}).get("total"),
        "token_usage": diagnostics.get("token_usage", {}),
        "answer_preview": answer[:240],
    }


def print_result(result: Dict[str, Any]) -> None:
    status = "PASS" if result["passed"] else "FAIL"
    print(f"[{status}] {result['id']}")
    print(f"  question: {result['question']}")
    print(f"  request_id: {result['request_id']}")
    print(f"  failure_category: {result['failure_category']}")
    print(f"  source_count: {result['source_count']}")
    print(f"  total_latency_ms: {result['total_latency_ms']}")
    print(f"  token_usage: {json.dumps(result['token_usage'], sort_keys=True)}")
    print(f"  answer_preview: {result['answer_preview']}")
    if result["reasons"]:
        for reason in result["reasons"]:
            print(f"  reason: {reason}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a tiny live eval against the /ask API")
    parser.add_argument("--pdf-id", required=True, help="The uploaded PDF collection ID to evaluate")
    parser.add_argument(
        "--manual",
        choices=["fantom", "montage"],
        help="Filter starter cases to one manual family",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base URL for the running API")
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="Path to the JSON eval dataset",
    )
    args = parser.parse_args()

    cases = load_cases(Path(args.dataset))
    selected_cases = filter_cases(cases, args.manual)

    if not selected_cases:
        print("No eval cases matched the selected manual filter.", file=sys.stderr)
        return 1

    results = []
    for case in selected_cases:
        try:
            api_result = call_ask_api(args.base_url, args.pdf_id, case["question"])
            result = evaluate_case(case, api_result)
        except Exception as exc:
            result = {
                "id": case.get("id"),
                "question": case.get("question"),
                "passed": False,
                "reasons": [f"Eval request failed: {str(exc)}"],
                "request_id": None,
                "failure_category": "eval_request_failure",
                "source_count": 0,
                "total_latency_ms": None,
                "token_usage": {},
                "answer_preview": "",
            }
        results.append(result)
        print_result(result)

    passed_count = sum(1 for result in results if result["passed"])
    print(f"Summary: {passed_count}/{len(results)} cases passed")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
