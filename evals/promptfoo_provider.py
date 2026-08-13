"""Promptfoo provider for the live Keyboard Manual Assistant API."""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests


EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))

from run_basic_eval import call_ask_api  # noqa: E402
from promptfoo_judge import score_rag  # noqa: E402


MANUAL_COLLECTION_PREFIXES = {
    "fantom": "FANTOM-6_7_8_EX_eng01_W.pdf_",
    "montage": "montage_en_om_b0.pdf_",
}
PDF_IDS: Dict[str, str] = {}


def resolve_pdf_id(manual: str, qdrant_url: str) -> str:
    environment_name = f"{manual.upper()}_PDF_ID"
    configured_id = os.getenv(environment_name)
    if configured_id:
        return configured_id
    if manual in PDF_IDS:
        return PDF_IDS[manual]

    prefix = MANUAL_COLLECTION_PREFIXES.get(manual)
    if prefix is None:
        raise ValueError(f"Unsupported manual: {manual}")

    response = requests.get(f"{qdrant_url.rstrip('/')}/collections", timeout=10)
    response.raise_for_status()
    names = [item["name"] for item in response.json()["result"]["collections"]]
    matches = sorted(name for name in names if name.startswith(prefix))
    if not matches:
        raise RuntimeError(
            f"No indexed {manual} manual found; set {environment_name}"
        )

    PDF_IDS[manual] = matches[-1]
    return PDF_IDS[manual]


def call_api(prompt: str, options: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    config = options.get("config", {})
    variables = context.get("vars", {})
    manual = variables.get("manual")
    base_url = config.get("base_url", "http://localhost:9000")
    qdrant_url = config.get("qdrant_url", "http://localhost:6333")

    started = time.perf_counter()
    try:
        result = call_ask_api(
            base_url,
            resolve_pdf_id(manual, qdrant_url),
            prompt,
        )
    except Exception as exc:
        return {"error": str(exc)}

    metadata = result.get("metadata") or {}
    completion = result.get("completion") or {}
    diagnostics = completion.get("diagnostics") or metadata.get("diagnostics") or {}
    token_usage = diagnostics.get("token_usage") or {}

    output: Dict[str, Any] = {
            "answer": result.get("answer", ""),
            "context": metadata.get("context", ""),
            "sources": metadata.get("sources") or [],
            "rejected_sources": metadata.get("rejected_sources") or [],
            "request_id": metadata.get("request_id") or completion.get("request_id"),
            "failure_category": (
                completion.get("failure_category")
                or metadata.get("failure_category")
            ),
    }
    if variables.get("model_graded") and output["answer"] != (
        "I couldn't find that in the manual. "
        "Try rephrasing or ask about a specific feature."
    ):
        try:
            output["metrics"] = score_rag(
                question=prompt,
                context=output["context"],
                answer=output["answer"],
                model=config.get("judge_model", "ai/qwen3.5:35B-A3B-Q4_K_M"),
                timeout_seconds=float(config.get("judge_timeout_seconds", 180)),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            output["metrics_error"] = str(exc)
    elif variables.get("model_graded"):
        output["metrics"] = {
            "context_relevance": 0.0,
            "context_faithfulness": 1.0,
            "answer_relevance": 0.0,
        }

    provider_result: Dict[str, Any] = {
        "output": output,
        "latencyMs": round((time.perf_counter() - started) * 1000),
    }
    if token_usage:
        provider_result["tokenUsage"] = {
            "prompt": token_usage.get("prompt_tokens", 0),
            "completion": token_usage.get("output_tokens", 0),
            "total": token_usage.get("total_estimated_tokens", 0),
        }
    return provider_result
