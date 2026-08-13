"""Promptfoo grading provider backed by the local Docker Model Runner CLI."""

import json
import subprocess
from typing import Any, Dict


def prompt_to_text(prompt: str) -> str:
    """Flatten chat-shaped grading prompts for `docker model run`."""
    try:
        parsed = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return prompt

    if not isinstance(parsed, list):
        return prompt

    messages = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "message")).upper()
        content = item.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        messages.append(f"{role}: {content}")
    return "\n\n".join(messages) or prompt


def run_model(prompt: str, model: str, timeout_seconds: float) -> str:
    result = subprocess.run(
        ["docker", "model", "run", model, prompt_to_text(prompt)],
        capture_output=True,
        check=True,
        text=True,
        timeout=timeout_seconds,
    )
    return result.stdout.strip()


def parse_score_payload(raw_output: str) -> Dict[str, float]:
    start = raw_output.find("{")
    end = raw_output.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Judge did not return JSON: {raw_output[:200]!r}")
    payload = json.loads(raw_output[start : end + 1])
    scores: Dict[str, float] = {}
    for key in ("context_relevance", "context_faithfulness", "answer_relevance"):
        value = float(payload[key])
        scores[key] = max(0.0, min(1.0, value))
    return scores


def score_rag(
    question: str,
    context: str,
    answer: str,
    model: str,
    timeout_seconds: float,
) -> Dict[str, float]:
    grading_prompt = f"""You are grading a retrieval-augmented answer.
Return only one JSON object with numeric scores from 0.0 to 1.0:
{{"context_relevance": 0.0, "context_faithfulness": 0.0, "answer_relevance": 0.0}}

Definitions:
- context_relevance: the retrieved context directly helps answer the question.
- context_faithfulness: every factual claim in the answer is supported by the context.
- answer_relevance: the answer directly addresses the question.

Question:
{question}

Retrieved context:
{context}

Answer:
{answer}

/no_think
"""
    return parse_score_payload(run_model(grading_prompt, model, timeout_seconds))


def call_api(prompt: str, options: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    del context
    config = options.get("config", {})
    model = config.get("model", "ai/qwen3.5:35B-A3B-Q4_K_M")
    timeout_seconds = float(config.get("timeout_seconds", 180))

    try:
        output = run_model(prompt, model, timeout_seconds)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"Docker Model Runner judge failed: {exc}"}
    return {"output": output}
