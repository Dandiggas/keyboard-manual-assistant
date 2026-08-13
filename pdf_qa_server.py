import json
from contextlib import contextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
import anyio.to_thread
from fastapi import Form
from pydantic import BaseModel
from typing import Any, Dict, Iterator, List, NoReturn, Optional, Tuple
import requests
import os
import re
import time
import logging
import sys
from PyPDF2 import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from langchain_text_splitters import TokenTextSplitter
import aiohttp
from fastapi.middleware.cors import CORSMiddleware
try:
    from langfuse import Langfuse
except ImportError:  # pragma: no cover - dependency installed via requirements at runtime
    Langfuse = None  # type: ignore[assignment]
import tiktoken
import uuid

# Configure logging to write to stdout immediately
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Force flush stdout
reconfigure_stdout = getattr(sys.stdout, "reconfigure", None)
if callable(reconfigure_stdout):
    reconfigure_stdout(line_buffering=True)

app = FastAPI(title="PDF QA Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        # In a production setting, this should be mapped to only the production host
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
qdrant_client = QdrantClient(
    host=os.getenv("QDRANT_HOST", "localhost"),
    port=int(os.getenv("QDRANT_PORT", "6333")),
)
EMBEDDINGS_SERVICE_URL = os.getenv("EMBEDDINGS_SERVICE_URL", "http://localhost:8080")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", "http://localhost:12434/engines/v1"
).rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "ai/qwen3.5:35B-A3B-Q4_K_M")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 512
RETRIEVAL_LIMIT = 2
RETRIEVAL_CANDIDATE_LIMIT = max(
    RETRIEVAL_LIMIT, int(os.getenv("RETRIEVAL_CANDIDATE_LIMIT", "20"))
)
# Cosine similarity floor for retrieved chunks. Below it, the request refuses
# deterministically instead of trusting the LLM to notice weak evidence.
# Set to 0 to disable (pre-guardrail behavior, useful for before/after evals).
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.35"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
REFUSAL_MESSAGE = (
    "I couldn't find that in the manual. Try rephrasing or ask about a specific feature."
)
TOKEN_ENCODING_NAME = "cl100k_base"
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_BASE_URL = os.getenv("LANGFUSE_BASE_URL")
LANGFUSE_TRACING_ENVIRONMENT = os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "local")
LANGFUSE_RELEASE = os.getenv("LANGFUSE_RELEASE", "keyboard-manual-assistant")

FAILURE_INVALID_INPUT = "invalid_input"
FAILURE_PDF_PARSE = "pdf_parse_failure"
FAILURE_EMBEDDING = "embedding_failure"
FAILURE_VECTOR_STORE = "vector_store_failure"
FAILURE_RETRIEVAL_MISS = "retrieval_miss"
FAILURE_WRONG_DOCUMENT = "wrong_document"
FAILURE_LLM_TIMEOUT = "llm_timeout"
FAILURE_LLM_SERVICE = "llm_service_failure"
FAILURE_STREAMING = "streaming_failure"
FAILURE_UNKNOWN = "unknown"


def get_token_encoding():
    try:
        return tiktoken.encoding_for_model(LLM_MODEL)
    except KeyError:
        return tiktoken.get_encoding(TOKEN_ENCODING_NAME)


TOKEN_ENCODING = get_token_encoding()


def init_langfuse_client() -> Optional[Any]:
    if Langfuse is None:
        return None
    if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return None

    try:
        return Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            base_url=LANGFUSE_BASE_URL,
            environment=LANGFUSE_TRACING_ENVIRONMENT,
            release=LANGFUSE_RELEASE,
        )
    except Exception as exc:
        logger.warning("Langfuse initialization failed: %s", exc)
        return None


langfuse_client = init_langfuse_client()


def generate_request_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def safe_temp_path(filename: str) -> str:
    """Client filenames are untrusted: strip any path components so
    '../../etc/foo.pdf' cannot escape /tmp, and prefix a UUID so concurrent
    uploads of the same name never collide."""
    base = os.path.basename(filename.replace("\\", "/")) or "upload.pdf"
    return f"/tmp/{uuid.uuid4().hex[:12]}_{base}"


def partition_results_by_score(
    results: List[Any], min_score: float
) -> Tuple[List[Any], List[Any]]:
    """Split retrieval results into (kept, rejected) around the similarity floor.
    Results without a score are kept (fail open) so a Qdrant version that omits
    scores never silently refuses everything."""
    if min_score <= 0:  # guardrail disabled: keep everything, incl. negative cosines
        return list(results), []
    kept: List[Any] = []
    rejected: List[Any] = []
    for result in results:
        score = getattr(result, "score", None)
        if score is not None and float(score) < min_score:
            rejected.append(result)
        else:
            kept.append(result)
    return kept, rejected


def search_qdrant_points(
    client: Any, collection_name: str, query_vector: List[float], limit: int
) -> List[Any]:
    """Search Qdrant across the current and legacy Python client APIs."""
    query_points = getattr(client, "query_points", None)
    if callable(query_points):
        response = query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
        )
        return list(response.points)

    legacy_search = getattr(client, "search")
    return list(
        legacy_search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
        )
    )


def log_event(log_method, event: str, request_id: str, **fields: Any) -> None:
    payload = {"event": event, "request_id": request_id, **fields}
    log_method(json.dumps(payload, default=str, sort_keys=True))


def build_error_detail(
    message: str, request_id: str, failure_category: str
) -> Dict[str, str]:
    return {
        "message": message,
        "request_id": request_id,
        "failure_category": failure_category,
    }


def raise_http_error(
    status_code: int, message: str, request_id: str, failure_category: str
) -> NoReturn:
    raise HTTPException(
        status_code=status_code,
        detail=build_error_detail(message, request_id, failure_category),
    )


def extract_error_message(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            return str(detail.get("message", "Request failed"))
        return str(detail)
    return str(exc)


def classify_exception(exc: Exception, stage: Optional[str] = None) -> str:
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            failure_category = detail.get("failure_category")
            if failure_category:
                return str(failure_category)
        message = str(detail)
    else:
        message = str(exc)

    lowered_message = message.lower()
    if "must be a pdf" in lowered_message or "question is required" in lowered_message:
        return FAILURE_INVALID_INPUT
    if stage == "pdf_parse" or "pdf processing" in lowered_message:
        return FAILURE_PDF_PARSE
    if "pycryptodome" in lowered_message or "extract" in lowered_message:
        return FAILURE_PDF_PARSE
    if "embedding" in lowered_message:
        return FAILURE_EMBEDDING
    if "collection" in lowered_message and "not found" in lowered_message:
        return FAILURE_WRONG_DOCUMENT
    if stage == "retrieval" and "not found" in lowered_message:
        return FAILURE_WRONG_DOCUMENT
    if "qdrant" in lowered_message or "vector" in lowered_message:
        return FAILURE_VECTOR_STORE
    if "timeout" in lowered_message:
        return FAILURE_LLM_TIMEOUT
    if stage == "llm_generation" or "llm" in lowered_message or "localai" in lowered_message:
        return FAILURE_LLM_SERVICE
    if "stream" in lowered_message:
        return FAILURE_STREAMING
    return FAILURE_UNKNOWN


@contextmanager
def track_stage(
    stage_timings: Dict[str, float],
    request_id: str,
    stage: str,
    *,
    accumulate: bool = False,
    **fields: Any,
) -> Iterator[None]:
    stage_start = time.perf_counter()
    log_event(
        logger.info,
        "stage_started",
        request_id,
        stage=stage,
        status="started",
        **fields,
    )
    try:
        yield
    except Exception as exc:
        duration_ms = round((time.perf_counter() - stage_start) * 1000, 2)
        if accumulate:
            stage_timings[stage] = round(stage_timings.get(stage, 0.0) + duration_ms, 2)
        else:
            stage_timings[stage] = duration_ms
        log_event(
            logger.error,
            "stage_failed",
            request_id,
            stage=stage,
            status="failed",
            duration_ms=duration_ms,
            failure_category=classify_exception(exc, stage),
            error=extract_error_message(exc),
            **fields,
        )
        raise
    else:
        duration_ms = round((time.perf_counter() - stage_start) * 1000, 2)
        if accumulate:
            stage_timings[stage] = round(stage_timings.get(stage, 0.0) + duration_ms, 2)
        else:
            stage_timings[stage] = duration_ms
        log_event(
            logger.info,
            "stage_completed",
            request_id,
            stage=stage,
            status="completed",
            duration_ms=duration_ms,
            **fields,
        )


def finalize_request_timing(
    stage_timings: Dict[str, float], request_start: float
) -> Dict[str, float]:
    stage_timings["total"] = round((time.perf_counter() - request_start) * 1000, 2)
    return stage_timings


def build_diagnostics(
    request_id: str, stage_timings: Dict[str, float], **fields: Any
) -> Dict[str, Any]:
    diagnostics: Dict[str, Any] = {
        "request_id": request_id,
        "stage_timings_ms": dict(stage_timings),
    }
    diagnostics.update({key: value for key, value in fields.items() if value is not None})
    return diagnostics


def normalize_payload(payload: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    payload_dict = payload or {}
    text = str(payload_dict.get("text") or "")
    metadata = payload_dict.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {"raw": metadata}
    return text, metadata


def build_stream_error_payload(
    exc: Exception, request_id: str, langfuse_trace_url: Optional[str] = None
) -> Dict[str, Any]:
    payload = {
        "type": "error",
        "content": extract_error_message(exc),
        "request_id": request_id,
        "failure_category": classify_exception(exc),
    }
    if langfuse_trace_url:
        payload["langfuse_trace_url"] = langfuse_trace_url
    return payload


@contextmanager
def optional_langfuse_observation(
    *,
    name: str,
    as_type: str = "span",
    input: Optional[Any] = None,
    output: Optional[Any] = None,
    metadata: Optional[Any] = None,
    model: Optional[str] = None,
    model_parameters: Optional[Dict[str, Any]] = None,
    usage_details: Optional[Dict[str, int]] = None,
    status_message: Optional[str] = None,
) -> Iterator[Optional[Any]]:
    if langfuse_client is None:
        yield None
        return

    try:
        observation_context = langfuse_client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=input,
            output=output,
            metadata=metadata,
            model=model,
            model_parameters=model_parameters,
            usage_details=usage_details,
            status_message=status_message,
        )
    except Exception as exc:
        logger.warning("Langfuse observation start failed for %s: %s", name, exc)
        yield None
        return

    with observation_context as observation:
        yield observation


def safe_langfuse_update(observation: Optional[Any], **kwargs: Any) -> None:
    if observation is None:
        return
    try:
        observation.update(**kwargs)
    except Exception as exc:
        logger.warning("Langfuse observation update failed: %s", exc)


def get_langfuse_trace_url() -> Optional[str]:
    if langfuse_client is None:
        return None
    try:
        return langfuse_client.get_trace_url()
    except Exception as exc:
        logger.warning("Langfuse trace URL lookup failed: %s", exc)
        return None


def sanitize_session_id(session_id: Optional[str]) -> Optional[str]:
    """Session ids come from the client: keep them boring (charset + length cap)."""
    if not session_id:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", session_id)[:64]
    return cleaned or None


def safe_langfuse_set_session(session_id: Optional[str]) -> None:
    """Stamp the current trace with a session id so Langfuse's Sessions view
    groups a whole sitting (upload + every question) as one run.

    Langfuse SDK v4 is OpenTelemetry-based: session is a span attribute
    (langfuse.session.id) on the trace's root span, not a client method.
    Call this INSIDE the root observation context."""
    cleaned = sanitize_session_id(session_id)
    if langfuse_client is None or not cleaned:
        return
    try:
        from opentelemetry import trace as otel_trace

        otel_trace.get_current_span().set_attribute("langfuse.session.id", cleaned)
    except Exception as exc:
        logger.warning("Langfuse session stamp failed: %s", exc)


def safe_langfuse_flush() -> None:
    if langfuse_client is None:
        return
    try:
        langfuse_client.flush()
    except Exception as exc:
        logger.warning("Langfuse flush failed: %s", exc)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(TOKEN_ENCODING.encode(text, disallowed_special=()))


def build_token_usage(question: str, context: str, prompt: str) -> Dict[str, int]:
    question_tokens = count_tokens(question)
    context_tokens = count_tokens(context)
    prompt_tokens = count_tokens(prompt)
    return {
        "question_tokens": question_tokens,
        "context_tokens": context_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tokens": 0,
        "total_estimated_tokens": prompt_tokens,
    }


def update_output_token_usage(token_usage: Dict[str, int], output_text: str) -> Dict[str, int]:
    output_tokens = count_tokens(output_text)
    updated = dict(token_usage)
    updated["output_tokens"] = output_tokens
    updated["total_estimated_tokens"] = updated["prompt_tokens"] + output_tokens
    return updated


QUESTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "for",
    "how",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "use",
    "what",
    "with",
    "you",
    "your",
}

# These words occur throughout keyboard manuals and add little precision to a
# lexical rerank. They remain available as a fallback when a query has no more
# specific term.
GENERIC_RETRIEVAL_TERMS = {
    "button",
    "buttons",
    "change",
    "keyboard",
    "manual",
    "play",
    "select",
    "setting",
    "settings",
}


def extract_query_keywords(question: str) -> List[str]:
    keywords: List[str] = []
    for token in re.findall(r"[a-z0-9]+", question.lower()):
        if len(token) < 4 or token in QUESTION_STOPWORDS:
            continue
        if token not in keywords:
            keywords.append(token)
    return keywords


def rerank_retrieval_results(
    question: str, results: List[Any], limit: int = RETRIEVAL_LIMIT
) -> List[Any]:
    """Promote chunks containing specific query terms, preserving dense order on ties."""
    if limit <= 0 or not results:
        return []

    query_keywords = extract_query_keywords(question)
    specific_terms = [
        keyword
        for keyword in query_keywords
        if keyword not in GENERIC_RETRIEVAL_TERMS
    ]
    rerank_terms = specific_terms or query_keywords

    def lexical_match_count(result: Any) -> int:
        chunk_text, _ = normalize_payload(getattr(result, "payload", {}))
        chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk_text.lower()))
        return sum(term in chunk_tokens for term in rerank_terms)

    ranked = sorted(
        enumerate(results),
        key=lambda item: (-lexical_match_count(item[1]), item[0]),
    )
    return [result for _, result in ranked[:limit]]


def build_chunk_preview(
    question: str, chunk_text: str, preview_width: int = 320, leading_context: int = 120
) -> Dict[str, Any]:
    lowered_chunk = chunk_text.lower()
    for keyword in extract_query_keywords(question):
        match_index = lowered_chunk.find(keyword)
        if match_index == -1:
            continue

        start = max(0, match_index - leading_context)
        end = min(len(chunk_text), match_index + preview_width)
        preview = chunk_text[start:end].strip()
        if start > 0:
            preview = f"...{preview}"
        if end < len(chunk_text):
            preview = f"{preview}..."

        return {
            "preview": preview,
            "preview_source": "keyword_match",
            "matched_keyword": keyword,
        }

    preview = chunk_text[:preview_width].strip()
    if len(chunk_text) > preview_width:
        preview = f"{preview}..."

    return {
        "preview": preview,
        "preview_source": "chunk_start",
        "matched_keyword": None,
    }


def build_source_payloads(question: str, results: List[Any]) -> List[Dict[str, Any]]:
    source_payloads: List[Dict[str, Any]] = []
    for result in results:
        chunk_text, metadata = normalize_payload(result.payload)
        preview_data = build_chunk_preview(question, chunk_text)
        source_record: Dict[str, Any] = {
            "chunk_id": metadata.get("chunk_id"),
            "source_file": metadata.get("source_file"),
            "page_count": metadata.get("page_count"),
            "preview": preview_data["preview"],
            "preview_source": preview_data["preview_source"],
            "matched_keyword": preview_data["matched_keyword"],
            "chunk_chars": len(chunk_text),
            "chunk_tokens": count_tokens(chunk_text),
        }
        if getattr(result, "score", None) is not None:
            source_record["score"] = round(float(result.score), 4)
        source_payloads.append(source_record)

    return source_payloads


def build_langfuse_usage_details(token_usage: Dict[str, int]) -> Dict[str, int]:
    return {
        "prompt_tokens": token_usage.get("prompt_tokens", 0),
        "completion_tokens": token_usage.get("output_tokens", 0),
        "total_tokens": token_usage.get("total_estimated_tokens", 0),
    }


class QuestionRequest(BaseModel):
    question: str
    pdf_id: Optional[str] = None
    session_id: Optional[str] = None


def build_system_prompt(context: str) -> str:
    system_content = (
        "You are a keyboard manual assistant. You answer questions about keyboards "
        "using ONLY the manual excerpts provided below. "
        "Rules:\n"
        "- If the answer is in the excerpts, give a clear, specific answer. "
        "Include key names, shortcuts, or steps exactly as written in the manual.\n"
        "- If the excerpts don't contain the answer, say: "
        "\"I couldn't find that in the manual. Try rephrasing or ask about a specific feature.\"\n"
        "- Never guess or use general keyboard knowledge. Only use what the manual says.\n"
        "- For how-to questions, give step-by-step instructions.\n"
        "- Keep answers concise — no filler, no preamble."
    )
    if context:
        system_content += f"\n\n--- MANUAL EXCERPTS ---\n{context}\n--- END EXCERPTS ---"
    return system_content


def build_llm_messages(question: str, context: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt(context)},
        {"role": "user", "content": question},
    ]


def build_llm_request(question: str, context: str) -> Dict[str, Any]:
    return {
        "model": LLM_MODEL,
        "messages": build_llm_messages(question, context),
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": LLM_TEMPERATURE,
        "stream": True,
        "max_tokens": LLM_MAX_TOKENS,
    }


def build_formatted_prompt(question: str, context: str) -> str:
    """Plain-text representation used only for estimated prompt token counts."""
    return "\n\n".join(
        f"{message['role']}: {message['content']}"
        for message in build_llm_messages(question, context)
    )


def extract_stream_content(chunk: Dict[str, Any]) -> str:
    """Extract text from OpenAI-compatible chat streaming and fallback payloads."""
    choices = chunk.get("choices") or []
    if not choices:
        return ""

    choice = choices[0]
    delta = choice.get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str):
        return content

    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content

    legacy_text = choice.get("text")
    return legacy_text if isinstance(legacy_text, str) else ""


def process_pdf(file_path: str, request_id: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from PDF using PyPDF2."""
    try:
        reader = PdfReader(file_path)
        text = ""

        log_event(
            logger.info,
            "pdf_loaded",
            request_id,
            stage="pdf_parse",
            page_count=len(reader.pages),
            status="started",
        )

        # Extract text from each page
        for i, page in enumerate(reader.pages):
            extracted_text = page.extract_text() or ""
            text += extracted_text + "\n\n"

        if not text.strip():
            raise_http_error(
                status_code=500,
                message="No text could be extracted from the PDF",
                request_id=request_id,
                failure_category=FAILURE_PDF_PARSE,
            )

        return text, {"page_count": len(reader.pages)}

    except HTTPException:
        raise
    except Exception as exc:
        raise_http_error(
            status_code=500,
            message=f"PDF processing error: {str(exc)}",
            request_id=request_id,
            failure_category=FAILURE_PDF_PARSE,
        )


def get_embedding(text: str, request_id: str) -> List[float]:
    try:
        response = requests.post(
            f"{EMBEDDINGS_SERVICE_URL}/embed", json={"text": text}, timeout=60
        )
    except requests.RequestException as exc:
        raise_http_error(
            status_code=500,
            message=f"Embedding service error: {str(exc)}",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )

    if response.status_code != 200:
        raise_http_error(
            status_code=500,
            message="Embedding service error",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )

    try:
        return response.json()
    except ValueError as exc:
        raise_http_error(
            status_code=500,
            message=f"Embedding service returned invalid JSON: {str(exc)}",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )


def get_embeddings_batch(texts: List[str], request_id: str) -> List[List[float]]:
    try:
        response = requests.post(
            f"{EMBEDDINGS_SERVICE_URL}/embed_batch",
            json={"texts": texts},
            timeout=120,
        )
    except requests.RequestException as exc:
        raise_http_error(
            status_code=500,
            message=f"Embedding service error: {str(exc)}",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )

    if response.status_code != 200:
        raise_http_error(
            status_code=500,
            message="Embedding service error",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )

    try:
        return response.json()
    except ValueError as exc:
        raise_http_error(
            status_code=500,
            message=f"Embedding service returned invalid JSON: {str(exc)}",
            request_id=request_id,
            failure_category=FAILURE_EMBEDDING,
        )


def setup_collection(collection_name: str, vector_size: int, request_id: str) -> None:
    try:
        qdrant_client.get_collection(collection_name)
        log_event(
            logger.info,
            "collection_exists",
            request_id,
            stage="vector_upsert",
            collection_name=collection_name,
            status="completed",
        )
    except Exception:
        log_event(
            logger.info,
            "collection_creating",
            request_id,
            stage="vector_upsert",
            collection_name=collection_name,
            vector_size=vector_size,
            status="started",
        )
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        log_event(
            logger.info,
            "collection_created",
            request_id,
            stage="vector_upsert",
            collection_name=collection_name,
            status="completed",
        )


async def query_llm(
    prompt: str, context: str, request_id: str, stage_timings: Dict[str, float]
):
    data = build_llm_request(prompt, context)

    with track_stage(
        stage_timings,
        request_id,
        "llm_generation",
        model=LLM_MODEL,
        prompt_chars=len(prompt),
        context_chars=len(context),
    ):
        timeout = aiohttp.ClientTimeout(total=LLM_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{LLM_BASE_URL}/chat/completions", json=data
            ) as response:
                if response.status != 200:
                    raise_http_error(
                        status_code=500,
                        message=f"LLM service error: {response.status}",
                        request_id=request_id,
                        failure_category=FAILURE_LLM_SERVICE,
                    )

                # Process the streaming response
                async for line in response.content:
                    line = line.decode("utf-8").strip()

                    # Skip empty lines
                    if not line:
                        continue

                    # Handle SSE format
                    if line.startswith("data: "):
                        line = line[6:]

                    # Skip end marker
                    if line == "[DONE]":
                        continue

                    try:
                        chunk = json.loads(line)
                        content = extract_stream_content(chunk)
                        if content:
                            yield content

                    except json.JSONDecodeError:
                        log_event(
                            logger.warning,
                            "llm_chunk_parse_failed",
                            request_id,
                            stage="llm_generation",
                            status="degraded",
                            raw_chunk=line,
                        )
                        continue


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...), session_id: Optional[str] = Form(None)):
    # Sync handler on purpose: FastAPI runs it in the threadpool, so the
    # blocking work below (PyPDF2, requests to the embedder, sync Qdrant
    # client) cannot stall the event loop for concurrent requests.
    request_id = generate_request_id("upload")
    request_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}
    filename = file.filename or "upload.pdf"
    langfuse_trace_url: Optional[str] = None

    log_event(
        logger.info,
        "request_started",
        request_id,
        route="/upload",
        filename=filename,
        status="started",
    )

    if not filename.lower().endswith(".pdf"):
        error = HTTPException(
            status_code=400,
            detail=build_error_detail(
                "File must be a PDF", request_id, FAILURE_INVALID_INPUT
            ),
        )
        finalize_request_timing(stage_timings, request_start)
        log_event(
            logger.error,
            "request_failed",
            request_id,
            route="/upload",
            filename=filename,
            status="failed",
            duration_ms=stage_timings["total"],
            failure_category=FAILURE_INVALID_INPUT,
            error="File must be a PDF",
        )
        raise error

    temp_path = safe_temp_path(filename)
    try:
        with optional_langfuse_observation(
            name="upload-pdf",
            as_type="chain",
            input={"filename": filename},
            metadata={"request_id": request_id},
        ) as upload_observation:
            safe_langfuse_set_session(session_id)
            langfuse_trace_url = get_langfuse_trace_url()

            with track_stage(stage_timings, request_id, "save_upload", filename=filename):
                with open(temp_path, "wb") as temp_file:
                    content = file.file.read()
                    temp_file.write(content)

            with track_stage(stage_timings, request_id, "pdf_parse", filename=filename):
                with optional_langfuse_observation(
                    name="parse-pdf",
                    as_type="span",
                    input={"filename": filename},
                    metadata={"request_id": request_id},
                ) as parse_observation:
                    text, processing_stats = process_pdf(temp_path, request_id)
                    safe_langfuse_update(
                        parse_observation,
                        output={"page_count": processing_stats["page_count"]},
                    )

            with track_stage(
                stage_timings,
                request_id,
                "chunking",
                filename=filename,
                page_count=processing_stats["page_count"],
            ):
                with optional_langfuse_observation(
                    name="chunk-document",
                    as_type="chain",
                    metadata={
                        "request_id": request_id,
                        "chunk_size": 1000,
                        "page_count": processing_stats["page_count"],
                    },
                ) as chunk_observation:
                    text_splitter = TokenTextSplitter(
                        # Larger chunks make the invocation linearly slower
                        chunk_size=1000,
                    )
                    chunks = text_splitter.split_text(text)
                    safe_langfuse_update(
                        chunk_observation,
                        output={"chunk_count": len(chunks)},
                    )

            if not chunks:
                raise_http_error(
                    status_code=500,
                    message="No chunks were created from the PDF",
                    request_id=request_id,
                    failure_category=FAILURE_PDF_PARSE,
                )

            with track_stage(
                stage_timings,
                request_id,
                "embedding",
                accumulate=True,
                chunk_count=1,
                embedding_scope="sample",
            ):
                with optional_langfuse_observation(
                    name="embed-sample-chunk",
                    as_type="embedding",
                    input={"chunk_preview": chunks[0][:200]},
                    metadata={"request_id": request_id},
                ) as sample_embedding_observation:
                    sample_embedding = get_embedding(chunks[0], request_id)
                    vector_size = len(sample_embedding)
                    safe_langfuse_update(
                        sample_embedding_observation,
                        output={"vector_size": vector_size},
                    )

            collection_name = f"{filename}_{str(uuid.uuid4())}"
            with track_stage(
                stage_timings,
                request_id,
                "vector_upsert",
                pdf_id=collection_name,
                collection_operation="setup",
            ):
                setup_collection(collection_name, vector_size, request_id)

            batch_size = 100
            total_batches = (len(chunks) - 1) // batch_size + 1
            with optional_langfuse_observation(
                name="index-chunks",
                as_type="chain",
                metadata={
                    "request_id": request_id,
                    "pdf_id": collection_name,
                    "chunk_count": len(chunks),
                    "batch_count": total_batches,
                },
            ) as index_observation:
                for i in range(0, len(chunks), batch_size):
                    batch = chunks[i : i + batch_size]
                    batch_number = i // batch_size + 1

                    with track_stage(
                        stage_timings,
                        request_id,
                        "embedding",
                        accumulate=True,
                        pdf_id=collection_name,
                        batch_index=batch_number,
                        batch_count=total_batches,
                        batch_size=len(batch),
                    ):
                        embeddings = get_embeddings_batch(batch, request_id)

                    points = [
                        PointStruct(
                            id=i + j,
                            vector=embedding,
                            payload={
                                "text": chunk_text,
                                "metadata": {
                                    "chunk_id": i + j,
                                    "source_file": filename,
                                    "page_count": processing_stats["page_count"],
                                },
                            },
                        )
                        for j, (chunk_text, embedding) in enumerate(zip(batch, embeddings))
                    ]

                    with track_stage(
                        stage_timings,
                        request_id,
                        "vector_upsert",
                        accumulate=True,
                        pdf_id=collection_name,
                        batch_index=batch_number,
                        batch_count=total_batches,
                        batch_size=len(points),
                    ):
                        qdrant_client.upsert(collection_name=collection_name, points=points)

                safe_langfuse_update(
                    index_observation,
                    output={
                        "pdf_id": collection_name,
                        "chunk_count": len(chunks),
                        "batch_count": total_batches,
                    },
                )

            safe_langfuse_update(
                upload_observation,
                output={
                    "pdf_id": collection_name,
                    "chunk_count": len(chunks),
                    "page_count": processing_stats["page_count"],
                },
                metadata={"request_id": request_id, "trace_url": langfuse_trace_url},
            )

        finalize_request_timing(stage_timings, request_start)
        diagnostics = build_diagnostics(
            request_id,
            stage_timings,
            filename=filename,
            pdf_id=collection_name,
            chunk_count=len(chunks),
            page_count=processing_stats["page_count"],
        )

        log_event(
            logger.info,
            "request_completed",
            request_id,
            route="/upload",
            status="completed",
            duration_ms=stage_timings["total"],
            filename=filename,
            pdf_id=collection_name,
            chunk_count=len(chunks),
        )

        return {
            "request_id": request_id,
            "pdf_id": collection_name,
            "message": "PDF processed successfully",
            "stats": {
                "chunks": len(chunks),
                "page_count": processing_stats["page_count"],
            },
            "diagnostics": diagnostics,
            "langfuse_trace_url": langfuse_trace_url,
        }

    except HTTPException as exc:
        finalize_request_timing(stage_timings, request_start)
        log_event(
            logger.error,
            "request_failed",
            request_id,
            route="/upload",
            filename=filename,
            status="failed",
            duration_ms=stage_timings["total"],
            failure_category=classify_exception(exc),
            error=extract_error_message(exc),
        )
        safe_langfuse_flush()
        raise
    except Exception as exc:
        finalize_request_timing(stage_timings, request_start)
        failure_category = classify_exception(exc)
        log_event(
            logger.error,
            "request_failed",
            request_id,
            route="/upload",
            filename=filename,
            status="failed",
            duration_ms=stage_timings["total"],
            failure_category=failure_category,
            error=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail=build_error_detail("Upload failed", request_id, failure_category),
        )

    finally:
        safe_langfuse_flush()
        if os.path.exists(temp_path):
            log_event(
                logger.info,
                "temp_file_removed",
                request_id,
                route="/upload",
                filename=filename,
                status="completed",
            )
            os.remove(temp_path)


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    request_id = generate_request_id("ask")
    request_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    log_event(
        logger.info,
        "request_started",
        request_id,
        route="/ask",
        pdf_id=request.pdf_id,
        question_chars=len(request.question),
        status="started",
    )

    if not request.question.strip():
        error = HTTPException(
            status_code=400,
            detail=build_error_detail(
                "Question is required", request_id, FAILURE_INVALID_INPUT
            ),
        )
        finalize_request_timing(stage_timings, request_start)
        log_event(
            logger.error,
            "request_failed",
            request_id,
            route="/ask",
            pdf_id=request.pdf_id,
            status="failed",
            duration_ms=stage_timings["total"],
            failure_category=FAILURE_INVALID_INPUT,
            error="Question is required",
        )
        raise error
    async def generate_stream():
        langfuse_trace_url: Optional[str] = None
        request_failure_category = None

        with optional_langfuse_observation(
            name="ask-question",
            as_type="chain",
            input={"question": request.question, "pdf_id": request.pdf_id},
            metadata={"request_id": request_id, "top_k": RETRIEVAL_LIMIT},
        ) as ask_observation:
            safe_langfuse_set_session(request.session_id)
            langfuse_trace_url = get_langfuse_trace_url()

            try:
                if not request.pdf_id:
                    with track_stage(
                        stage_timings,
                        request_id,
                        "prompt_assembly",
                        pdf_id=None,
                        source_count=0,
                    ):
                        context = ""
                        sources: List[Dict[str, Any]] = []
                        formatted_prompt = build_formatted_prompt(request.question, context)
                        token_usage = build_token_usage(
                            request.question, context, formatted_prompt
                        )

                    yield json.dumps(
                        {
                            "type": "metadata",
                            "context": context,
                            "sources": sources,
                            "request_id": request_id,
                            "diagnostics": build_diagnostics(
                                request_id,
                                stage_timings,
                                pdf_id=None,
                                source_count=0,
                                token_usage=token_usage,
                            ),
                            "failure_category": None,
                            "langfuse_trace_url": langfuse_trace_url,
                        }
                    ) + "\n"

                    answer_parts: List[str] = []
                    with optional_langfuse_observation(
                        name="generate-answer",
                        as_type="generation",
                        model=LLM_MODEL,
                        input={"question": request.question, "context": context},
                        metadata={"request_id": request_id},
                        model_parameters={
                            "temperature": LLM_TEMPERATURE,
                            "max_tokens": LLM_MAX_TOKENS,
                        },
                    ) as generation_observation:
                        async for chunk in query_llm(
                            request.question, context, request_id, stage_timings
                        ):
                            answer_parts.append(chunk)
                            yield json.dumps({"type": "chunk", "content": chunk}) + "\n"

                        output_text = "".join(answer_parts).strip()
                        final_token_usage = update_output_token_usage(token_usage, output_text)
                        safe_langfuse_update(
                            generation_observation,
                            output=output_text,
                            usage_details=build_langfuse_usage_details(final_token_usage),
                            metadata={
                                "request_id": request_id,
                                "question_tokens": token_usage["question_tokens"],
                                "context_tokens": token_usage["context_tokens"],
                            },
                        )

                    finalize_request_timing(stage_timings, request_start)
                    final_diagnostics = build_diagnostics(
                        request_id,
                        stage_timings,
                        pdf_id=None,
                        source_count=0,
                        token_usage=final_token_usage,
                        langfuse_trace_url=langfuse_trace_url,
                    )
                    safe_langfuse_update(
                        ask_observation,
                        output={"answer": output_text, "source_count": 0},
                        status_message="completed",
                        metadata={"request_id": request_id, "trace_url": langfuse_trace_url},
                    )
                    log_event(
                        logger.info,
                        "request_completed",
                        request_id,
                        route="/ask",
                        pdf_id=None,
                        status="completed",
                        duration_ms=stage_timings["total"],
                        source_count=0,
                        output_tokens=final_token_usage["output_tokens"],
                        total_estimated_tokens=final_token_usage["total_estimated_tokens"],
                    )
                    yield json.dumps(
                        {
                            "type": "complete",
                            "request_id": request_id,
                            "diagnostics": final_diagnostics,
                            "failure_category": None,
                            "langfuse_trace_url": langfuse_trace_url,
                        }
                    ) + "\n"
                    return

                with track_stage(
                    stage_timings,
                    request_id,
                    "embedding",
                    pdf_id=request.pdf_id,
                    embedding_scope="question",
                ):
                    with optional_langfuse_observation(
                        name="embed-question",
                        as_type="embedding",
                        input={"question": request.question},
                        metadata={"request_id": request_id, "pdf_id": request.pdf_id},
                    ) as embedding_observation:
                        question_embedding = await anyio.to_thread.run_sync(
                            get_embedding, request.question, request_id
                        )
                        safe_langfuse_update(
                            embedding_observation,
                            output={"vector_size": len(question_embedding)},
                        )

                with track_stage(
                    stage_timings,
                    request_id,
                    "retrieval",
                    pdf_id=request.pdf_id,
                    top_k=RETRIEVAL_LIMIT,
                    candidate_k=RETRIEVAL_CANDIDATE_LIMIT,
                ):
                    with optional_langfuse_observation(
                        name="retrieve-context",
                        as_type="retriever",
                        input={
                            "question": request.question,
                            "pdf_id": request.pdf_id,
                            "top_k": RETRIEVAL_LIMIT,
                            "candidate_k": RETRIEVAL_CANDIDATE_LIMIT,
                        },
                        metadata={"request_id": request_id},
                    ) as retrieval_observation:
                        raw_results = await anyio.to_thread.run_sync(
                            lambda: search_qdrant_points(
                                qdrant_client,
                                request.pdf_id,
                                question_embedding,
                                RETRIEVAL_CANDIDATE_LIMIT,
                            )
                        )
                        eligible_results, rejected_results = partition_results_by_score(
                            raw_results, MIN_RETRIEVAL_SCORE
                        )
                        results = rerank_retrieval_results(
                            request.question, eligible_results, RETRIEVAL_LIMIT
                        )
                        if not results:
                            request_failure_category = FAILURE_RETRIEVAL_MISS
                            log_event(
                                logger.warning,
                                "retrieval_empty" if not raw_results else "retrieval_below_threshold",
                                request_id,
                                route="/ask",
                                pdf_id=request.pdf_id,
                                stage="retrieval",
                                status="degraded",
                                top_k=RETRIEVAL_LIMIT,
                                candidate_k=RETRIEVAL_CANDIDATE_LIMIT,
                                min_score=MIN_RETRIEVAL_SCORE,
                                rejected_count=len(rejected_results),
                                failure_category=request_failure_category,
                            )

                        sources = build_source_payloads(request.question, results)
                        rejected_sources = build_source_payloads(
                            request.question, rejected_results
                        )
                        for rejected_source in rejected_sources:
                            rejected_source["below_threshold"] = True
                        safe_langfuse_update(
                            retrieval_observation,
                            output={
                                "results": sources,
                                "result_count": len(sources),
                                "candidate_count": len(raw_results),
                                "eligible_count": len(eligible_results),
                                "rejected_below_threshold": rejected_sources,
                                "min_score": MIN_RETRIEVAL_SCORE,
                            },
                            status_message=request_failure_category or "completed",
                        )

                if request_failure_category == FAILURE_RETRIEVAL_MISS and MIN_RETRIEVAL_SCORE > 0:
                    # Deterministic refusal: no chunk cleared the similarity floor,
                    # so we never ask the LLM to "notice" weak evidence — we refuse
                    # ourselves and surface the rejected candidates for inspection.
                    finalize_request_timing(stage_timings, request_start)
                    refusal_diagnostics = build_diagnostics(
                        request_id,
                        stage_timings,
                        pdf_id=request.pdf_id,
                        source_count=0,
                        top_k=RETRIEVAL_LIMIT,
                        min_retrieval_score=MIN_RETRIEVAL_SCORE,
                        rejected_count=len(rejected_sources),
                        langfuse_trace_url=langfuse_trace_url,
                    )
                    yield json.dumps(
                        {
                            "type": "metadata",
                            "context": "",
                            "sources": [],
                            "rejected_sources": rejected_sources,
                            "request_id": request_id,
                            "diagnostics": refusal_diagnostics,
                            "failure_category": request_failure_category,
                            "langfuse_trace_url": langfuse_trace_url,
                        }
                    ) + "\n"
                    yield json.dumps({"type": "chunk", "content": REFUSAL_MESSAGE}) + "\n"
                    safe_langfuse_update(
                        ask_observation,
                        output={
                            "answer": REFUSAL_MESSAGE,
                            "source_count": 0,
                            "deterministic_refusal": True,
                            "failure_category": request_failure_category,
                        },
                        status_message=request_failure_category,
                        metadata={"request_id": request_id, "trace_url": langfuse_trace_url},
                    )
                    log_event(
                        logger.info,
                        "request_completed",
                        request_id,
                        route="/ask",
                        pdf_id=request.pdf_id,
                        status="completed",
                        duration_ms=stage_timings["total"],
                        source_count=0,
                        failure_category=request_failure_category,
                        deterministic_refusal=True,
                    )
                    yield json.dumps(
                        {
                            "type": "complete",
                            "request_id": request_id,
                            "diagnostics": refusal_diagnostics,
                            "failure_category": request_failure_category,
                            "langfuse_trace_url": langfuse_trace_url,
                        }
                    ) + "\n"
                    return

                with track_stage(
                    stage_timings,
                    request_id,
                    "prompt_assembly",
                    pdf_id=request.pdf_id,
                    source_count=len(results),
                ):
                    context_parts: List[str] = []
                    for result in results:
                        chunk_text, _ = normalize_payload(result.payload)
                        context_parts.append(chunk_text)

                    context = "\n\n".join(context_parts)
                    formatted_prompt = build_formatted_prompt(request.question, context)
                    token_usage = build_token_usage(
                        request.question, context, formatted_prompt
                    )

                yield json.dumps(
                    {
                        "type": "metadata",
                        "context": context,
                        "sources": sources,
                        "request_id": request_id,
                        "diagnostics": build_diagnostics(
                            request_id,
                            stage_timings,
                            pdf_id=request.pdf_id,
                            source_count=len(sources),
                            top_k=RETRIEVAL_LIMIT,
                            token_usage=token_usage,
                        ),
                        "failure_category": request_failure_category,
                        "langfuse_trace_url": langfuse_trace_url,
                    }
                ) + "\n"

                answer_parts = []
                with optional_langfuse_observation(
                    name="generate-answer",
                    as_type="generation",
                    model=LLM_MODEL,
                    input={"question": request.question, "context": context},
                    metadata={
                        "request_id": request_id,
                        "pdf_id": request.pdf_id,
                        "source_chunk_ids": [source.get("chunk_id") for source in sources],
                    },
                    model_parameters={
                        "temperature": LLM_TEMPERATURE,
                        "max_tokens": LLM_MAX_TOKENS,
                    },
                ) as generation_observation:
                    async for chunk in query_llm(
                        request.question, context, request_id, stage_timings
                    ):
                        answer_parts.append(chunk)
                        yield json.dumps({"type": "chunk", "content": chunk}) + "\n"

                    output_text = "".join(answer_parts).strip()
                    final_token_usage = update_output_token_usage(token_usage, output_text)
                    safe_langfuse_update(
                        generation_observation,
                        output=output_text,
                        usage_details=build_langfuse_usage_details(final_token_usage),
                        metadata={
                            "request_id": request_id,
                            "pdf_id": request.pdf_id,
                            "source_count": len(sources),
                            "retrieval_failure_category": request_failure_category,
                            "question_tokens": token_usage["question_tokens"],
                            "context_tokens": token_usage["context_tokens"],
                        },
                    )

                finalize_request_timing(stage_timings, request_start)
                final_diagnostics = build_diagnostics(
                    request_id,
                    stage_timings,
                    pdf_id=request.pdf_id,
                    source_count=len(sources),
                    top_k=RETRIEVAL_LIMIT,
                    token_usage=final_token_usage,
                    langfuse_trace_url=langfuse_trace_url,
                )
                safe_langfuse_update(
                    ask_observation,
                    output={
                        "answer": output_text,
                        "source_count": len(sources),
                        "failure_category": request_failure_category,
                    },
                    status_message=request_failure_category or "completed",
                    metadata={"request_id": request_id, "trace_url": langfuse_trace_url},
                )
                log_event(
                    logger.info,
                    "request_completed",
                    request_id,
                    route="/ask",
                    pdf_id=request.pdf_id,
                    status="completed",
                    duration_ms=stage_timings["total"],
                    source_count=len(sources),
                    failure_category=request_failure_category,
                    output_tokens=final_token_usage["output_tokens"],
                    total_estimated_tokens=final_token_usage["total_estimated_tokens"],
                )
                yield json.dumps(
                    {
                        "type": "complete",
                        "request_id": request_id,
                        "diagnostics": final_diagnostics,
                        "failure_category": request_failure_category,
                        "langfuse_trace_url": langfuse_trace_url,
                    }
                ) + "\n"

            except Exception as exc:
                finalize_request_timing(stage_timings, request_start)
                failure_category = classify_exception(exc)
                safe_langfuse_update(
                    ask_observation,
                    output={"error": extract_error_message(exc)},
                    status_message=failure_category,
                    metadata={"request_id": request_id, "trace_url": langfuse_trace_url},
                )
                log_event(
                    logger.error,
                    "request_failed",
                    request_id,
                    route="/ask",
                    pdf_id=request.pdf_id,
                    status="failed",
                    duration_ms=stage_timings["total"],
                    failure_category=failure_category,
                    error=extract_error_message(exc),
                )
                yield json.dumps(
                    build_stream_error_payload(exc, request_id, langfuse_trace_url)
                ) + "\n"

            finally:
                safe_langfuse_flush()

    return StreamingResponse(generate_stream(), media_type="application/x-ndjson")


@app.get("/pdfs")
async def list_pdfs():
    """List all available PDF collections"""
    try:
        collections = qdrant_client.get_collections()
        pdf_collections = [
            {"id": collection.name, "name": collection.name}
            for collection in collections.collections
        ]
        return {"pdfs": pdf_collections}
    except Exception as e:
        logger.error(f"❌ Error listing PDFs: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error listing PDFs: {str(e)}")


class ChunkResponse(BaseModel):
    """Response model for chunk retrieval"""

    chunk_id: int
    text: str
    metadata: dict


@app.get("/pdfs/{pdf_id}/chunks/{chunk_id}", response_model=ChunkResponse)
async def get_chunk(pdf_id: str, chunk_id: int):
    """
    Retrieve a specific chunk from a PDF collection by its ID.

    Args:
        pdf_id (str): The ID of the PDF collection (e.g., 'pdf_example_uuid.pdf')
        chunk_id (int): The ID of the specific chunk to retrieve

    Returns:
        ChunkResponse: Contains the chunk text and metadata

    Raises:
        HTTPException: If the PDF collection or chunk is not found
    """
    try:
        try:
            qdrant_client.get_collection(pdf_id)
        except Exception as e:
            logger.error(f"Collection {pdf_id} not found: {str(e)}")
            raise HTTPException(
                status_code=404, detail=f"PDF collection {pdf_id} not found"
            )

        results = qdrant_client.retrieve(
            collection_name=pdf_id,
            ids=[chunk_id],
        )

        if not results:
            logger.error(f"Chunk {chunk_id} not found in collection {pdf_id}")
            raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")

        chunk = results[0]
        chunk_text, chunk_metadata = normalize_payload(chunk.payload)

        return ChunkResponse(
            chunk_id=chunk_id,
            text=chunk_text,
            metadata=chunk_metadata,
        )

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.error(f"Error retrieving chunk: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error retrieving chunk: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting PDF QA Service...")
    uvicorn.run(app, host="0.0.0.0", port=9000, log_level="info", access_log=True)
