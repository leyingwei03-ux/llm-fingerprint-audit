"""Zero-dependency HTTP client for OpenAI-compatible and native Anthropic endpoints."""

from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request


@dataclass
class CompletionResponse:
    ok: bool
    http_code: int
    latency_ms: int
    content: str = ""
    reasoning_content: str = ""
    returned_model: str = ""
    response_id: str = ""
    system_fingerprint: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    top_logprobs: Optional[List[Dict[str, Any]]] = None
    error: str = ""


def detect_provider(model: str, base_url: str, explicit: str = "auto") -> str:
    """Resolve wire protocol: 'openai' or 'anthropic'."""
    exp = (explicit or "auto").strip().lower()
    if exp in ("openai", "anthropic"):
        return exp
    b = (base_url or "").lower()
    m = (model or "").lower()
    if "api.anthropic.com" in b:
        return "anthropic"
    if b.rstrip("/").endswith("/v1"):
        return "openai"
    if "claude" in m and "/v1" not in b:
        return "anthropic"
    return "openai"


def _join_openai_url(base_url: str) -> str:
    b = (base_url or "https://api.openai.com/v1").rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    if b.endswith("/v1") or "/v1/" in b:
        return f"{b}/chat/completions"
    return f"{b}/v1/chat/completions"


def _join_anthropic_url(base_url: str) -> str:
    b = (base_url or "https://api.anthropic.com").rstrip("/")
    if b.endswith("/v1/messages"):
        return b
    if b.endswith("/v1"):
        return f"{b}/messages"
    return f"{b}/v1/messages"


def _http_post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = str(exc)
        return int(exc.code), body
    except Exception as exc:
        return 0, str(exc)


def call_openai(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = 180,
    temperature: Optional[float] = 0.0,
    seed: Optional[int] = None,
    want_logprobs: bool = False,
    timeout: float = 45.0,
) -> CompletionResponse:
    url = _join_openai_url(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "llm-fingerprint-audit/0.1.0",
    }

    ml = model.lower()
    is_reasoning = ml.startswith(("o1", "o3", "o4")) or "-thinking" in ml

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if is_reasoning:
        payload["max_completion_tokens"] = max(max_tokens, 512)
    else:
        payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

    t0 = time.perf_counter()
    code, body = _http_post_json(url, headers, payload, timeout)

    # Graceful retry if a newer model requires max_completion_tokens or rejects logprobs/temperature
    if code == 400 and body:
        low = body.lower()
        retry_payload = dict(payload)
        changed = False
        if "max_tokens" in low and "max_completion_tokens" in low and "max_tokens" in retry_payload:
            retry_payload["max_completion_tokens"] = max(retry_payload.pop("max_tokens"), 256)
            changed = True
        if "logprobs" in low and "logprobs" in retry_payload:
            retry_payload.pop("logprobs", None)
            retry_payload.pop("top_logprobs", None)
            changed = True
        if "temperature" in low and "temperature" in retry_payload:
            retry_payload.pop("temperature", None)
            changed = True
        if changed:
            code, body = _http_post_json(url, headers, retry_payload, timeout)

    latency_ms = int((time.perf_counter() - t0) * 1000)
    if code < 200 or code >= 300:
        return CompletionResponse(
            ok=False,
            http_code=code,
            latency_ms=latency_ms,
            error=body[:400],
        )

    try:
        data = json.loads(body)
    except Exception as exc:
        return CompletionResponse(
            ok=False,
            http_code=code,
            latency_ms=latency_ms,
            error=f"Invalid JSON response: {exc}",
        )

    choices = data.get("choices") or []
    first = choices[0] if choices else {}
    msg = first.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")

    top_lp: Optional[List[Dict[str, Any]]] = None
    lp_block = first.get("logprobs")
    if isinstance(lp_block, dict):
        lp_content = lp_block.get("content") or []
        if lp_content and isinstance(lp_content[0], dict):
            cand = lp_content[0].get("top_logprobs")
            if isinstance(cand, list) and cand:
                top_lp = cand

    return CompletionResponse(
        ok=True,
        http_code=code,
        latency_ms=latency_ms,
        content=content,
        reasoning_content=reasoning,
        returned_model=str(data.get("model") or ""),
        response_id=str(data.get("id") or ""),
        system_fingerprint=str(data.get("system_fingerprint") or ""),
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else {},
        top_logprobs=top_lp,
    )


def call_anthropic(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = 180,
    temperature: Optional[float] = 0.0,
    timeout: float = 45.0,
) -> CompletionResponse:
    url = _join_anthropic_url(base_url)
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
        "User-Agent": "llm-fingerprint-audit/0.1.0",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    t0 = time.perf_counter()
    code, body = _http_post_json(url, headers, payload, timeout)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    if code < 200 or code >= 300:
        return CompletionResponse(
            ok=False,
            http_code=code,
            latency_ms=latency_ms,
            error=body[:400],
        )

    try:
        data = json.loads(body)
    except Exception as exc:
        return CompletionResponse(
            ok=False,
            http_code=code,
            latency_ms=latency_ms,
            error=f"Invalid JSON response: {exc}",
        )

    text_parts: List[str] = []
    thinking_parts: List[str] = []
    for blk in data.get("content") or []:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            text_parts.append(str(blk.get("text") or ""))
        elif btype == "thinking":
            thinking_parts.append(str(blk.get("thinking") or ""))

    return CompletionResponse(
        ok=True,
        http_code=code,
        latency_ms=latency_ms,
        content="\n".join(text_parts).strip(),
        reasoning_content="\n".join(thinking_parts).strip(),
        returned_model=str(data.get("model") or ""),
        response_id=str(data.get("id") or ""),
        system_fingerprint="",
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else {},
        top_logprobs=None,
    )
