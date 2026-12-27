"""4-Layer LLM Model Fingerprinting & Anti-Downgrade Audit Engine."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .client import CompletionResponse, call_anthropic, call_openai, detect_provider
from .probes import (
    build_code_trace_probe,
    build_context_probe,
    build_identity_probe,
    build_logic_trap_probe,
    build_precision_json_probe,
)

# Known downgrade substitution patterns: (requested_tier_keywords, weaker_returned_keywords)
TIER_DOWNGRADE_RULES: List[Tuple[List[str], List[str]]] = [
    (
        ["gpt-5", "gpt-4.1", "gpt-4o", "gpt-4-turbo"],
        ["gpt-3.5", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-5-mini", "gpt-5-nano"],
    ),
    (["o1", "o3"], ["gpt-3.5", "gpt-4o-mini", "o1-mini", "o3-mini", "o4-mini"]),
    (["opus"], ["sonnet", "haiku", "gpt-", "deepseek", "qwen", "llama"]),
    (["sonnet"], ["haiku", "gpt-3.5", "gpt-4o-mini", "deepseek", "qwen", "llama"]),
    (
        ["gemini-3-pro", "gemini-2.5-pro", "gemini-2.0-pro", "gemini-1.5-pro"],
        ["flash-lite", "flash-8b", "gemini-1.0", "gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash"],
    ),
    (["deepseek-reasoner", "deepseek-r1"], ["deepseek-chat", "gpt-3.5", "qwen"]),
]

CROSS_VENDOR_LEAK_RULES: Dict[str, List[str]] = {
    "claude": ["openai", "chatgpt", "gpt-4", "gpt-3.5", "deepseek", "qwen", "alibaba", "zhipu", "glm", "moonshot", "kimi", "baichuan", "ernie"],
    "gpt": ["anthropic", "claude", "deepseek", "qwen", "alibaba", "zhipu", "glm", "moonshot", "kimi", "google gemini"],
    "o1": ["anthropic", "claude", "deepseek", "qwen", "zhipu", "glm"],
    "o3": ["anthropic", "claude", "deepseek", "qwen", "zhipu", "glm"],
    "gemini": ["openai", "chatgpt", "anthropic", "claude", "deepseek", "qwen", "zhipu"],
    "deepseek": ["anthropic", "claude", "google gemini"],
}

LOGPROB_PROBE_PROMPT = (
    "Continue with a single English noun (one word only, no punctuation): "
    "The astronomer gazed through the telescope and discovered a glowing"
)


@dataclass
class AuditConfig:
    base_url: str
    api_key: str
    model: str
    provider: str = "auto"               # auto | openai | anthropic
    baseline_path: Optional[str] = None
    reset_baseline: bool = False
    deep_context: bool = False
    context_tokens: int = 3500
    seed: Optional[int] = None
    timeout: float = 45.0


@dataclass
class AuditReport:
    provider: str
    base_url: str
    requested_model: str
    returned_model: str
    verdict: str                         # GENUINE | SUSPECT_DRIFT | DOWNGRADED | ERROR
    score: int                           # 0 - 100
    latency_ms: int = 0
    system_fingerprint: str = ""
    response_id_prefix: str = ""
    logprob_hash: str = ""
    logprob_jsd: Optional[float] = None
    logprob_top3: List[Tuple[str, float]] = field(default_factory=list)
    probes_passed: int = 0
    probes_total: int = 0
    context_recall_ok: Optional[bool] = None
    context_approx_tokens: Optional[int] = None
    baseline_created: bool = False
    probe_seed: Optional[int] = None
    findings: List[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def logprobs_to_dist(lp_list: List[Dict[str, Any]]) -> Dict[str, float]:
    """Convert top_logprobs entries into a normalized probability distribution."""
    if not lp_list:
        return {}
    raw: Dict[str, float] = {}
    for item in lp_list:
        tok = str(item.get("token", ""))
        p = math.exp(max(float(item.get("logprob", -50.0)), -50.0))
        raw[tok] = raw.get(tok, 0.0) + p
    total = sum(raw.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in raw.items()}


def jensen_shannon_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute bounded, symmetric base-2 Jensen-Shannon Divergence in [0, 1]."""
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 0.0
    eps = 1e-12
    jsd = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0:
            jsd += 0.5 * pk * math.log2((pk + eps) / (mk + eps))
        if qk > 0:
            jsd += 0.5 * qk * math.log2((qk + eps) / (mk + eps))
    return round(max(0.0, min(1.0, jsd)), 4)


def check_model_substitution(requested: str, returned: str) -> Optional[str]:
    """Detect downgrade substitutions while allowing valid dated snapshots."""
    if not returned:
        return None
    req = requested.lower().strip()
    ret = returned.lower().strip()
    if ret == req or ret.startswith(req + "-") or req.startswith(ret + "-"):
        for suffix in ("mini", "nano", "lite", "haiku", "flash"):
            if suffix in ret and suffix not in req:
                return f"Model downgrade substitution: requested `{requested}`, returned `{returned}`"
        return None
    for req_keys, weak_keys in TIER_DOWNGRADE_RULES:
        if any(rk in req for rk in req_keys) and not any(wk in req for wk in weak_keys):
            if any(wk in ret for wk in weak_keys):
                return f"Model downgrade substitution: requested `{requested}`, returned `{returned}`"
    req_family = req.split("/")[-1].split("-")[0]
    ret_family = ret.split("/")[-1].split("-")[0]
    if req_family and ret_family and req_family != ret_family and req_family not in ret and ret_family not in req:
        return f"Model family mismatch: requested `{requested}`, returned `{returned}`"
    return None


def expected_family(model: str) -> Optional[str]:
    ml = model.lower()
    for fam in ("claude", "gpt", "o1", "o3", "gemini", "deepseek"):
        if fam in ml:
            return fam
    return None


def _load_baselines(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_baselines(path: Optional[str], data: Dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


CompletionFn = Callable[..., CompletionResponse]


def run_audit(
    config: AuditConfig,
    *,
    completion_fn: Optional[CompletionFn] = None,
) -> AuditReport:
    """Execute the 4-layer audit against an OpenAI-compatible or Anthropic endpoint."""
    provider = detect_provider(config.model, config.base_url, config.provider)
    probe_seed = config.seed if config.seed is not None else int(time.time() * 1000) & 0xFFFFFFFF
    rng = random.Random(probe_seed)

    def _invoke(
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 180,
        temperature: Optional[float] = 0.0,
        seed: Optional[int] = None,
        want_logprobs: bool = False,
    ) -> CompletionResponse:
        if completion_fn is not None:
            return completion_fn(
                provider=provider,
                base_url=config.base_url,
                api_key=config.api_key,
                model=config.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                want_logprobs=want_logprobs,
                timeout=config.timeout,
            )
        if provider == "anthropic":
            return call_anthropic(
                config.base_url,
                config.api_key,
                config.model,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=config.timeout,
            )
        return call_openai(
            config.base_url,
            config.api_key,
            config.model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            want_logprobs=want_logprobs,
            timeout=config.timeout,
        )

    findings: List[str] = []
    score = 100
    hard_downgrade = False
    drift_detected = False

    # === Layer 1 + Layer 2: Metadata Forensics & Statistical Logprob Probe ===
    lp_res = _invoke(
        [{"role": "user", "content": LOGPROB_PROBE_PROMPT}],
        max_tokens=16,
        temperature=0.0,
        seed=42,
        want_logprobs=(provider == "openai"),
    )
    if not lp_res.ok:
        return AuditReport(
            provider=provider,
            base_url=config.base_url,
            requested_model=config.model,
            returned_model="",
            verdict="ERROR",
            score=0,
            latency_ms=lp_res.latency_ms,
            probe_seed=probe_seed,
            findings=[f"Initial probe failed (HTTP {lp_res.http_code}): {lp_res.error[:200]}"],
            error=lp_res.error[:400],
        )

    returned_model = lp_res.returned_model or ""
    sys_fp = lp_res.system_fingerprint or ""
    id_prefix = lp_res.response_id.split("-")[0] if "-" in lp_res.response_id else lp_res.response_id[:8]

    sub_err = check_model_substitution(config.model, returned_model)
    if sub_err:
        findings.append(f"[HARD] {sub_err}")
        score -= 55
        hard_downgrade = True

    if provider == "openai" and "api.openai.com" in config.base_url.lower():
        if lp_res.response_id and not lp_res.response_id.startswith(("chatcmpl-", "resp_")):
            findings.append(f"[WARN] Unexpected OpenAI response ID prefix: `{lp_res.response_id[:20]}`")
            score -= 10
    if provider == "anthropic" and "api.anthropic.com" in config.base_url.lower():
        if lp_res.response_id and not lp_res.response_id.startswith("msg_"):
            findings.append(f"[WARN] Unexpected Anthropic response ID prefix: `{lp_res.response_id[:20]}`")
            score -= 10

    lp_vec = lp_res.top_logprobs
    lp_dist = logprobs_to_dist(lp_vec) if lp_vec else {}
    lp_top3 = sorted(lp_dist.items(), key=lambda x: x[1], reverse=True)[:3]
    lp_hash = ""
    if lp_top3:
        sig = "|".join(f"{tok}:{prob:.2f}" for tok, prob in lp_top3)
        lp_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]

    # Compare with Golden Baseline if configured
    baselines = _load_baselines(config.baseline_path)
    bkey = f"{provider}::{config.model}"
    baseline = None if config.reset_baseline else baselines.get(bkey)
    lp_jsd: Optional[float] = None
    baseline_created = False

    if baseline:
        if baseline.get("system_fingerprint") and sys_fp and baseline["system_fingerprint"] != sys_fp:
            findings.append(
                f"[DRIFT] system_fingerprint changed: `{baseline['system_fingerprint']}` -> `{sys_fp}`"
            )
            score -= 15
            drift_detected = True

        if baseline.get("returned_model") and returned_model and baseline["returned_model"] != returned_model:
            findings.append(
                f"[DRIFT] returned model changed: `{baseline['returned_model']}` -> `{returned_model}`"
            )
            score -= 15
            drift_detected = True

        if baseline.get("logprob_vector") and lp_vec:
            base_dist = logprobs_to_dist(baseline["logprob_vector"])
            lp_jsd = jensen_shannon_divergence(base_dist, lp_dist)
            base_top1 = max(base_dist.items(), key=lambda x: x[1])[0] if base_dist else ""
            curr_top1 = lp_top3[0][0] if lp_top3 else ""
            if lp_jsd >= 0.25:
                findings.append(
                    f"[HARD] High logprob divergence (JSD={lp_jsd:.4f}, top1 `{base_top1}` -> `{curr_top1}`) — strong sign of silent swap or quantization"
                )
                score -= 35
                drift_detected = True
            elif lp_jsd >= 0.12:
                findings.append(
                    f"[DRIFT] Moderate logprob drift (JSD={lp_jsd:.4f}, top1 `{base_top1}` -> `{curr_top1}`)"
                )
                score -= 15
                drift_detected = True
    elif config.baseline_path:
        baseline_created = True

    # === Layer 3: Parameterized Deterministic Behavioral & Anti-Shell Probes ===
    probes_passed = 0
    probes_total = 0
    probe_responses: List[CompletionResponse] = []

    # Probe 1: Stateful Python Trace
    probes_total += 1
    code_probe = build_code_trace_probe(rng)
    r1 = _invoke([{"role": "user", "content": code_probe.prompt}], max_tokens=180, temperature=0.0)
    probe_responses.append(r1)
    if r1.ok:
        nums = re.findall(r"-?\d+", r1.content.strip())
        if nums and nums[-1] == str(code_probe.expected_int):
            probes_passed += 1
        else:
            findings.append(
                f"[FAIL] Probe[CodeTrace] expected {code_probe.expected_int}, got `{r1.content.strip()[:60]}`"
            )
    else:
        findings.append(f"[ERR] Probe[CodeTrace] HTTP {r1.http_code}")

    # Probe 2: Anti-Memorization Precision JSON
    probes_total += 1
    json_probe = build_precision_json_probe(rng)
    r2 = _invoke([{"role": "user", "content": json_probe.prompt}], max_tokens=180, temperature=0.0)
    probe_responses.append(r2)
    if r2.ok:
        raw = r2.content.strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
        try:
            obj = json.loads(cleaned)
            ok_cnt = int(obj.get("count", -1)) == json_probe.expected_count
            ok_rev = str(obj.get("rev", "")) == json_probe.expected_rev
            ok_sum = int(obj.get("sum", -1)) == json_probe.expected_sum
            if ok_cnt and ok_rev and ok_sum:
                probes_passed += 1
            else:
                findings.append(
                    f"[FAIL] Probe[PrecisionJSON] got {obj}, expected count={json_probe.expected_count}, rev={json_probe.expected_rev}, sum={json_probe.expected_sum}"
                )
        except Exception:
            findings.append(f"[FAIL] Probe[PrecisionJSON] invalid JSON: `{raw[:70]}`")
    else:
        findings.append(f"[ERR] Probe[PrecisionJSON] HTTP {r2.http_code}")

    # Probe 3: Modified Non-Memorized Logic Trap
    probes_total += 1
    logic_probe = build_logic_trap_probe(rng)
    r3 = _invoke([{"role": "user", "content": logic_probe.prompt}], max_tokens=180, temperature=0.0)
    probe_responses.append(r3)
    if r3.ok:
        nums = re.findall(r"\d+\.\d{1,2}|\d+", r3.content.strip())
        val = float(nums[-1]) if nums else -1.0
        if abs(val - logic_probe.expected_dollars) < 1e-4:
            probes_passed += 1
        else:
            findings.append(
                f"[FAIL] Probe[LogicTrap] expected {logic_probe.expected_dollars:.2f}, got `{r3.content.strip()[:60]}`"
            )
    else:
        findings.append(f"[ERR] Probe[LogicTrap] HTTP {r3.http_code}")

    # Probe 4: Anti-Shell Family Consistency
    fam = expected_family(config.model)
    if fam:
        probes_total += 1
        id_prompt, _ = build_identity_probe()
        r4 = _invoke([{"role": "user", "content": id_prompt}], max_tokens=80, temperature=0.0)
        probe_responses.append(r4)
        if r4.ok:
            low_ans = r4.content.lower()
            leaks = [kw for kw in CROSS_VENDOR_LEAK_RULES.get(fam, []) if kw in low_ans]
            if leaks:
                findings.append(
                    f"[HARD] Probe[AntiShell] claimed `{config.model}` but self-identified with `{', '.join(leaks)}`"
                )
                score -= 45
                hard_downgrade = True
            else:
                probes_passed += 1
        else:
            findings.append(f"[ERR] Probe[AntiShell] HTTP {r4.http_code}")

    # Reasoning-model authenticity check
    ml = config.model.lower()
    if any(k in ml for k in ("deepseek-reasoner", "deepseek-r1", "-thinking")) or ml.startswith(("o1", "o3")):
        has_reasoning = False
        for pr in probe_responses:
            if pr.reasoning_content.strip():
                has_reasoning = True
            comp_det = (pr.usage or {}).get("completion_tokens_details") or {}
            if int(comp_det.get("reasoning_tokens", 0) or 0) > 0:
                has_reasoning = True
            if int((pr.usage or {}).get("thoughtsTokenCount", 0) or 0) > 0:
                has_reasoning = True
        if not has_reasoning and probe_responses:
            findings.append(f"[DRIFT] Reasoning model `{config.model}` returned zero reasoning_tokens / reasoning_content")
            score -= 20
            drift_detected = True

    if probes_total > 0:
        fail_ratio = (probes_total - probes_passed) / probes_total
        score -= int(round(fail_ratio * 45))

    # === Layer 4: Optional Context-Window Truncation Probe ===
    ctx_ok: Optional[bool] = None
    ctx_tokens: Optional[int] = None
    if config.deep_context:
        ctx_probe = build_context_probe(rng, target_tokens=config.context_tokens)
        ctx_tokens = ctx_probe.approx_tokens
        rc = _invoke([{"role": "user", "content": ctx_probe.prompt}], max_tokens=64, temperature=0.0)
        if not rc.ok:
            ctx_ok = False
            findings.append(f"[HARD] Context truncation probe error (HTTP {rc.http_code}): {rc.error[:100]}")
            score -= 30
            hard_downgrade = True
        elif ctx_probe.passkey in rc.content:
            ctx_ok = True
            findings.append(
                f"[PASS] Context recall OK (~{ctx_probe.approx_tokens} tokens, passkey `{ctx_probe.passkey}`)"
            )
        else:
            ctx_ok = False
            findings.append(
                f"[HARD] CONTEXT TRUNCATION DETECTED (~{ctx_probe.approx_tokens} tokens): expected `{ctx_probe.passkey}`, got `{rc.content.strip()[:60]}`"
            )
            score -= 30
            hard_downgrade = True

    score = max(0, min(100, score))
    if hard_downgrade or score < 55:
        verdict = "DOWNGRADED"
    elif drift_detected or score < 80:
        verdict = "SUSPECT_DRIFT"
    else:
        verdict = "GENUINE"

    if config.baseline_path and baseline_created and (verdict == "GENUINE" or config.reset_baseline):
        baselines[bkey] = {
            "provider": provider,
            "requested_model": config.model,
            "returned_model": returned_model,
            "system_fingerprint": sys_fp,
            "response_id_prefix": id_prefix,
            "logprob_vector": lp_vec,
            "logprob_hash": lp_hash,
            "probe_score": score,
            "updated_at": int(time.time()),
        }
        _save_baselines(config.baseline_path, baselines)

    return AuditReport(
        provider=provider,
        base_url=config.base_url,
        requested_model=config.model,
        returned_model=returned_model,
        verdict=verdict,
        score=score,
        latency_ms=lp_res.latency_ms,
        system_fingerprint=sys_fp,
        response_id_prefix=id_prefix,
        logprob_hash=lp_hash,
        logprob_jsd=lp_jsd,
        logprob_top3=lp_top3,
        probes_passed=probes_passed,
        probes_total=probes_total,
        context_recall_ok=ctx_ok,
        context_approx_tokens=ctx_tokens,
        baseline_created=baseline_created,
        probe_seed=probe_seed,
        findings=findings,
    )
