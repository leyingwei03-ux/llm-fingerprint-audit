"""Command-line interface for llm-fingerprint-audit."""

import argparse
import json
import os
import sys
from typing import List, Optional

from . import __version__
from .engine import AuditConfig, AuditReport, run_audit

VERDICT_EXIT_CODE = {
    "GENUINE": 0,
    "SUSPECT_DRIFT": 1,
    "DOWNGRADED": 2,
    "ERROR": 3,
}


def _supports_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _color(text: str, code: str) -> str:
    if not _supports_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _format_report(rep: AuditReport) -> str:
    v_color = {
        "GENUINE": "1;32",
        "SUSPECT_DRIFT": "1;33",
        "DOWNGRADED": "1;31",
        "ERROR": "1;31",
    }.get(rep.verdict, "1")

    lines = [
        _color("=== LLM 4-Layer Fingerprint Audit ===", "1;36"),
        f"  Verdict        : {_color(rep.verdict, v_color)}  (Score: {rep.score}/100)",
        f"  Provider       : {rep.provider}  ({rep.base_url})",
        f"  Model          : requested `{rep.requested_model}` -> returned `{rep.returned_model or 'N/A'}`",
        f"  Latency        : {rep.latency_ms} ms",
    ]
    if rep.system_fingerprint:
        lines.append(f"  SysFingerprint : {rep.system_fingerprint}")
    if rep.response_id_prefix:
        lines.append(f"  Response ID    : {rep.response_id_prefix}-...")
    if rep.logprob_top3:
        top_str = ", ".join(f"{tok!r}:{prob:.3f}" for tok, prob in rep.logprob_top3)
        jsd_str = f" | JSD={rep.logprob_jsd:.4f}" if rep.logprob_jsd is not None else " | baseline saved" if rep.baseline_created else ""
        lines.append(f"  Logprob Top-3  : {top_str}{jsd_str}")
    elif rep.provider == "anthropic":
        lines.append("  Logprob Top-3  : N/A (Anthropic API does not expose logprobs; relying on Layers 1, 3, 4)")
    lines.append(f"  Layer 3 Probes : {rep.probes_passed}/{rep.probes_total} passed (seed={rep.probe_seed})")
    if rep.context_recall_ok is not None:
        status = _color("PASS", "32") if rep.context_recall_ok else _color("FAIL", "31")
        lines.append(f"  Layer 4 Context: {status} (~{rep.context_approx_tokens} tokens)")

    if rep.findings:
        lines.append("  Findings:")
        for f in rep.findings:
            lines.append(f"    - {f}")
    else:
        lines.append("  Findings       : None (all active checks passed cleanly)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-audit",
        description="4-layer LLM API fingerprinting CLI to detect silent model downgrades, quantization, and context truncation.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--model", "-m", required=True, help="Model name to audit (e.g. gpt-4o, claude-sonnet-4-6)")
    p.add_argument(
        "--base-url",
        default="",
        help="Target API base URL (defaults to OPENAI_BASE_URL / ANTHROPIC_BASE_URL or official endpoint)",
    )
    p.add_argument(
        "--api-key",
        default="",
        help="API key (defaults to OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable)",
    )
    p.add_argument(
        "--provider",
        choices=["auto", "openai", "anthropic"],
        default="auto",
        help="Wire protocol (default: auto-detect from model/base-url)",
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="Path to JSON baseline file for Layer 2 JSD & system_fingerprint drift comparison",
    )
    p.add_argument(
        "--reset-baseline",
        action="store_true",
        help="Overwrite existing baseline entry for this provider/model",
    )
    p.add_argument(
        "--deep-context",
        action="store_true",
        help="Run Layer 4 randomized passkey needle-in-a-haystack context truncation check",
    )
    p.add_argument(
        "--context-tokens",
        type=int,
        default=3500,
        help="Approximate token count for Layer 4 context probe (default: 3500; e.g. 32000 for deep check)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional integer seed for reproducible dynamic probe generation",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-request HTTP timeout in seconds (default: 45)",
    )
    p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    is_claude = args.provider == "anthropic" or (
        args.provider == "auto" and "claude" in args.model.lower() and not args.base_url.rstrip("/").endswith("/v1")
    )
    base_url = args.base_url.strip()
    if not base_url:
        if is_claude:
            base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        else:
            base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"

    api_key = args.api_key.strip()
    if not api_key:
        if is_claude:
            api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        else:
            api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""

    if not api_key:
        sys.stderr.write("Error: API key required via --api-key or OPENAI_API_KEY / ANTHROPIC_API_KEY.\n")
        return 3

    cfg = AuditConfig(
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        provider=args.provider,
        baseline_path=args.baseline,
        reset_baseline=args.reset_baseline,
        deep_context=args.deep_context,
        context_tokens=args.context_tokens,
        seed=args.seed,
        timeout=args.timeout,
    )
    report = run_audit(cfg)

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(_format_report(report))

    return VERDICT_EXIT_CODE.get(report.verdict, 3)
