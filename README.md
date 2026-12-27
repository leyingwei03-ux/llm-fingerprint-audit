# llm-fingerprint-audit

**Zero-dependency Python CLI to detect silent LLM API downgrades, quantization, cross-vendor wrapping, and context-window truncation.**

Checking `"model": "gpt-4o"` in a JSON response proves nothing—any reverse proxy can rewrite that field in three lines of middleware. `llm-fingerprint-audit` runs a 4-layer verification pipeline against OpenAI-compatible and native Anthropic endpoints using only the Python 3.9+ standard library.

- **Technical deep dive:** [Detecting Silent LLM API Downgrades and Quantization with a 4-Layer Fingerprinting Engine](https://token-world.org/blog/llm-fingerprint-audit)
- **Live public audit dashboard:** [token-world.org/status](https://token-world.org/status)

---

## Why 4 Layers?

No single signal catches every failure mode (metadata can be spoofed; Anthropic does not expose `logprobs`; single prompts have variance). Combining four orthogonal checks produces a high-signal `0–100` composite score:

```text
Target Endpoint (OpenAI-compatible /v1/chat/completions or native Anthropic /v1/messages)
  │
  ├── Layer 1 · Protocol & Metadata Forensics
  │     Tier-aware model matching (catches gpt-4o -> gpt-4o-mini prefix traps),
  │     system_fingerprint tracking, response ID prefixes, reasoning_tokens check
  │
  ├── Layer 2 · Statistical Logprob Fingerprinting (where supported)
  │     Deterministic prompt + top-5 logprobs -> base-2 Jensen-Shannon Divergence
  │     against a saved golden baseline (JSD >= 0.12 drift, >= 0.25 strong swap signal)
  │
  ├── Layer 3 · Dynamic Parameterized Behavioral & Anti-Shell Probes
  │     Rotated stateful Python loop trace, anti-memorization letter-count + reversal
  │     + strict raw JSON, mutated arithmetic trap, and cross-vendor identity check
  │
  └── Layer 4 · Context-Window Truncation Probe (--deep-context)
        Ephemeral passkey embedded at ~10% depth inside structured telemetry logs
        (configurable from 3.5K to 128K+ approximate tokens)
```

---

## Quick Start

Requires **Python 3.9+** and **zero third-party packages**.

```bash
git clone https://github.com/<your-username>/llm-fingerprint-audit.git
cd llm-fingerprint-audit

# Option A: run directly without installing
python3 -m llm_fingerprint_audit \
  --base-url https://your-proxy.example.com/v1 \
  --api-key sk-... \
  --model gpt-4o \
  --deep-context

# Option B: install as `llm-audit` CLI
pip install -e .
```

### Audit an Anthropic / Claude Endpoint

Anthropic does not expose `logprobs`, so the CLI automatically uses native `/v1/messages` headers (`x-api-key`, `anthropic-version`) and relies on Layers 1, 3, and 4:

```bash
export ANTHROPIC_BASE_URL="https://your-claude-proxy.example.com"
export ANTHROPIC_API_KEY="sk-ant-..."

llm-audit --model claude-sonnet-4-6 --deep-context --context-tokens 16000
```

### Golden Baseline JSD Workflow (Catch Quantization / Weight Swaps)

1. Capture a golden baseline from an official or known-good endpoint:

```bash
OPENAI_API_KEY="sk-official..." llm-audit \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o \
  --baseline ./baselines.json
```

2. Audit any third-party proxy against that exact saved baseline:

```bash
llm-audit \
  --base-url https://proxy.example.com/v1 \
  --api-key "sk-proxy..." \
  --model gpt-4o \
  --baseline ./baselines.json \
  --deep-context
```

---

## Example Output

```text
=== LLM 4-Layer Fingerprint Audit ===
  Verdict        : GENUINE  (Score: 100/100)
  Provider       : openai  (https://api.openai.com/v1)
  Model          : requested `gpt-4o` -> returned `gpt-4o-2024-08-06`
  Latency        : 642 ms
  SysFingerprint : fp_a1b2c3d4e5
  Response ID    : chatcmpl-...
  Logprob Top-3  : 'nebula':0.614, 'star':0.241, 'comet':0.145 | JSD=0.0142
  Layer 3 Probes : 4/4 passed (seed=184920312)
  Layer 4 Context: PASS (~3596 tokens)
  Findings       : None (all active checks passed cleanly)
```

---

## CI / Monitoring Integration

Use `--json` for structured output and check the process exit code:

| Exit Code | Verdict | Meaning |
| :--- | :--- | :--- |
| `0` | `GENUINE` | Score `>= 80`, no hard failures or drift signals |
| `1` | `SUSPECT_DRIFT` | Soft drift (`system_fingerprint` change, moderate JSD `0.12–0.24`, or score `55–79`) |
| `2` | `DOWNGRADED` | Hard trigger (tier swap, cross-vendor shell leak, context truncation, or score `< 55`) |
| `3` | `ERROR` | Network/auth failure or invalid CLI arguments |

```bash
llm-audit --model gpt-4o --baseline ./baselines.json --json > report.json
echo "Exit code: $?"
```

---

## Dynamic Probe Rotation

Because published static prompts can be cached by an adversarial proxy, Layer 3 dynamically generates fresh loop constants, mutated repeated-letter words (e.g., `strawberrry`, `mississsippi`, `bookkeeeper`), string reversal tokens, arithmetic values, and Layer 4 passkeys on every invocation while computing the ground truth programmatically. Pass `--seed 42` whenever you want a reproducible run.

---

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Disclosure

I extracted and open-sourced this CLI from the continuous upstream monitoring system built for [Token World](https://token-world.org), a multi-key OpenAI & Anthropic API gateway designed with per-key failover and long-timeout streaming. Contributions—especially non-logprob fingerprinting ideas for Claude endpoints—are very welcome.

## License

MIT — see [LICENSE](LICENSE).
