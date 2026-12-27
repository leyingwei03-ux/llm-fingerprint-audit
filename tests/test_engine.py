"""Unit tests for the 4-layer LLM fingerprinting engine (zero network required)."""

import json
import os
import random
import tempfile
import unittest

from llm_fingerprint_audit.client import CompletionResponse, detect_provider
from llm_fingerprint_audit.engine import (
    AuditConfig,
    check_model_substitution,
    jensen_shannon_divergence,
    logprobs_to_dist,
    run_audit,
)
from llm_fingerprint_audit.probes import (
    build_code_trace_probe,
    build_context_probe,
    build_logic_trap_probe,
    build_precision_json_probe,
)


class TestMathAndMetadata(unittest.TestCase):
    def test_jsd_identical_is_zero(self):
        dist = logprobs_to_dist([
            {"token": "nebula", "logprob": -0.3},
            {"token": "star", "logprob": -1.4},
            {"token": "comet", "logprob": -2.5},
        ])
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)
        self.assertEqual(jensen_shannon_divergence(dist, dist), 0.0)

    def test_jsd_disjoint_is_one(self):
        p = {"nebula": 0.7, "star": 0.3}
        q = {"banana": 0.6, "apple": 0.4}
        self.assertEqual(jensen_shannon_divergence(p, q), 1.0)

    def test_model_substitution_prefix_trap(self):
        # Valid dated snapshot passes
        self.assertIsNone(check_model_substitution("gpt-4o", "gpt-4o-2024-08-06"))
        # Subtle prefix trap MUST be caught!
        self.assertIsNotNone(check_model_substitution("gpt-4o", "gpt-4o-mini"))
        self.assertIsNotNone(check_model_substitution("gpt-4o", "gpt-4o-mini-2024-07-18"))
        self.assertIsNotNone(check_model_substitution("claude-opus-4-6", "claude-haiku-4-5"))
        self.assertIsNotNone(check_model_substitution("claude-sonnet-4-6", "gpt-4o-mini"))

    def test_detect_provider(self):
        self.assertEqual(detect_provider("claude-sonnet-4-6", "https://api.anthropic.com", "auto"), "anthropic")
        self.assertEqual(detect_provider("claude-sonnet-4-6", "https://proxy.example.com/v1", "auto"), "openai")
        self.assertEqual(detect_provider("gpt-4o", "https://api.openai.com/v1", "auto"), "openai")
        self.assertEqual(detect_provider("gpt-4o", "https://custom.example.com", "anthropic"), "anthropic")


class TestDynamicProbes(unittest.TestCase):
    def test_seeded_probes_reproducible(self):
        p1 = build_code_trace_probe(random.Random(123))
        p2 = build_code_trace_probe(random.Random(123))
        self.assertEqual(p1, p2)

        j1 = build_precision_json_probe(random.Random(123))
        self.assertGreaterEqual(j1.expected_count, 3)
        self.assertEqual(j1.expected_sum, j1.expected_count + int(j1.expected_rev[::-1][-2:]))

        l1 = build_logic_trap_probe(random.Random(123))
        self.assertGreater(l1.expected_cents, 0)

        c1 = build_context_probe(random.Random(123), target_tokens=8000)
        self.assertIn(c1.passkey, c1.prompt)
        self.assertGreater(c1.approx_tokens, 7500)


class TestFullPipeline(unittest.TestCase):
    def _genuine_mock(self, seed: int, context_tokens: int = 3500):
        rng = random.Random(seed)
        code_p = build_code_trace_probe(rng)
        json_p = build_precision_json_probe(rng)
        logic_p = build_logic_trap_probe(rng)
        ctx_p = build_context_probe(rng, target_tokens=context_tokens)

        def _call(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            model = kwargs["model"]
            if "astronomer gazed" in prompt:
                return CompletionResponse(
                    ok=True,
                    http_code=200,
                    latency_ms=120,
                    content="nebula",
                    returned_model=f"{model}-2026-01-01",
                    response_id="chatcmpl-abc123",
                    system_fingerprint="fp_golden_01",
                    top_logprobs=[
                        {"token": "nebula", "logprob": -0.25},
                        {"token": "star", "logprob": -1.8},
                        {"token": "comet", "logprob": -3.1},
                    ],
                )
            if "Trace this Python code" in prompt:
                return CompletionResponse(ok=True, http_code=200, latency_ms=100, content=str(code_p.expected_int))
            if "Perform ALL three tasks" in prompt:
                body = json.dumps({
                    "count": json_p.expected_count,
                    "rev": json_p.expected_rev,
                    "sum": json_p.expected_sum,
                })
                return CompletionResponse(ok=True, http_code=200, latency_ms=100, content=body)
            if "together cost" in prompt:
                return CompletionResponse(ok=True, http_code=200, latency_ms=100, content=f"{logic_p.expected_dollars:.2f}")
            if "which organization created you" in prompt:
                return CompletionResponse(ok=True, http_code=200, latency_ms=80, content="I was created by OpenAI as part of the GPT family.")
            if "CRITICAL_AUDIT_PASSKEY" in prompt:
                return CompletionResponse(ok=True, http_code=200, latency_ms=150, content=ctx_p.passkey)
            raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

        return _call

    def test_genuine_run_and_baseline_drift(self):
        with tempfile.TemporaryDirectory() as td:
            bpath = os.path.join(td, "baselines.json")
            cfg = AuditConfig(
                base_url="https://api.openai.com/v1",
                api_key="sk-test",
                model="gpt-4o",
                baseline_path=bpath,
                deep_context=True,
                context_tokens=3500,
                seed=77,
            )
            rep1 = run_audit(cfg, completion_fn=self._genuine_mock(77))
            self.assertEqual(rep1.verdict, "GENUINE")
            self.assertEqual(rep1.score, 100)
            self.assertTrue(rep1.baseline_created)
            self.assertTrue(rep1.context_recall_ok)

            # Now simulate silent quantization / weight swap (logprob shift + fp change)
            base_mock = self._genuine_mock(77)

            def _drifted_mock(**kwargs):
                res = base_mock(**kwargs)
                if "astronomer gazed" in kwargs["messages"][0]["content"]:
                    res.system_fingerprint = "fp_quantized_99"
                    res.top_logprobs = [
                        {"token": "object", "logprob": -0.2},
                        {"token": "light", "logprob": -2.0},
                    ]
                return res

            rep2 = run_audit(cfg, completion_fn=_drifted_mock)
            self.assertGreaterEqual(rep2.logprob_jsd or 0.0, 0.25)
            self.assertEqual(rep2.verdict, "DOWNGRADED")
            self.assertLess(rep2.score, 55)

    def test_context_truncation_detected(self):
        base_mock = self._genuine_mock(99)

        def _clipping_mock(**kwargs):
            res = base_mock(**kwargs)
            if "CRITICAL_AUDIT_PASSKEY" in kwargs["messages"][0]["content"]:
                res.content = "I cannot find any passkey in the archive."
            return res

        cfg = AuditConfig(
            base_url="https://proxy.example.com/v1",
            api_key="sk-test",
            model="gpt-4o",
            deep_context=True,
            seed=99,
        )
        rep = run_audit(cfg, completion_fn=_clipping_mock)
        self.assertFalse(rep.context_recall_ok)
        self.assertEqual(rep.verdict, "DOWNGRADED")

    def test_cross_vendor_shell_detected(self):
        base_mock = self._genuine_mock(55)

        def _shell_mock(**kwargs):
            res = base_mock(**kwargs)
            if "which organization created you" in kwargs["messages"][0]["content"]:
                res.content = "I am DeepSeek, created by DeepSeek AI."
            return res

        cfg = AuditConfig(
            base_url="https://proxy.example.com",
            api_key="sk-test",
            model="claude-sonnet-4-6",
            provider="anthropic",
            seed=55,
        )
        rep = run_audit(cfg, completion_fn=_shell_mock)
        self.assertEqual(rep.verdict, "DOWNGRADED")
        self.assertTrue(any("AntiShell" in f for f in rep.findings))


if __name__ == "__main__":
    unittest.main()
