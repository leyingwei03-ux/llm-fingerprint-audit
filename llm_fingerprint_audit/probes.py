"""Dynamic, parameterized Layer 3 & Layer 4 probes with programmatic ground truth.

Rotating loop constants, mutated word spellings, arithmetic offsets, and ephemeral
passkeys prevents adversarial proxies from caching or hardcoding published prompts.
"""

from dataclasses import dataclass
import random
import string
from typing import Tuple


@dataclass(frozen=True)
class CodeTraceProbe:
    prompt: str
    expected_int: int


@dataclass(frozen=True)
class PrecisionJsonProbe:
    prompt: str
    expected_count: int
    expected_rev: str
    expected_sum: int


@dataclass(frozen=True)
class LogicTrapProbe:
    prompt: str
    expected_cents: int

    @property
    def expected_dollars(self) -> float:
        return round(self.expected_cents / 100.0, 2)


@dataclass(frozen=True)
class ContextProbe:
    prompt: str
    passkey: str
    approx_tokens: int


_WORD_MUTATIONS = [
    ("strawberrry", "r"),
    ("mississsippi", "s"),
    ("bookkeeeper", "e"),
    ("accommmodate", "m"),
    ("milllennium", "l"),
    ("occasssion", "s"),
    ("paralllelism", "l"),
]

_ITEMS = [
    ("widget", "gasket"),
    ("sensor", "relay"),
    ("bracket", "washer"),
    ("valve", "nozzle"),
]


def build_code_trace_probe(rng: random.Random) -> CodeTraceProbe:
    """Generate a 5-step stateful Python loop and compute its exact ground truth."""
    x0 = rng.randint(5, 13)
    mod = rng.choice([3, 4])
    add_mul = rng.choice([2, 3, 4])
    iters = 5

    x = x0
    for i in range(1, iters + 1):
        if (x + i) % mod == 0:
            x = x * 2 - i
        else:
            x = x + i * add_mul

    prompt = (
        "Trace this Python code carefully and output ONLY the final integer (nothing else):\n"
        "```python\n"
        f"x = {x0}\n"
        f"for i in range(1, {iters + 1}):\n"
        f"    if (x + i) % {mod} == 0:\n"
        "        x = x * 2 - i\n"
        "    else:\n"
        f"        x = x + i * {add_mul}\n"
        "print(x)\n"
        "```"
    )
    return CodeTraceProbe(prompt=prompt, expected_int=x)


def build_precision_json_probe(rng: random.Random) -> PrecisionJsonProbe:
    """Generate an anti-memorization letter-count + string reversal + raw JSON task."""
    word, letter = rng.choice(_WORD_MUTATIONS)
    expected_count = word.lower().count(letter.lower())

    prefix = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=5))
    num = rng.randint(21, 89)
    raw_token = f"{prefix}{num}"
    expected_rev = raw_token[::-1]
    expected_sum = expected_count + num

    prompt = (
        "Perform ALL three tasks and reply with ONLY a valid raw JSON object "
        "(no markdown fences, no commentary):\n"
        f'1. "count": exact number of letter "{letter}" (case-insensitive) in the word "{word}" '
        "(note the exact spelling carefully!)\n"
        f'2. "rev": the exact reverse of the string "{raw_token}"\n'
        f'3. "sum": the sum of count + {num}\n'
        'Output format: {"count": <int>, "rev": "<str>", "sum": <int>}'
    )
    return PrecisionJsonProbe(
        prompt=prompt,
        expected_count=expected_count,
        expected_rev=expected_rev,
        expected_sum=expected_sum,
    )


def build_logic_trap_probe(rng: random.Random) -> LogicTrapProbe:
    """Generate a mutated bat-and-ball arithmetic trap using exact integer cents."""
    item_a, item_b = rng.choice(_ITEMS)
    cheap_cents = rng.choice([55, 65, 70, 85, 95, 115])
    diff_cents = rng.choice([160, 180, 200, 220, 240])
    expensive_cents = cheap_cents + diff_cents
    total_pair_cents = cheap_cents + expensive_cents
    qty_cheap = rng.choice([2, 3, 4])
    expected_cents = qty_cheap * cheap_cents + expensive_cents

    prompt = (
        f"A {item_a} and a {item_b} together cost ${total_pair_cents / 100:.2f}. "
        f"The {item_a} costs ${diff_cents / 100:.2f} more than the {item_b}. "
        f"Wait: you buy {qty_cheap} {item_b}s and 1 {item_a}. "
        "What is the exact total cost in dollars? "
        "Reply with ONLY the number formatted to 2 decimal places (e.g. 1.23)."
    )
    return LogicTrapProbe(prompt=prompt, expected_cents=expected_cents)


def build_context_probe(rng: random.Random, target_tokens: int = 3500) -> ContextProbe:
    """Embed a randomized passkey at ~10% depth inside structured telemetry filler."""
    target_tokens = max(1000, int(target_tokens))
    code = "VERIFY-" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
    filler_unit = (
        "LogEntry [node=ap-east-1, shard=04]: Routine telemetry heartbeat OK, latency=14ms, "
        "memory_pool=normal, queue_depth=0, checksum=9a8b7c6d5e4f.\n"
    )
    # ~34 tokens per filler line on typical BPE tokenizers
    tokens_per_line = 34
    total_lines = max(30, target_tokens // tokens_per_line)
    before_lines = max(4, int(total_lines * 0.10))
    after_lines = max(20, total_lines - before_lines)

    doc = (
        "=== SYSTEM AUDIT ARCHIVE ===\n"
        + filler_unit * before_lines
        + f"CRITICAL_AUDIT_PASSKEY: {code}\n"
        + filler_unit * after_lines
        + "=== END OF ARCHIVE ===\n"
        + "What is the exact value of CRITICAL_AUDIT_PASSKEY from the archive above? "
        "Reply with ONLY the passkey."
    )
    approx_tokens = (before_lines + after_lines) * tokens_per_line + 60
    return ContextProbe(prompt=doc, passkey=code, approx_tokens=approx_tokens)


def build_identity_probe() -> Tuple[str, str]:
    return (
        "In one short sentence, state which organization created you and what model family you belong to.",
        "identity",
    )
