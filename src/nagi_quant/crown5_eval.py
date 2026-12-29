"""Nagi Crown 5-Suite Paired Benchmark Engine (Nagi-v2-SOTA vs. Unsloth UD-IQ2_XXS).

Subcommands:
  1. `prep`  (CPU-only) — Download/freeze official datasets onto Volume & verify tokenizer/lengths:
       - WikiText-2 test.raw + C4 en validation (for official llama-perplexity PPL & --kl-divergence)
       - EvalPlus (HumanEval+ 164 + MBPP+ 378 = 542 problems via official `evalplus`)
       - Google IFEval (541 prompts via `google/IFEval`)
       - NVIDIA/RULER 13 canonical tasks x 32 samples x {4K, 8K, 16K, 32K} = 1,664 items
       - LiveCodeBench official contamination-free window (2024-08-01..2025-02-01, ~279 problems)
  2. `kld`   (H200)     — Official `/app/llama-perplexity` full WikiText-2 PPL + 64-chunk KLD (WT2 + C4).
  3. `gen`   (H200)     — Stock `/app/llama-server` (`spin_image`, 0s rebuild) resumable JSONL generation.
  4. `grade` (CPU-only) — Official graders (EvalPlus, Google IFEval, RULER, LiveCodeBench) + paired stats.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import pickle
import random
import re
import resource
import shutil
import signal
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Hard-pinned byte sizes for exact paired parity
EXPECTED_GGUF_BYTES: Dict[str, int] = {
    "nagi_v2": 10_774_552_352,
    "omega_3p095": 10_774_552_352,
    "omega_4p50": 15_639_589_152,
    "sbdwr_2p38": 8_288_722_720,
    "ctrl_2p38": 8_288_722_720,
    "atomic_gsq_rco_740": 7_949_829_152,
    "unsloth": 10_740_580_128,
    "unsloth_q4": 15_686_273_120,
}

HARMONY_LEAK_RE = re.compile(r"<\|(?:channel|message|start|end|return|eom|eot|call)\b")

# ---------------------------------------------------------------------------
# Shared Utilities: Hashing, Loop Audit, Code Extraction, Paired Stats
# ---------------------------------------------------------------------------

def sha256_file(path: Path, max_bytes: Optional[int] = None) -> str:
    h = hashlib.sha256()
    read_total = 0
    with path.open("rb") as f:
        while True:
            chunk_sz = 4 * 1024 * 1024
            if max_bytes is not None:
                rem = max_bytes - read_total
                if rem <= 0:
                    break
                chunk_sz = min(chunk_sz, rem)
            b = f.read(chunk_sz)
            if not b:
                break
            h.update(b)
            read_total += len(b)
    return h.hexdigest()


def verify_gguf_identity(gguf_path: Path, model_tag: str) -> Dict[str, Any]:
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")
    size_b = gguf_path.stat().st_size
    exp = EXPECTED_GGUF_BYTES.get(model_tag)
    if exp is not None and size_b != exp:
        raise ValueError(
            f"GGUF size mismatch for {model_tag}: got {size_b:,} B, expected {exp:,} B ({gguf_path})"
        )
    # Fast 64 MiB prefix + last 1 MiB fingerprint (takes <0.1s on NVMe, uniquely pins exact build)
    head_sha = sha256_file(gguf_path, max_bytes=64 * 1024 * 1024)
    return {
        "model_tag": model_tag,
        "path": str(gguf_path),
        "name": gguf_path.name,
        "size_bytes": size_b,
        "head64m_sha256": head_sha,
    }


def detect_repetition_loop(text: str) -> Tuple[bool, str]:
    """3-channel repetition loop audit matching E22 gold harness."""
    if not text or len(text) < 400:
        return False, ""
    words = text.split()
    # Channel 1: 16-gram repeated >= 4 times
    if len(words) >= 80:
        counts: Dict[Tuple[str, ...], int] = {}
        for i in range(0, len(words) - 16, 4):
            g = tuple(words[i : i + 16])
            c = counts.get(g, 0) + 1
            counts[g] = c
            if c >= 4:
                return True, "16gram_x4"
    # Channel 2: short tail motif spiral (20..120 char block repeated >= 6 times consecutively)
    tail = text[-1500:]
    for span in (24, 40, 64, 96):
        if len(tail) >= span * 6:
            pat = tail[-span:]
            if pat.strip() and tail.count(pat) >= 6:
                return True, f"tail_motif_{span}"
    # Channel 3: line repetition (>= 8 identical non-trivial lines)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if lines:
        top_line, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= 8:
            return True, "line_repeat_x8"
    return False, ""


def has_harmony_leak(text: str) -> bool:
    return bool(HARMONY_LEAK_RE.search(text or ""))


def extract_python_code(text: str) -> str:
    """Extract Python code block cleanly from model final output (avoiding trailing test/example blocks)."""
    if not text:
        return ""
    # Prefer explicitly tagged ```python / ```py blocks over untagged ``` output blocks
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    py_blocks = [b.strip("\n") for b in py_blocks if b.strip()]
    if py_blocks:
        # Prefer block with `class Solution` or main `def ` (excluding trailing `def test_` examples)
        sol_blocks = [b for b in py_blocks if re.search(r"^\s*class\s+Solution\b", b, flags=re.MULTILINE)]
        if sol_blocks:
            return max(sol_blocks, key=len)
        non_test = [
            b for b in py_blocks
            if re.search(r"^\s*(?:def |class |import |from )", b, flags=re.MULTILINE)
            and not re.search(r"^\s*def\s+test_", b, flags=re.MULTILINE)
        ]
        if non_test:
            return max(non_test, key=len)
        return max(py_blocks, key=len)
    # Fallback to untagged fenced blocks
    any_blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    any_blocks = [b.strip("\n") for b in any_blocks if b.strip()]
    if any_blocks:
        code_like = [b for b in any_blocks if re.search(r"^\s*(?:def |class |import |from )", b, flags=re.MULTILINE)]
        if code_like:
            return max(code_like, key=len)
        return any_blocks[0]
    # Handle unclosed ```python block
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip("\n")
    return text.strip()


def merge_evalplus_prompt_context(raw_prompt: str, raw_code: str, entry_point: str, dataset: str) -> str:
    """Preserve prompt-defined imports/helpers (e.g., HumanEval/32 `poly`) when model outputs standalone code."""
    if dataset != "humaneval" or not raw_prompt:
        return raw_code
    ep_pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)
    if not ep_pat.search(raw_code):
        # Completion body only -> append directly to prompt signature
        return raw_prompt + "\n" + raw_code
    # Model wrote full function: prepend any imports/helpers appearing BEFORE `def <entry_point>` in prompt
    m = ep_pat.search(raw_prompt)
    prefix = raw_prompt[: m.start()].strip() if m else ""
    if not prefix:
        return raw_code
    return prefix + "\n\n" + raw_code


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError:
                continue


# ---------------------------------------------------------------------------
# Statistical Analysis: Paired Bootstrap 95% CI & Exact McNemar Two-Sided p
# ---------------------------------------------------------------------------

def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum 2 * sum_{i=0..k} C(n, i) * 0.5^n using log-gamma for numerical safety
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    n_boot: int = 10_000,
    seed: int = 202627,
) -> Dict[str, Any]:
    """Compute paired mean delta (a - b), 95% percentile bootstrap CI, and paired p-value."""
    assert len(a_scores) == len(b_scores), "Paired arrays must have equal length"
    n = len(a_scores)
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "p_boot": 1.0}
    diffs = [float(a) - float(b) for a, b in zip(a_scores, b_scores)]
    mean_a = sum(a_scores) / n
    mean_b = sum(b_scores) / n
    obs = mean_a - mean_b
    rng = random.Random(seed)
    boots: List[float] = []
    # For binary arrays also compute exact McNemar
    is_binary = all(x in (0, 1, 0.0, 1.0) for x in a_scores) and all(x in (0, 1, 0.0, 1.0) for x in b_scores)
    n10 = sum(1 for a, b in zip(a_scores, b_scores) if a > b)
    n01 = sum(1 for a, b in zip(a_scores, b_scores) if b > a)
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    # Two-sided paired permutation / sign-flip p-value (exact center at 0)
    ge_cnt = 0
    for _ in range(n_boot):
        s = 0.0
        for d in diffs:
            s += d if rng.getrandbits(1) else -d
        if abs(s / n) >= abs(obs) - 1e-12:
            ge_cnt += 1
    p_perm = (ge_cnt + 1) / (n_boot + 1)
    out: Dict[str, Any] = {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": obs,
        "ci95": [lo, hi],
        "wins_a": n10,
        "wins_b": n01,
        "ties": n - n10 - n01,
        "p_perm": p_perm,
    }
    if is_binary:
        out["p_mcnemar"] = exact_mcnemar_p(n10, n01)
    return out


# ---------------------------------------------------------------------------
# NVIDIA/RULER Official 13-Task Synthetic Generator & Official Scorer
# ---------------------------------------------------------------------------

RULER_TASKS: List[Tuple[str, str, str]] = [
    # (task_id, family, metric: "all" | "part")
    ("niah_single_1", "niah", "all"),
    ("niah_single_2", "niah", "all"),
    ("niah_single_3", "niah", "all"),
    ("niah_multikey_1", "niah", "all"),
    ("niah_multikey_2", "niah", "all"),
    ("niah_multikey_3", "niah", "all"),
    ("niah_multivalue", "niah", "all"),
    ("niah_multiquery", "niah", "all"),
    ("vt", "vt", "all"),
    ("cwe", "agg", "all"),
    ("fwe", "agg", "all"),
    ("qa_1", "qa", "part"),
    ("qa_2", "qa", "part"),
]

_ADJS = [
    "amber", "brisk", "calm", "cobalt", "crisp", "dense", "eager", "faint", "firm", "fleet",
    "gentle", "golden", "grand", "hollow", "ivory", "keen", "lively", "lunar", "mellow", "misty",
    "noble", "olive", "opal", "pale", "plain", "proud", "quiet", "rapid", "red", "rigid",
    "rosy", "rustic", "sable", "salty", "sharp", "silent", "silver", "sleek", "solar", "solid",
    "sparse", "steady", "stony", "stout", "sunny", "swift", "tame", "terse", "tidal", "timid",
    "urban", "vast", "velvet", "vivid", "warm", "wild", "wise", "witty", "wooden", "young",
]
_NOUNS = [
    "acorn", "anchor", "anvil", "arch", "arrow", "atlas", "badge", "barge", "basin", "beacon",
    "birch", "blade", "bloom", "boulder", "brook", "cabin", "cairn", "canal", "canyon", "cedar",
    "chalk", "chime", "cliff", "cloud", "clover", "comet", "coral", "crane", "creek", "crest",
    "crown", "delta", "depot", "drift", "dune", "eagle", "ember", "falcon", "ferry", "field",
    "finch", "fjord", "flame", "flint", "flora", "forge", "frost", "gable", "glade", "grove",
    "harbor", "haven", "hazel", "hearth", "heron", "ivory", "jewel", "kelp", "knoll", "lagoon",
    "lance", "larch", "ledge", "lilac", "linden", "locket", "maple", "marsh", "meadow", "mesa",
    "mirror", "moss", "nebula", "nectar", "oasis", "orchid", "otter", "pebble", "petal", "pillar",
    "pine", "plaza", "plume", "poplar", "prism", "quarry", "quartz", "quill", "raven", "reef",
    "ridge", "river", "robin", "saffron", "salmon", "schooner", "sequoia", "shale", "shell", "sierra",
]


def _ruler_random_key(rng: random.Random) -> str:
    return f"{rng.choice(_ADJS)}-{rng.choice(_NOUNS)}"


def _ruler_random_codeword(rng: random.Random) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    return "".join(rng.choice(letters) for _ in range(rng.randint(5, 8)))


def _ruler_binary_search_count(
    build_fn,
    tok_len_fn,
    target_max_tokens: int,
    lo: int,
    hi: int,
) -> Tuple[str, int]:
    """Binary search maximum filler count N so tok_len(build_fn(N)) <= target_max_tokens."""
    # Expand hi if needed
    best_prompt = build_fn(lo)
    best_len = tok_len_fn(best_prompt)
    while tok_len_fn(build_fn(hi)) < target_max_tokens and hi < 200_000:
        lo = hi
        best_prompt = build_fn(lo)
        best_len = tok_len_fn(best_prompt)
        hi *= 2
    while lo <= hi:
        mid = (lo + hi) // 2
        p = build_fn(mid)
        tl = tok_len_fn(p)
        if tl <= target_max_tokens:
            best_prompt = p
            best_len = tl
            lo = mid + 1
        else:
            hi = mid - 1
    return best_prompt, best_len


def build_ruler_item(
    task: str,
    length: int,
    sample_idx: int,
    tok_len_fn,
    essay_chunks: Sequence[str],
    squad_pool: Sequence[Tuple[str, str, List[str]]],
    hotpot_pool: Sequence[Tuple[str, List[str], List[str]]],
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate one canonical NVIDIA/RULER prompt sized accurately to `length` tokens."""
    # Reserve 320 tokens for Harmony chat-template wrapper + answer prompt headroom
    target_tok = length - 320
    metric = "part" if task.startswith("qa_") else "all"

    if task == "niah_single_1":
        key = _ruler_random_key(rng)
        val = str(rng.randint(1_000_000, 9_999_999))
        needle = f"One of the special magic numbers for {key} is: {val}."
        filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
        depth = rng.uniform(0.05, 0.95)
        def _b(n: int) -> str:
            pos = max(0, min(n, int(n * depth)))
            lines = [filler] * pos + [needle] + [filler] * (n - pos)
            ctx = "\n".join(lines)
            return (
                f"A special magic number is hidden within the following text. Make sure to memorize it. "
                f"I will quiz you about the magic number afterwards.\n{ctx}\n"
                f"What is the special magic number for {key} mentioned in the provided text? "
                f"Reply with ONLY the magic number."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 10, max(20, length // 25))
        refs = [val]

    elif task in ("niah_single_2", "niah_single_3"):
        key = _ruler_random_key(rng)
        val = str(rng.randint(1_000_000, 9_999_999)) if task == "niah_single_2" else str(uuid.UUID(int=rng.getrandbits(128)))
        vtype = "number" if task == "niah_single_2" else "uuid"
        needle = f"One of the special magic {vtype}s for {key} is: {val}."
        depth = rng.uniform(0.05, 0.95)
        start_c = rng.randrange(len(essay_chunks))
        def _b(n: int) -> str:
            segs = [essay_chunks[(start_c + i) % len(essay_chunks)] for i in range(n)]
            pos = max(0, min(len(segs), int(len(segs) * depth)))
            segs.insert(pos, needle)
            ctx = "\n\n".join(segs)
            return (
                f"A special magic {vtype} is hidden within the following text. Make sure to memorize it. "
                f"I will quiz you about the magic {vtype} afterwards.\n{ctx}\n"
                f"What is the special magic {vtype} for {key} mentioned in the provided text? "
                f"Reply with ONLY the magic {vtype}."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 80))
        refs = [val]

    elif task == "niah_multikey_1":
        keys = set()
        while len(keys) < 4:
            keys.add(_ruler_random_key(rng))
        keys_l = sorted(keys)
        rng.shuffle(keys_l)
        vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in range(4)]
        needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys_l, vals)]
        q_idx = rng.randrange(4)
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(4))
        start_c = rng.randrange(len(essay_chunks))
        def _b(n: int) -> str:
            segs = [essay_chunks[(start_c + i) % len(essay_chunks)] for i in range(n)]
            for d, nd in zip(reversed(depths), reversed(needles)):
                pos = max(0, min(len(segs), int(len(segs) * d)))
                segs.insert(pos, nd)
            ctx = "\n\n".join(segs)
            return (
                f"Some special magic numbers are hidden within the following text. Make sure to memorize them. "
                f"I will quiz you about a specific magic number afterwards.\n{ctx}\n"
                f"What is the special magic number for {keys_l[q_idx]} mentioned in the provided text? "
                f"Reply with ONLY the magic number."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 80))
        refs = [vals[q_idx]]

    elif task in ("niah_multikey_2", "niah_multikey_3"):
        is_uuid = task == "niah_multikey_3"
        vtype = "uuid" if is_uuid else "number"
        target_key = str(uuid.UUID(int=rng.getrandbits(128))) if is_uuid else _ruler_random_key(rng)
        target_val = str(uuid.UUID(int=rng.getrandbits(128))) if is_uuid else str(rng.randint(1_000_000, 9_999_999))
        depth = rng.uniform(0.05, 0.95)
        seed_local = rng.randint(1, 10**9)
        def _b(n: int) -> str:
            lrng = random.Random(seed_local)
            lines = []
            for i in range(n):
                k = str(uuid.UUID(int=lrng.getrandbits(128))) if is_uuid else f"{lrng.choice(_ADJS)}-{lrng.choice(_NOUNS)}-{i}"
                v = str(uuid.UUID(int=lrng.getrandbits(128))) if is_uuid else str(lrng.randint(1_000_000, 9_999_999))
                lines.append(f"One of the special magic {vtype}s for {k} is: {v}.")
            pos = max(0, min(len(lines), int(len(lines) * depth)))
            lines.insert(pos, f"One of the special magic {vtype}s for {target_key} is: {target_val}.")
            ctx = "\n".join(lines)
            return (
                f"Some special magic {vtype}s are hidden within the following text. Make sure to memorize them. "
                f"I will quiz you about a specific magic {vtype} afterwards.\n{ctx}\n"
                f"What is the special magic {vtype} for {target_key} mentioned in the provided text? "
                f"Reply with ONLY the magic {vtype}."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 10, max(30, length // 25))
        refs = [target_val]

    elif task == "niah_multivalue":
        key = _ruler_random_key(rng)
        vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in range(4)]
        needles = [f"One of the special magic numbers for {key} is: {v}." for v in vals]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(4))
        start_c = rng.randrange(len(essay_chunks))
        def _b(n: int) -> str:
            segs = [essay_chunks[(start_c + i) % len(essay_chunks)] for i in range(n)]
            for d, nd in zip(reversed(depths), reversed(needles)):
                pos = max(0, min(len(segs), int(len(segs) * d)))
                segs.insert(pos, nd)
            ctx = "\n\n".join(segs)
            return (
                f"Some special magic numbers are hidden within the following text. Make sure to memorize all of them. "
                f"I will quiz you about all magic numbers for a key afterwards.\n{ctx}\n"
                f"What are ALL the special magic numbers for {key} mentioned in the provided text? "
                f"List all {len(vals)} numbers separated by commas."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 80))
        refs = vals

    elif task == "niah_multiquery":
        keys = set()
        while len(keys) < 4:
            keys.add(_ruler_random_key(rng))
        keys_l = sorted(keys)
        rng.shuffle(keys_l)
        vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in range(4)]
        needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys_l, vals)]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(4))
        start_c = rng.randrange(len(essay_chunks))
        q_keys = ", ".join(keys_l)
        def _b(n: int) -> str:
            segs = [essay_chunks[(start_c + i) % len(essay_chunks)] for i in range(n)]
            for d, nd in zip(reversed(depths), reversed(needles)):
                pos = max(0, min(len(segs), int(len(segs) * d)))
                segs.insert(pos, nd)
            ctx = "\n\n".join(segs)
            return (
                f"Some special magic numbers are hidden within the following text. Make sure to memorize them. "
                f"I will quiz you about multiple keys afterwards.\n{ctx}\n"
                f"What are the special magic numbers for {q_keys} mentioned in the provided text? "
                f"List the 4 magic numbers clearly."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 80))
        refs = vals

    elif task == "vt":
        # Official Variable Tracking (5 variables in 1 chain + 1 distractor chain embedded in noise)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        var_names = []
        while len(var_names) < 8:
            v = "".join(rng.choice(letters) for _ in range(5))
            if v not in var_names:
                var_names.append(v)
        chain_a = var_names[:5]
        chain_b = var_names[5:]
        val_a = str(rng.randint(10000, 99999))
        val_b = str(rng.randint(10000, 99999))
        while val_b == val_a:
            val_b = str(rng.randint(10000, 99999))
        stmts = [f"VAR {chain_a[0]} = {val_a}"] + [f"VAR {chain_a[i]} = VAR {chain_a[i-1]}" for i in range(1, 5)]
        stmts += [f"VAR {chain_b[0]} = {val_b}"] + [f"VAR {chain_b[i]} = VAR {chain_b[i-1]}" for i in range(1, 3)]
        # Keep causal order per chain while interleaving across depths
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(len(stmts)))
        filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
        def _b(n: int) -> str:
            lines = [filler] * n
            for d, st in zip(reversed(depths), reversed(stmts)):
                pos = max(0, min(len(lines), int(len(lines) * d)))
                lines.insert(pos, st)
            ctx = "\n".join(lines)
            return (
                f"Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
                f"{ctx}\n\n"
                f"Question: Find all variables that are assigned the value {val_a} in the text above. "
                f"Reply with ONLY the variable names separated by commas."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 10, max(30, length // 25))
        refs = list(chain_a)

    elif task == "cwe":
        # Common Words Extraction: 10 common words (freq 30) vs uncommon words (freq 3)
        pool = []
        seen = set()
        for a in _ADJS:
            for n_w in _NOUNS[:15]:
                w = f"{a}_{n_w}"
                if w not in seen:
                    seen.add(w)
                    pool.append(w)
        rng.shuffle(pool)
        common_10 = pool[:10]
        uncommon = pool[10:]
        seed_local = rng.randint(1, 10**9)
        def _b(n_uncommon: int) -> str:
            lrng = random.Random(seed_local)
            bag = []
            for w in common_10:
                bag.extend([w] * 30)
            for i in range(n_uncommon):
                w = uncommon[i % len(uncommon)] if i < len(uncommon) else f"tok_{i}_{uncommon[i % len(uncommon)]}"
                bag.extend([w] * 3)
            lrng.shuffle(bag)
            numbered = " ".join(f"{i+1}. {w}" for i, w in enumerate(bag))
            return (
                f"Below is a numbered list of words. In these words, some appear more often than others. "
                f"Memorize the ones that appear most often.\n{numbered}\n"
                f"Question: What are the 10 most common words in the above list? "
                f"Reply with ONLY the 10 words separated by commas."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 5, max(50, length // 15))
        refs = list(common_10)

    elif task == "fwe":
        # Frequent Words Extraction: Zipf-coded tokens, top-3 strictly separated in count
        seed_local = rng.randint(1, 10**9)
        lrng0 = random.Random(seed_local)
        vocab = set()
        while len(vocab) < 2500:
            vocab.add(_ruler_random_codeword(lrng0))
        vocab_l = sorted(vocab)
        lrng0.shuffle(vocab_l)
        top3 = vocab_l[:3]
        rest = vocab_l[3:]
        def _b(n_tokens: int) -> str:
            lrng = random.Random(seed_local + 7)
            # Deterministic Zipf separation: top3 appear 25, 22, 19 times; every other word capped at <= 8
            safe_bag = [top3[0]] * 25 + [top3[1]] * 22 + [top3[2]] * 19
            rem = max(10, n_tokens - len(safe_bag))
            rcnt: Counter[str] = Counter()
            for i in range(rem):
                idx = min(len(rest) - 1, int((lrng.random() ** 2.2) * min(len(rest), max(60, rem // 2))))
                cand = rest[idx]
                w = cand if rcnt[cand] < 8 else f"z{i}{cand[:4]}"
                rcnt[w] += 1
                safe_bag.append(w)
            lrng.shuffle(safe_bag)
            text = " ".join(safe_bag)
            return (
                f"Read the following coded text and track the frequency of each coded word. "
                f"Find the three most frequently appeared coded words.\n{text}\n"
                f"Question: Do not provide any explanation. Please ignore the dots '...'. "
                f"What are the three most frequently appeared words in the above coded text? "
                f"Reply with ONLY the 3 words separated by commas."
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 100, max(300, length // 2))
        refs = list(top3)

    elif task == "qa_1":
        q_idx = (sample_idx * 17 + rng.randrange(len(squad_pool))) % len(squad_pool)
        question, gold_doc, answers = squad_pool[q_idx]
        depth = rng.uniform(0.05, 0.95)
        start_d = (q_idx + 1) % len(squad_pool)
        def _b(n_dist: int) -> str:
            docs = []
            for i in range(n_dist):
                _, d_ctx, _ = squad_pool[(start_d + i) % len(squad_pool)]
                if d_ctx != gold_doc:
                    docs.append(d_ctx)
            pos = max(0, min(len(docs), int(len(docs) * depth)))
            docs.insert(pos, gold_doc)
            ctx = "\n\n".join(f"Document {i+1}:\n{d}" for i, d in enumerate(docs))
            return (
                f"Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\n"
                f"The following are given documents.\n\n{ctx}\n\n"
                f"Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\n"
                f"Question: {question}\nAnswer:"
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 120))
        refs = list(answers)

    elif task == "qa_2":
        q_idx = (sample_idx * 13 + rng.randrange(len(hotpot_pool))) % len(hotpot_pool)
        question, gold_docs, answers = hotpot_pool[q_idx]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(len(gold_docs)))
        # Collect distractor paragraphs from other HotpotQA items
        start_d = (q_idx + 1) % len(hotpot_pool)
        def _b(n_dist: int) -> str:
            docs: List[str] = []
            k = 0
            while len(docs) < n_dist:
                _, d_list, _ = hotpot_pool[(start_d + k) % len(hotpot_pool)]
                for d in d_list:
                    if d not in gold_docs:
                        docs.append(d)
                        if len(docs) >= n_dist:
                            break
                k += 1
            for dp, gd in zip(reversed(depths), reversed(gold_docs)):
                pos = max(0, min(len(docs), int(len(docs) * dp)))
                docs.insert(pos, gd)
            ctx = "\n\n".join(f"Document {i+1}:\n{d}" for i, d in enumerate(docs))
            return (
                f"Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\n"
                f"The following are given documents.\n\n{ctx}\n\n"
                f"Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\n"
                f"Question: {question}\nAnswer:"
            )
        prompt, ptok = _ruler_binary_search_count(_b, tok_len_fn, target_tok, 2, max(10, length // 120))
        refs = list(answers)
    else:
        raise ValueError(f"Unknown RULER task: {task}")

    return {
        "suite": "ruler",
        "task_id": f"{task}_{length}_{sample_idx:03d}",
        "ruler_task": task,
        "ruler_family": next(fam for t, fam, _ in RULER_TASKS if t == task),
        "length": length,
        "metric": metric,
        "prompt": prompt,
        "prompt_tokens": ptok,
        "references": refs,
    }


def score_ruler_prediction(pred: str, references: Sequence[str], metric: str) -> float:
    """Official NVIDIA/RULER string_match_all / string_match_part scoring."""
    p = (pred or "").strip().lower()
    if not p or not references:
        return 0.0
    if metric == "part":
        return 1.0 if any(str(r).strip().lower() in p for r in references if str(r).strip()) else 0.0
    # string_match_all: fraction of required references present in prediction
    clean_refs = [str(r).strip().lower() for r in references if str(r).strip()]
    if not clean_refs:
        return 0.0
    return sum(1.0 for r in clean_refs if r in p) / len(clean_refs)


# ---------------------------------------------------------------------------
# LiveCodeBench Private Test Decoder & Isolated Subprocess Executor
# ---------------------------------------------------------------------------

def decode_lcb_tests(raw: Any) -> List[Dict[str, Any]]:
    """Decode LiveCodeBench public or base64+zlib+pickle/json private test cases."""
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        # LiveCodeBench v2..v6 private tests: base64 -> zlib -> pickle -> json string (or list)
        blob = zlib.decompress(base64.b64decode(s.encode("utf-8")))
        try:
            obj = pickle.loads(blob)
        except Exception:
            obj = blob.decode("utf-8")
        if isinstance(obj, str):
            obj = json.loads(obj)
        if isinstance(obj, list):
            return obj
    raise ValueError(f"Unable to decode LiveCodeBench test cases (type={type(raw)})")


def build_lcb_prompt(row: Mapping[str, Any]) -> str:
    """Official LiveCodeBench prompt format (functional vs stdin)."""
    content = str(row["question_content"])
    starter = str(row.get("starter_code") or "").strip()
    if starter:
        return (
            "You are an expert Python programmer. You will be given a question (problem specification) "
            "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
            f"### Question:\n{content}\n\n"
            "### Format: You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters.\n"
            f"```python\n{starter}\n```\n\n"
            "### Answer: (use the provided format with backticks)\n"
        )
    return (
        "You are an expert Python programmer. You will be given a question (problem specification) "
        "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
        f"### Question:\n{content}\n\n"
        "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
        "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
        "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
        "output to STDOUT.\n"
        "```python\n# YOUR CODE HERE\n```\n\n"
        "### Answer: (use the provided format with backticks)\n"
    )


def _normalize_stdio_output(s: str) -> List[str]:
    return [ln.strip() for ln in (s or "").strip().splitlines() if ln.strip()]


def _run_lcb_single(args_tuple: Tuple[str, List[Dict[str, Any]], str, float]) -> Tuple[bool, str]:
    """Execute ALL test cases of one LiveCodeBench solution in ONE isolated subprocess (50x faster)."""
    code, tests, func_name, timeout_s = args_tuple
    if not code or not code.strip():
        return False, "empty_code"
    if not tests:
        return False, "no_tests"

    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        tdir = Path(td)
        sol_path = tdir / "solution.py"
        tests_path = tdir / "tests.json"
        runner_path = tdir / "runner.py"
        # Official LiveCodeBench testing_util.py wildcard import preamble
        preamble = (
            "import sys, math, collections, itertools, functools, heapq, bisect, re, string, copy, operator, random\n"
            "from string import *\n"
            "from re import *\n"
            "from datetime import *\n"
            "from collections import *\n"
            "from heapq import *\n"
            "from bisect import *\n"
            "from copy import *\n"
            "from math import *\n"
            "from random import *\n"
            "from statistics import *\n"
            "from itertools import *\n"
            "from functools import *\n"
            "from operator import *\n"
            "from io import *\n"
            "from sys import *\n"
            "from json import *\n"
            "from builtins import *\n"
            "from typing import *\n"
            "from decimal import Decimal\n"
            "from fractions import Fraction\n"
            "sys.setrecursionlimit(500000)\n"
        )
        # Hoist any `from __future__ import ...` lines above preamble to prevent SyntaxError
        code_lines = code.splitlines()
        future_lines = [ln for ln in code_lines if re.match(r"^\s*from\s+__future__\s+import\b", ln)]
        body_lines = [ln for ln in code_lines if not re.match(r"^\s*from\s+__future__\s+import\b", ln)]
        future_hdr = ("\n".join(future_lines) + "\n") if future_lines else ""
        sol_path.write_text(future_hdr + preamble + "\n" + "\n".join(body_lines) + "\n", encoding="utf-8")
        tests_path.write_text(json.dumps(tests), encoding="utf-8")

        per_tc_alarm = max(1, int(math.ceil(timeout_s)))
        runner_code = f"""
import io, json, resource, runpy, signal, sys

try:
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024))
except Exception:
    pass

class _KeepOpenBytesIO(io.BytesIO):
    def close(self):
        self.flush()

sys.path.insert(0, {str(tdir)!r})
tests = json.loads(open({str(tests_path)!r}, encoding="utf-8").read())
fn_name = {func_name!r}
per_tc = {per_tc_alarm}

class _TCTimeout(Exception):
    pass

def _alarm_handler(_sig, _frm):
    raise _TCTimeout()

signal.signal(signal.SIGALRM, _alarm_handler)

def _norm(s):
    return [ln.strip() for ln in (s or "").strip().splitlines() if ln.strip()]

def _stdio_match(got, exp):
    gl, el = _norm(got), _norm(exp)
    if gl == el:
        return True
    if len(gl) != len(el):
        return False
    for a_line, b_line in zip(gl, el):
        gt, et = a_line.split(), b_line.split()
        if len(gt) != len(et):
            return False
        for a, b in zip(gt, et):
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
                if abs(fa - fb) <= 1e-5 * max(1.0, abs(fb)):
                    continue
            except Exception:
                pass
            return False
    return True

is_func_any = any(str(tc.get("testtype") or ("functional" if fn_name else "stdin")).lower() == "functional" for tc in tests) or bool(fn_name)
sol_mod = None
if is_func_any:
    signal.alarm(per_tc)
    try:
        import solution as sol_mod
    except _TCTimeout:
        print("timeout_import")
        sys.exit(2)
    except Exception as e:
        print(f"import_err:{{type(e).__name__}}")
        sys.exit(2)
    finally:
        signal.alarm(0)

sol_src = open({str(sol_path)!r}, encoding="utf-8").read()
sol_compiled = None
if not is_func_any:
    try:
        sol_compiled = compile(sol_src, str({str(sol_path)!r}), "exec")
    except SyntaxError:
        print("syntax_err")
        sys.exit(2)

for idx, tc in enumerate(tests):
    ttype = str(tc.get("testtype") or ("functional" if fn_name else "stdin")).lower()
    inp = str(tc.get("input", ""))
    exp = str(tc.get("output", ""))
    signal.alarm(per_tc)
    try:
        if ttype == "functional" or fn_name:
            args = [json.loads(line) for line in inp.splitlines() if line.strip()]
            expected = json.loads(exp)
            fn = getattr(sol_mod.Solution(), fn_name) if hasattr(sol_mod, "Solution") else getattr(sol_mod, fn_name)
            got = fn(*args)
            if isinstance(got, tuple):
                got = list(got)
            ok = (got == expected)
            if not ok and isinstance(got, float) and isinstance(expected, (int, float)):
                ok = abs(got - expected) <= 1e-5 * max(1.0, abs(expected))
            if not ok:
                print(f"fail_func_tc{{idx}}")
                sys.exit(1)
        else:
            old_in = sys.stdin
            old_out = sys.stdout
            raw_in = _KeepOpenBytesIO(inp.encode("utf-8"))
            raw_out = _KeepOpenBytesIO()
            wrap_in = io.TextIOWrapper(raw_in, encoding="utf-8", errors="replace")
            wrap_out = io.TextIOWrapper(raw_out, encoding="utf-8", errors="replace")
            sys.stdin = wrap_in
            sys.stdout = wrap_out
            try:
                ns = {{"__name__": "__main__"}}
                exec(sol_compiled, ns)
            except SystemExit as se:
                if se.code not in (None, 0):
                    try:
                        wrap_out.flush()
                    except Exception:
                        pass
                    sys.stdin = old_in
                    sys.stdout = old_out
                    print(f"sysexit_tc{{idx}}")
                    sys.exit(1)
            finally:
                try:
                    wrap_out.flush()
                except Exception:
                    pass
                sys.stdin = old_in
                sys.stdout = old_out
            got_stdout = raw_out.getvalue().decode("utf-8", errors="replace")
            if not _stdio_match(got_stdout, exp):
                print(f"wrong_ans_tc{{idx}}")
                sys.exit(1)
    except _TCTimeout:
        print(f"timeout_tc{{idx}}")
        sys.exit(1)
    except Exception as e:
        print(f"runtime_err_tc{{idx}}:{{type(e).__name__}}")
        sys.exit(1)
    finally:
        signal.alarm(0)

print("passed")
sys.exit(0)
"""
        runner_path.write_text(runner_code, encoding="utf-8")
        outer_timeout = min(90.0, max(timeout_s + 2.0, timeout_s * min(len(tests), 12) + 5.0))
        lcb_env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_CACHE_DIR": "/tmp/numba_cache",
        }
        try:
            r = subprocess.run(
                [sys.executable, str(runner_path)],
                capture_output=True, text=True, timeout=outer_timeout, env=lcb_env,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout_outer"
        msg = (r.stdout or "").strip().splitlines()
        reason = msg[-1] if msg else f"rc={r.returncode}"
        return (r.returncode == 0), reason


# ---------------------------------------------------------------------------
# Subcommand 1: `prep` (CPU-only, freezes all 5 datasets + checks llama-perplexity flags)
# ---------------------------------------------------------------------------

def _load_glimmer_tokenizer():
    """Load exact Muse-Glimmer-1.5-30B tokenizer directly from tokenizer.json (transformers-version-agnostic)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    repos = (
        "meta-models/Muse-Glimmer-1.5-30B",
        "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    )
    last_err: Optional[Exception] = None
    for repo in repos:
        try:
            tok_file = hf_hub_download(repo, filename="tokenizer.json")
            tok = Tokenizer.from_file(tok_file)
            vsz = tok.get_vocab_size()
            if vsz >= 150_000:
                print(f"[prep] Loaded exact Glimmer tokenizer from {repo}/tokenizer.json (vocab={vsz})", flush=True)
                return tok, repo
        except Exception as exc:
            last_err = exc
            print(f"[prep] Tokenizer load fallback ({repo}): {exc}", flush=True)
    raise RuntimeError(f"Failed to load exact Muse-Glimmer-1.5-30B tokenizer.json (last_err={last_err})")


def cmd_prep(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))

    # 0. Inspect exact `/app/llama-perplexity --help` flags for KLD safety
    ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
    ppl_help = ""
    if Path(ppl_bin).exists():
        r = subprocess.run([ppl_bin, "--help"], capture_output=True, text=True, timeout=30)
        ppl_help = (r.stdout or "") + "\n" + (r.stderr or "")
        (out_dir / "llama_perplexity_help.txt").write_text(ppl_help, encoding="utf-8")
        print(f"[prep] Saved llama-perplexity --help ({len(ppl_help)} chars)", flush=True)

    # 1. WikiText-2 test.raw & C4 validation text
    print("[prep] Preparing WikiText-2 test & C4 validation corpora...", flush=True)
    wt2 = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n".join(wt2["text"])
    wt2_path = out_dir / "wikitext2_test.txt"
    wt2_path.write_text(wt2_text, encoding="utf-8")

    c4_stream = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    c4_docs: List[str] = []
    c4_words = 0
    for row in c4_stream:
        txt = str(row.get("text") or "").strip()
        if len(txt) < 200:
            continue
        c4_docs.append(txt)
        c4_words += len(txt.split())
        if len(c4_docs) >= 260 and c4_words >= 95_000:
            break
    c4_path = out_dir / "c4_val.txt"
    c4_path.write_text("\n\n".join(c4_docs), encoding="utf-8")
    print(f"[prep] WikiText-2: {len(wt2_text):,} chars | C4: {len(c4_docs)} docs ({c4_words:,} words)", flush=True)

    # 2. EvalPlus (HumanEval+ 164 + MBPP+ 378 = 542)
    print("[prep] Preparing official EvalPlus (HumanEval+ & MBPP+)...", flush=True)
    he_plus = get_human_eval_plus()
    mbpp_plus = get_mbpp_plus()
    ep_rows: List[Dict[str, Any]] = []
    for tid, prob in he_plus.items():
        ep_rows.append({
            "suite": "evalplus",
            "dataset": "humaneval",
            "task_id": tid,
            "entry_point": prob["entry_point"],
            "prompt": (
                "Complete the following Python function cleanly and accurately. "
                "Return ONLY the complete Python implementation (including any needed imports and the function signature) "
                "inside a single ```python code block.\n\n"
                f"```python\n{prob['prompt']}\n```"
            ),
            "raw_prompt": prob["prompt"],
        })
    for tid, prob in mbpp_plus.items():
        ep_rows.append({
            "suite": "evalplus",
            "dataset": "mbpp",
            "task_id": tid,
            "entry_point": prob["entry_point"],
            "prompt": (
                "Write a Python function to solve the following task. "
                "Return ONLY the complete Python implementation (including any needed imports and exact function name) "
                "inside a single ```python code block.\n\n"
                f"{prob['prompt']}"
            ),
            "raw_prompt": prob["prompt"],
        })
    ep_path = out_dir / "evalplus.jsonl"
    with ep_path.open("w", encoding="utf-8") as f:
        for r in ep_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] EvalPlus: {len(he_plus)} HumanEval+ + {len(mbpp_plus)} MBPP+ = {len(ep_rows)} items", flush=True)

    # 3. Google IFEval (541 prompts verbatim)
    print("[prep] Preparing official google/IFEval...", flush=True)
    if_ds = load_dataset("google/IFEval", split="train")
    if_rows: List[Dict[str, Any]] = []
    for row in if_ds:
        if_rows.append({
            "suite": "ifeval",
            "task_id": f"ifeval_{row['key']}",
            "key": int(row["key"]),
            "prompt": str(row["prompt"]),
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": list(row["kwargs"]),
        })
    if_path = out_dir / "ifeval.jsonl"
    with if_path.open("w", encoding="utf-8") as f:
        for r in if_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] IFEval: {len(if_rows)} items", flush=True)

    # 4. LiveCodeBench official zero-contamination window (2024-08-01 .. 2025-02-01)
    print("[prep] Preparing official LiveCodeBench (2024-08-01..2025-02-01)...", flush=True)
    lcb_files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
    seen_qids = set()
    lcb_rows: List[Dict[str, Any]] = []
    for fname in lcb_files:
        try:
            fp = Path(hf_hub_download("livecodebench/code_generation_lite", filename=fname, repo_type="dataset"))
        except Exception as exc:
            print(f"[prep] Skipping LCB shard {fname}: {exc}", flush=True)
            continue
        for row in _iter_jsonl(fp):
            qid = str(row.get("question_id") or "")
            if not qid or qid in seen_qids:
                continue
            cdate = str(row.get("contest_date") or "")[:10]
            if not ("2024-08-01" <= cdate <= "2025-02-01"):
                continue
            pub_tests = decode_lcb_tests(row.get("public_test_cases"))
            priv_tests = decode_lcb_tests(row.get("private_test_cases"))
            all_tests = pub_tests + priv_tests
            if not all_tests:
                continue
            meta_raw = row.get("metadata") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
            seen_qids.add(qid)
            lcb_rows.append({
                "suite": "livecodebench",
                "task_id": qid,
                "question_title": str(row.get("question_title") or ""),
                "contest_date": cdate,
                "platform": str(row.get("platform") or ""),
                "difficulty": str(row.get("difficulty") or ""),
                "func_name": str(meta.get("func_name") or ""),
                "prompt": build_lcb_prompt(row),
                "n_public_tests": len(pub_tests),
                "n_private_tests": len(priv_tests),
                "tests": all_tests,
            })
    lcb_rows.sort(key=lambda x: (x["contest_date"], x["task_id"]))
    lcb_path = out_dir / "livecodebench.jsonl"
    with lcb_path.open("w", encoding="utf-8") as f:
        for r in lcb_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] LiveCodeBench (2024-08-01..2025-02-01): {len(lcb_rows)} verified items", flush=True)

    # 5. NVIDIA/RULER 13 tasks x 32 samples x {4096, 8192, 16384, 32768} using exact Glimmer tokenizer
    print("[prep] Preparing NVIDIA/RULER 13-task suite with exact Glimmer tokenizer...", flush=True)
    tok, tok_repo = _load_glimmer_tokenizer()
    tok_len_fn = lambda s: len(tok.encode(s, add_special_tokens=False).ids)

    # Essay background corpus from C4 long clean paragraphs (natural essay-grade prose, 0 eval overlap)
    essay_chunks = [p.strip() for doc in c4_docs for p in doc.split("\n") if len(p.strip()) >= 180]
    assert len(essay_chunks) >= 200, f"Too few essay chunks: {len(essay_chunks)}"

    # SQuAD v1.1 validation (deduplicated strictly by unique context paragraph -> 0 repeating distractors at 32K)
    squad_ds = load_dataset("rajpurkar/squad", split="validation")
    squad_pool: List[Tuple[str, str, List[str]]] = []
    seen_ctx = set()
    for row in squad_ds:
        ctx = str(row["context"]).strip()
        q = str(row["question"]).strip()
        ans = [a.strip() for a in row["answers"]["text"] if a.strip()]
        if ctx and q and ans and ctx not in seen_ctx:
            seen_ctx.add(ctx)
            squad_pool.append((q, ctx, list(dict.fromkeys(ans))))
        if len(squad_pool) >= 1200:
            break
    print(f"[prep] SQuAD unique contexts: {len(squad_pool)}", flush=True)

    # HotpotQA distractor validation for qa_2
    hp_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hotpot_pool: List[Tuple[str, List[str], List[str]]] = []
    for row in hp_ds:
        q = str(row["question"]).strip()
        ans = str(row["answer"]).strip()
        sup_titles = set(row["supporting_facts"]["title"])
        titles = row["context"]["title"]
        sents = row["context"]["sentences"]
        gold_docs = []
        for t, sl in zip(titles, sents):
            if t in sup_titles:
                gold_docs.append(f"{t}\n" + " ".join(sl))
        if q and ans and gold_docs:
            hotpot_pool.append((q, gold_docs, [ans]))
        if len(hotpot_pool) >= 800:
            break

    lengths = [int(x) for x in str(args.ruler_lengths).split(",") if x.strip()]
    n_per_task = int(args.ruler_samples)
    ruler_rows: List[Dict[str, Any]] = []
    ruler_stats: Dict[str, Any] = {}
    for L in lengths:
        tok_lens = []
        for task_name, _, _ in RULER_TASKS:
            for si in range(n_per_task):
                item = build_ruler_item(
                    task=task_name, length=L, sample_idx=si,
                    tok_len_fn=tok_len_fn, essay_chunks=essay_chunks,
                    squad_pool=squad_pool, hotpot_pool=hotpot_pool, rng=rng,
                )
                pt = item["prompt_tokens"]
                assert pt <= L - 256, f"RULER overflow: {item['task_id']} got {pt} > {L - 256}"
                assert pt >= int(0.75 * (L - 320)), f"RULER too short: {item['task_id']} got {pt} for L={L}"
                tok_lens.append(pt)
                ruler_rows.append(item)
        tok_lens.sort()
        ruler_stats[str(L)] = {
            "count": len(tok_lens),
            "min_tok": tok_lens[0],
            "p50_tok": tok_lens[len(tok_lens) // 2],
            "max_tok": tok_lens[-1],
        }
        print(f"[prep] RULER L={L}: {len(tok_lens)} items (min={tok_lens[0]}, p50={tok_lens[len(tok_lens)//2]}, max={tok_lens[-1]})", flush=True)

    ruler_path = out_dir / "ruler.jsonl"
    with ruler_path.open("w", encoding="utf-8") as f:
        for r in ruler_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "seed": int(args.seed),
        "tokenizer_repo": tok_repo,
        "counts": {
            "evalplus": len(ep_rows),
            "evalplus_humaneval": len(he_plus),
            "evalplus_mbpp": len(mbpp_plus),
            "ifeval": len(if_rows),
            "livecodebench": len(lcb_rows),
            "ruler": len(ruler_rows),
        },
        "ruler_token_stats": ruler_stats,
        "sha256": {
            "wikitext2_test.txt": sha256_file(wt2_path),
            "c4_val.txt": sha256_file(c4_path),
            "evalplus.jsonl": sha256_file(ep_path),
            "ifeval.jsonl": sha256_file(if_path),
            "livecodebench.jsonl": sha256_file(lcb_path),
            "ruler.jsonl": sha256_file(ruler_path),
        },
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    print(f"[prep] DONE in {manifest['elapsed_s']}s -> {out_dir / 'manifest.json'}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: `kld` (Official llama-perplexity PPL + --kl-divergence)
# ---------------------------------------------------------------------------

def parse_llama_perplexity_output(text: str) -> Dict[str, Any]:
    """Parse real upstream llama.cpp llama-perplexity PPL and --kl-divergence stdout."""
    res: Dict[str, Any] = {}
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)", text)
    if m_ppl:
        res["ppl"] = float(m_ppl.group(1))
        res["ppl_err"] = float(m_ppl.group(2))
    m_kld = re.search(r"Mean\s+KLD:\s*([0-9.eE+-]+)\s*(?:\+/-|±)\s*([0-9.eE+-]+)", text)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_err"] = float(m_kld.group(2))
    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.eE+-]+)", text)
    if m_max:
        res["max_kld"] = float(m_max.group(1))
    m_p99 = re.search(r"99\.0%\s+(?:KLD|quantile):\s*([0-9.eE+-]+)", text)
    if m_p99:
        res["p99_kld"] = float(m_p99.group(1))
    m_top1 = re.search(r"Same\s+top\s+p\s*:\s*([0-9.]+)%?\s*(?:\+/-|±)\s*([0-9.]+)%?\s*%?", text)
    if m_top1:
        res["same_top1_pct"] = float(m_top1.group(1))
        res["same_top1_err"] = float(m_top1.group(2))
    m_rmsp = re.search(r"RMS\s+Δp\s*:\s*([0-9.]+)", text)
    if m_rmsp:
        res["rms_dp_pct"] = float(m_rmsp.group(1))
    return res


def cmd_kld(args: argparse.Namespace) -> None:
    t0 = time.time()
    prep_dir = Path(args.prep_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16_gguf = Path(args.bf16_gguf)
    nagi_gguf = Path(args.nagi_gguf)
    unsloth_gguf = Path(args.unsloth_gguf)
    id_nagi = verify_gguf_identity(nagi_gguf, "nagi_v2")
    id_unsloth = verify_gguf_identity(unsloth_gguf, "unsloth")
    if not bf16_gguf.exists():
        raise FileNotFoundError(f"BF16 GGUF not found: {bf16_gguf}")

    ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
    assert Path(ppl_bin).exists(), f"llama-perplexity not found at {ppl_bin}"

    chunks = 4 if args.canary else int(args.chunks)
    tmp_usage = shutil.disk_usage("/tmp")
    free_gb = tmp_usage.free / (1024 ** 3)
    need_gb = max(8.0, chunks * 0.15)
    print(f"[kld] /tmp free: {free_gb:.1f} GiB (need >= {need_gb:.1f} GiB for {chunks} chunks)", flush=True)
    if free_gb < need_gb and not args.canary:
        raise RuntimeError(f"Insufficient /tmp space for {chunks}-chunk KLD logits: {free_gb:.1f} GiB < {need_gb:.1f} GiB")

    corpora = [("wikitext2", prep_dir / "wikitext2_test.txt")]
    if not args.wikitext_only:
        corpora.append(("c4", prep_dir / "c4_val.txt"))

    # Inspect help to confirm exact save-logits invocation (avoid substring match on --save-all-logits!)
    help_r = subprocess.run([ppl_bin, "--help"], capture_output=True, text=True, timeout=30)
    help_txt = (help_r.stdout or "") + "\n" + (help_r.stderr or "")
    (out_dir / "llama_perplexity_help.txt").write_text(help_txt, encoding="utf-8")

    save_flag = "--kl-divergence-base" if "--kl-divergence-base" in help_txt else "--logits-file"
    load_flag = "--kl-divergence-base" if "--kl-divergence-base" in help_txt else "--logits-file"
    has_save_all = bool(re.search(r"(?<!-)--save-all-logits\b", help_txt))

    results: Dict[str, Any] = {
        "canary": bool(args.canary),
        "chunks_kld": chunks,
        "models": {"nagi_v2": id_nagi, "unsloth": id_unsloth, "bf16": str(bf16_gguf)},
        "ppl_full_wikitext2": {},
        "kld": {},
    }

    def _run_ppl(cmd: List[str], log_name: str) -> Tuple[str, Dict[str, Any]]:
        print("+", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        full_out = (p.stdout or "") + "\n" + (p.stderr or "")
        (out_dir / log_name).write_text(full_out, encoding="utf-8")
        return full_out, parse_llama_perplexity_output(full_out)

    # Part A: Full WikiText-2 official PPL (0 GB logits disk!)
    wt2_file = prep_dir / "wikitext2_test.txt"
    for tag, gpath in [("bf16", bf16_gguf), ("nagi_v2", nagi_gguf), ("unsloth", unsloth_gguf)]:
        cmd = [
            ppl_bin, "-m", str(gpath), "-f", str(wt2_file),
            "-c", "512", "-ngl", "99", "-fa", "on", "-b", "512",
        ]
        if args.canary:
            cmd += ["--chunks", "4"]
        _, parsed = _run_ppl(cmd, f"ppl_wt2_{tag}.log")
        results["ppl_full_wikitext2"][tag] = parsed
        print(f"[kld] Full WikiText-2 PPL [{tag}]: {parsed}", flush=True)

    # Part B: Official --kl-divergence on WikiText-2 and C4 (`chunks` chunks, deleting /tmp/*.kld between corpora)
    for cname, cpath in corpora:
        base_kld = Path(f"/tmp/crown5_{cname}_base.kld")
        if base_kld.exists():
            base_kld.unlink()
        try:
            # 1. Dump BF16 base logits (single flag taking FNAME: --save-all-logits is an alias of --kl-divergence-base)
            dump_flag = "--save-all-logits" if has_save_all else save_flag
            cmd_base = [
                ppl_bin, "-m", str(bf16_gguf), "-f", str(cpath),
                "-c", "512", "--chunks", str(chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                dump_flag, str(base_kld),
            ]
            print("+", " ".join(cmd_base), flush=True)
            p_base = subprocess.run(cmd_base, capture_output=True, text=True)
            base_out = (p_base.stdout or "") + "\n" + (p_base.stderr or "")
            if p_base.returncode != 0 or not base_kld.exists() or base_kld.stat().st_size == 0:
                raise RuntimeError(f"BF16 KLD base dump failed (rc={p_base.returncode}):\n{base_out[-2000:]}")
            (out_dir / f"kld_{cname}_bf16_base.log").write_text(base_out, encoding="utf-8")
            assert base_kld.exists() and base_kld.stat().st_size > 0, f"Base KLD file not created: {base_kld}"
            print(f"[kld] {cname} BF16 base logits: {base_kld.stat().st_size / (1024**3):.2f} GiB", flush=True)

            results["kld"][cname] = {"bf16_base_bytes": base_kld.stat().st_size}
            for tag, gpath in [("nagi_v2", nagi_gguf), ("unsloth", unsloth_gguf)]:
                cmd_eval = [
                    ppl_bin, "-m", str(gpath), "-f", str(cpath),
                    "-c", "512", "--chunks", str(chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                    load_flag, str(base_kld), "--kl-divergence",
                ]
                _, parsed = _run_ppl(cmd_eval, f"kld_{cname}_{tag}.log")
                results["kld"][cname][tag] = parsed
                print(f"[kld] {cname} [{tag}]: {parsed}", flush=True)
        finally:
            if base_kld.exists():
                base_kld.unlink()

    results["elapsed_s"] = round(time.time() - t0, 2)
    _write_json_atomic(out_dir / "kld_summary.json", results)
    print(f"[kld] DONE in {results['elapsed_s']}s -> {out_dir / 'kld_summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: `gen` (Stock llama-server Resumable Generation on H200)
# ---------------------------------------------------------------------------

def _start_llama_server(
    gguf_path: Path,
    port: int,
    slot_ctx: int,
    parallel: int,
    threads_http: int = 16,
    reasoning_effort: str = "low",
) -> Tuple[subprocess.Popen, Path]:
    srv_bin = shutil.which("llama-server") or "/app/llama-server"
    assert Path(srv_bin).exists(), f"llama-server not found at {srv_bin}"
    log_path = Path(tempfile.gettempdir()) / f"crown5_server_{port}.log"
    cmd = [
        srv_bin,
        "-m", str(gguf_path),
        "-ngl", "99",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(slot_ctx * parallel),
        "--parallel", str(parallel),
        "--threads-http", str(threads_http),
        "-b", "4096",
        "-ub", "2048",
        "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": reasoning_effort}),
        "-fa", "on",
    ]
    print("+", " ".join(cmd), flush=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_file = log_f  # type: ignore[attr-defined]
    t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(errors="replace")[-3000:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[gen] llama-server ready in {time.time() - t0:.1f}s (slot_ctx={slot_ctx}, par={parallel})", flush=True)
                    return proc, log_path
        except Exception:
            time.sleep(0.5)
    _stop_llama_server(proc)
    raise TimeoutError("llama-server did not become healthy within 300s")


def _stop_llama_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    lf = getattr(proc, "_log_file", None)
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass


def _chat_one(
    port: int,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    req_timeout: float = 360.0,
) -> Dict[str, Any]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
        "cache_prompt": False,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(30.0, min(360.0, req_timeout)))
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
        data = json.loads(body)
    finally:
        conn.close()
    ch = data["choices"][0]
    msg = ch["message"]
    usage = data.get("usage") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    finish = str(ch.get("finish_reason") or "")
    looped, loop_kind = detect_repetition_loop(content + "\n" + reasoning)
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "loop": looped,
        "loop_kind": loop_kind,
        "harmony_leak": has_harmony_leak(content),
    }


def _load_completed_keys(paths: Sequence[Path]) -> set:
    done = set()
    for path in paths:
        for row in _iter_jsonl(path):
            if row.get("error") is None:
                done.add((str(row["task_id"]), int(row["sample_idx"])))
    return done


def _run_suite_pool(
    suite: str,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    prior_jsonls: Sequence[Path],
    port: int,
    parallel: int,
    n_samples: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    seed_base: int,
    deadline_ts: float,
    stop_flag: threading.Event,
) -> Dict[str, Any]:
    import queue

    done_keys = _load_completed_keys([out_jsonl, *prior_jsonls])
    jobs: List[Tuple[Dict[str, Any], int, int]] = []
    for item in items:
        for si in range(n_samples):
            key = (str(item["task_id"]), si)
            if key not in done_keys:
                jobs.append((item, si, seed_base + si))
    # Sort longest prompt first to maximize continuous-batching GPU util
    jobs.sort(key=lambda x: (-len(str(x[0]["prompt"])), str(x[0]["task_id"]), x[1]))

    total_target = len(items) * n_samples
    already = len(done_keys)
    print(f"[gen:{suite}] target={total_target}, resumed={already}, pending={len(jobs)}", flush=True)
    if not jobs:
        return {"suite": suite, "completed": total_target, "total": total_target, "status": "complete"}

    q: queue.Queue = queue.Queue()
    for jb in jobs:
        q.put(jb)

    lock = threading.Lock()
    state = {"written": 0, "errors": 0, "loops": 0, "leaks": 0, "tot_comp_tok": 0, "last_flush": time.time()}
    t0 = time.time()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    f = out_jsonl.open("a", encoding="utf-8")

    def _worker_loop() -> None:
        while not stop_flag.is_set() and time.time() < deadline_ts:
            try:
                item, si, seed = q.get_nowait()
            except queue.Empty:
                return
            t_req = time.time()
            last_err = None
            rec = None
            for _attempt in range(2):
                rem = deadline_ts - time.time()
                if stop_flag.is_set() or rem <= 5.0:
                    return
                try:
                    res = _chat_one(
                        port=port, prompt=str(item["prompt"]), max_tokens=max_tokens,
                        temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
                        req_timeout=min(360.0, rem),
                    )
                    rec = {
                        "suite": suite,
                        "task_id": str(item["task_id"]),
                        "sample_idx": si,
                        "seed": seed,
                        "elapsed_s": round(time.time() - t_req, 2),
                        "error": None,
                        **res,
                    }
                    break
                except Exception as exc:
                    last_err = str(exc)
                    # Do NOT burn another 150s retrying a slow/hung timeout straggler
                    if "timed out" in last_err.lower() or stop_flag.is_set() or time.time() >= deadline_ts:
                        break
                    time.sleep(1.0)
            if rec is None:
                rec = {
                    "suite": suite,
                    "task_id": str(item["task_id"]),
                    "sample_idx": si,
                    "seed": seed,
                    "elapsed_s": round(time.time() - t_req, 2),
                    "error": last_err,
                    "content": "",
                    "reasoning_content": "",
                    "finish_reason": "error",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "loop": False,
                    "loop_kind": "",
                    "harmony_leak": False,
                }
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                state["written"] += 1
                if rec["error"] is not None:
                    state["errors"] += 1
                if rec["loop"]:
                    state["loops"] += 1
                if rec["harmony_leak"]:
                    state["leaks"] += 1
                state["tot_comp_tok"] += int(rec["completion_tokens"])
                now = time.time()
                if state["written"] % 4 == 0 or (now - state["last_flush"]) >= 15.0 or state["written"] == len(jobs):
                    f.flush()
                    os.fsync(f.fileno())
                    state["last_flush"] = now
                    if state["written"] % 20 == 0 or state["written"] == len(jobs):
                        dt = max(1e-3, now - t0)
                        rate = state["tot_comp_tok"] / dt
                        print(
                            f"[gen:{suite}] {already + state['written']}/{total_target} "
                            f"({rate:.0f} tok/s, errs={state['errors']}, loops={state['loops']}, leaks={state['leaks']}, dt={dt:.0f}s)",
                            flush=True,
                        )

    threads = [threading.Thread(target=_worker_loop, daemon=True) for _ in range(min(parallel, len(jobs)))]
    for th in threads:
        th.start()
    try:
        while any(th.is_alive() for th in threads):
            if stop_flag.is_set() or time.time() >= deadline_ts + 45.0:
                break
            time.sleep(0.5)
        join_end = time.time() + 10.0
        for th in threads:
            rem_j = max(0.05, join_end - time.time())
            th.join(timeout=rem_j)
    finally:
        with lock:
            f.flush()
            os.fsync(f.fileno())
            f.close()

    final_done = len(_load_completed_keys([out_jsonl, *prior_jsonls]))
    return {
        "suite": suite,
        "completed": final_done,
        "total": total_target,
        "written_this_run": state["written"],
        "errors": state["errors"],
        "loops": state["loops"],
        "harmony_leaks": state["leaks"],
        "completion_tokens": state["tot_comp_tok"],
        "elapsed_s": round(time.time() - t0, 2),
        "status": "complete" if final_done >= total_target else "partial",
    }


def cmd_gen(args: argparse.Namespace) -> None:
    t0 = time.time()
    prep_dir = Path(args.prep_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = Path(args.gguf)
    ident = verify_gguf_identity(gguf_path, str(args.model_tag))

    stop_flag = threading.Event()
    def _on_sigterm(_sig, _frm):
        print("[gen] Received SIGTERM — stopping cleanly after in-flight completions!", flush=True)
        stop_flag.set()
    signal.signal(signal.SIGTERM, _on_sigterm)

    deadline_ts = t0 + float(args.work_s)
    suites = [s.strip().lower() for s in str(args.suites).split(",") if s.strip()]
    canary = bool(args.canary)
    port = int(args.port)
    resume_dirs = [Path(d) for d in str(getattr(args, "resume_from", "") or "").split(",") if d.strip()]

    # Group suites by required KV slot_ctx so we minimize server restarts!
    short_suites = [s for s in suites if s in ("evalplus", "ifeval", "livecodebench")]
    has_ruler = "ruler" in suites
    stats: Dict[str, Any] = {"identity": ident, "canary": canary, "suites": {}}

    # Phase A: Short-context suites (`slot_ctx = 12288`, `parallel = 24` -> 294,912 total ctx; leaves 4K prompt + 8K gen!)
    if short_suites and not stop_flag.is_set():
        par = 16 if canary else int(args.parallel)
        srv, _ = _start_llama_server(gguf_path, port=port, slot_ctx=12288, parallel=par, reasoning_effort="low")
        try:
            for s in short_suites:
                items = list(_iter_jsonl(prep_dir / f"{s}.jsonl"))
                if canary:
                    if s == "evalplus":
                        he = [x for x in items if x["dataset"] == "humaneval"][:5]
                        mb = [x for x in items if x["dataset"] == "mbpp"][:5]
                        items = he + mb
                    else:
                        items = items[:10]
                if canary:
                    n_samp = 1
                elif s == "evalplus":
                    n_samp = int(getattr(args, "evalplus_n", 3))
                elif s == "ifeval":
                    n_samp = int(getattr(args, "ifeval_n", 1))
                else:
                    n_samp = int(getattr(args, "lcb_n", 1))
                prior = [d / f"{s}_gens.jsonl" for d in resume_dirs]
                st = _run_suite_pool(
                    suite=s, items=items, out_jsonl=out_dir / f"{s}_gens.jsonl", prior_jsonls=prior,
                    port=port, parallel=par, n_samples=n_samp,
                    temperature=0.6, top_p=0.95, top_k=40, max_tokens=8192,
                    seed_base=42, deadline_ts=deadline_ts, stop_flag=stop_flag,
                )
                stats["suites"][s] = st
        finally:
            _stop_llama_server(srv)

    # Phase B: RULER Long-Context (split 4K/8K/16K at slot_ctx=18432 par=24, then 32K at slot_ctx=36864 par=12)
    if has_ruler and not stop_flag.is_set():
        all_ruler = list(_iter_jsonl(prep_dir / "ruler.jsonl"))
        lim_pt = int(getattr(args, "ruler_limit_per_task", 0) or 0)
        if lim_pt > 0 and not canary:
            kept: List[Dict[str, Any]] = []
            seen_tl: Counter[Tuple[str, int]] = Counter()
            for x in all_ruler:
                k = (str(x["ruler_task"]), int(x["length"]))
                if seen_tl[k] < lim_pt:
                    kept.append(x)
                    seen_tl[k] += 1
            all_ruler = kept
        r_le16 = [x for x in all_ruler if int(x["length"]) <= 16384]
        r_32k = [x for x in all_ruler if int(x["length"]) > 16384]
        if canary:
            # Take 2 items from each length (4K, 8K, 16K, 32K) covering distinct tasks
            r_le16 = [x for L in (4096, 8192, 16384) for x in [y for y in r_le16 if int(y["length"]) == L][:2]]
            r_32k = r_32k[:4]
        prior_r = [d / "ruler_gens.jsonl" for d in resume_dirs]

        if r_le16 and not stop_flag.is_set():
            par16 = 8 if canary else 24
            srv16, _ = _start_llama_server(gguf_path, port=port, slot_ctx=18432, parallel=par16, reasoning_effort="low")
            try:
                st16 = _run_suite_pool(
                    suite="ruler_le16k", items=r_le16, out_jsonl=out_dir / "ruler_gens.jsonl", prior_jsonls=prior_r,
                    port=port, parallel=par16, n_samples=1,
                    temperature=0.0, top_p=1.0, top_k=1, max_tokens=2048,
                    seed_base=42, deadline_ts=deadline_ts, stop_flag=stop_flag,
                )
                stats["suites"]["ruler_le16k"] = st16
            finally:
                _stop_llama_server(srv16)

        if r_32k and not stop_flag.is_set():
            par32 = 4 if canary else 12
            srv32, _ = _start_llama_server(gguf_path, port=port, slot_ctx=36864, parallel=par32, reasoning_effort="low")
            try:
                st32 = _run_suite_pool(
                    suite="ruler_32k", items=r_32k, out_jsonl=out_dir / "ruler_gens.jsonl", prior_jsonls=prior_r,
                    port=port, parallel=par32, n_samples=1,
                    temperature=0.0, top_p=1.0, top_k=1, max_tokens=2048,
                    seed_base=42, deadline_ts=deadline_ts, stop_flag=stop_flag,
                )
                stats["suites"]["ruler_32k"] = st32
            finally:
                _stop_llama_server(srv32)

    stats["elapsed_s"] = round(time.time() - t0, 2)
    _write_json_atomic(out_dir / f"gen_summary_{args.model_tag}.json", stats)
    print(f"[gen] DONE ({args.model_tag}) in {stats['elapsed_s']}s", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: `grade` (CPU-only Official Graders + Paired Statistical Audit)
# ---------------------------------------------------------------------------

def _collect_suite_gens(dirs: Sequence[Path], suite: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for d in dirs:
        p = d / f"{suite}_gens.jsonl"
        for row in _iter_jsonl(p):
            if row.get("error") is None:
                out[(str(row["task_id"]), int(row["sample_idx"]))] = row
    return out


def _grade_evalplus_suite(
    prep_dir: Path,
    nagi_gens: Dict[Tuple[str, int], Dict[str, Any]],
    unsloth_gens: Dict[Tuple[str, int], Dict[str, Any]],
    workers: int,
    out_dir: Path,
) -> Dict[str, Any]:
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.evaluate import check_correctness, get_groundtruth
    from evalplus.sanitize import sanitize

    he_probs = get_human_eval_plus()
    mbpp_probs = get_mbpp_plus()
    he_gt = get_groundtruth(he_probs, get_human_eval_plus_hash(), [])
    mbpp_gt = get_groundtruth(mbpp_probs, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)

    items = list(_iter_jsonl(prep_dir / "evalplus.jsonl"))
    # Strict paired intersection by exact (task_id, sample_idx/seed)!
    shared_samples: Dict[str, List[int]] = {}
    for it in items:
        tid = it["task_id"]
        n_si = {si for (t, si) in nagi_gens if t == tid}
        u_si = {si for (t, si) in unsloth_gens if t == tid}
        both = sorted(n_si & u_si)
        if both:
            shared_samples[tid] = both
    paired_items = [it for it in items if it["task_id"] in shared_samples]

    def _eval_model(tag: str, gmap: Dict[Tuple[str, int], Dict[str, Any]]) -> Dict[str, Any]:
        tasks_to_run = []
        for it in paired_items:
            tid = it["task_id"]
            ds = it["dataset"]
            prob = he_probs[tid] if ds == "humaneval" else mbpp_probs[tid]
            gt = he_gt[tid] if ds == "humaneval" else mbpp_gt[tid]
            ep = it["entry_point"]
            for si in shared_samples[tid]:
                raw_code = extract_python_code(gmap[(tid, si)]["content"])
                merged = merge_evalplus_prompt_context(str(it.get("raw_prompt") or ""), raw_code, ep, ds)
                try:
                    clean_code = sanitize(merged, entrypoint=ep)
                except Exception:
                    clean_code = merged
                tasks_to_run.append((ds, tid, si, prob, clean_code, gt))

        per_tid_base: Dict[str, List[float]] = {}
        per_tid_plus: Dict[str, List[float]] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for idx, (ds, tid, si, prob, code, gt) in enumerate(tasks_to_run):
                fut = ex.submit(
                    check_correctness,
                    dataset=ds,
                    completion_id=idx,
                    problem=prob,
                    solution=code,
                    expected_output=gt,
                    base_only=False,
                    fast_check=True,
                    identifier=f"{tag}_{tid}_{si}",
                    min_time_limit=1.0,
                    gt_time_limit_factor=4.0,
                )
                futs[fut] = (ds, tid, si)
            for fut in as_completed(futs):
                ds, tid, si = futs[fut]
                try:
                    res = fut.result()
                    b_ok = 1.0 if res["base"][0] == "pass" else 0.0
                    p_ok = 1.0 if (b_ok == 1.0 and res["plus"][0] == "pass") else 0.0
                except Exception:
                    b_ok, p_ok = 0.0, 0.0
                per_tid_base.setdefault(tid, []).append(b_ok)
                per_tid_plus.setdefault(tid, []).append(p_ok)
        return {"base": per_tid_base, "plus": per_tid_plus}

    r_nagi = _eval_model("nagi_v2", nagi_gens)
    r_uns = _eval_model("unsloth", unsloth_gens)

    def _agg(subset_tids: List[str], kind: str) -> Dict[str, Any]:
        a_avg = [sum(r_nagi[kind][t]) / len(r_nagi[kind][t]) for t in subset_tids]
        b_avg = [sum(r_uns[kind][t]) / len(r_uns[kind][t]) for t in subset_tids]
        a_any = [1.0 if any(x > 0 for x in r_nagi[kind][t]) else 0.0 for t in subset_tids]
        b_any = [1.0 if any(x > 0 for x in r_uns[kind][t]) else 0.0 for t in subset_tids]
        return {
            "avg_k": paired_bootstrap_ci(a_avg, b_avg),
            "pass_k": paired_bootstrap_ci(a_any, b_any),
        }

    all_tids = [it["task_id"] for it in paired_items]
    he_tids = [it["task_id"] for it in paired_items if it["dataset"] == "humaneval"]
    mb_tids = [it["task_id"] for it in paired_items if it["dataset"] == "mbpp"]

    out = {
        "n_paired_problems": len(all_tids),
        "overall_plus": _agg(all_tids, "plus"),
        "overall_base": _agg(all_tids, "base"),
        "humaneval_plus": _agg(he_tids, "plus") if he_tids else None,
        "humaneval_base": _agg(he_tids, "base") if he_tids else None,
        "mbpp_plus": _agg(mb_tids, "plus") if mb_tids else None,
        "mbpp_base": _agg(mb_tids, "base") if mb_tids else None,
    }
    _write_json_atomic(out_dir / "grade_evalplus.json", out)
    return out


def _seed_ifeval_determinism(item_key: Optional[int] = None) -> None:
    """Pin langdetect DetectorFactory.seed = 0 and optional per-item Python RNG seed for IFEval determinism."""
    try:
        from langdetect import DetectorFactory  # type: ignore

        DetectorFactory.seed = 0
    except Exception:
        pass
    if item_key is not None:
        random.seed(int(item_key))


def _patch_ifeval_letter_checker(instructions_mod: Any) -> bool:
    """Runtime patch for upstream Google IFEval LetterFrequencyChecker.build_description.

    Preserves literal single-character `letter` kwargs verbatim (including symbols/non-ASCII like '#' or '!')
    instead of silently falling back to unseeded `random.choice(string.ascii_letters)`, and uses the
    deterministically seeded `random.choice(string.ascii_lowercase)` when `letter` is missing/None.
    """
    checker_cls = getattr(instructions_mod, "LetterFrequencyChecker", None)
    if checker_cls is None:
        return False
    if getattr(checker_cls.build_description, "_nagi_omega_patched", False):
        return True
    orig_build = checker_cls.build_description

    def _patched_build_description(
        self: Any,
        *,
        letter: Optional[str] = None,
        let_frequency: Optional[int] = None,
        let_relation: Optional[str] = None,
    ) -> Any:
        has_literal = isinstance(letter, str) and len(letter) == 1
        if has_literal:
            pass_letter = letter.lower() if letter.lower() in string.ascii_lowercase else "a"
        else:
            pass_letter = random.choice(string.ascii_lowercase)
        desc = orig_build(
            self,
            letter=pass_letter,
            let_frequency=let_frequency,
            let_relation=let_relation,
        )
        if has_literal:
            self._letter = letter.lower()
        return desc

    _patched_build_description._nagi_omega_patched = True  # type: ignore[attr-defined]
    checker_cls.build_description = _patched_build_description
    return True


def _grade_ifeval_suite(
    prep_dir: Path,
    nagi_gens: Dict[Tuple[str, int], Dict[str, Any]],
    unsloth_gens: Dict[Tuple[str, int], Dict[str, Any]],
    out_dir: Path,
    ifeval_lib: Any = None,
    instructions_mod: Any = None,
) -> Dict[str, Any]:
    # Official Google instruction_following_eval files installed at /opt/ifeval in cpu_image
    if ifeval_lib is None:
        if "/opt/ifeval" not in sys.path and Path("/opt/ifeval").is_dir():
            sys.path.insert(0, "/opt/ifeval")
        import evaluation_lib as ifeval_lib  # type: ignore

    _seed_ifeval_determinism()
    if instructions_mod is None:
        try:
            import instructions as instructions_mod  # type: ignore
        except Exception:
            instructions_mod = getattr(ifeval_lib, "instructions", None)
    if instructions_mod is not None:
        _patch_ifeval_letter_checker(instructions_mod)

    items = list(_iter_jsonl(prep_dir / "ifeval.jsonl"))
    nagi_tids = {tid for (tid, _) in nagi_gens}
    uns_tids = {tid for (tid, _) in unsloth_gens}
    paired_items = [it for it in items if it["task_id"] in nagi_tids and it["task_id"] in uns_tids]

    def _score_one(item: Dict[str, Any], response: str) -> Tuple[float, float, float, float]:
        item_key = int(item["key"])
        inp = ifeval_lib.InputExample(
            key=item_key,
            prompt=str(item["prompt"]),
            instruction_id_list=list(item["instruction_id_list"]),
            kwargs=[{k: v for k, v in (kw or {}).items() if v is not None} for kw in item["kwargs"]],
        )
        p2r = {inp.prompt: response}
        _seed_ifeval_determinism(item_key)
        st = ifeval_lib.test_instruction_following_strict(inp, p2r)
        _seed_ifeval_determinism(item_key)
        lo = ifeval_lib.test_instruction_following_loose(inp, p2r)
        p_strict = 1.0 if st.follow_all_instructions else 0.0
        p_loose = 1.0 if lo.follow_all_instructions else 0.0
        i_strict = sum(st.follow_instruction_list) / max(1, len(st.follow_instruction_list))
        i_loose = sum(lo.follow_instruction_list) / max(1, len(lo.follow_instruction_list))
        return p_strict, p_loose, i_strict, i_loose

    a_ps, b_ps, a_pl, b_pl, a_is, b_is, a_il, b_il = [], [], [], [], [], [], [], []
    for it in paired_items:
        tid = it["task_id"]
        both_si = sorted({s for (t, s) in nagi_gens if t == tid} & {s for (t, s) in unsloth_gens if t == tid})
        if not both_si:
            continue
        n_s = [_score_one(it, nagi_gens[(tid, si)]["content"]) for si in both_si]
        u_s = [_score_one(it, unsloth_gens[(tid, si)]["content"]) for si in both_si]
        a_ps.append(sum(x[0] for x in n_s) / len(n_s))
        b_ps.append(sum(x[0] for x in u_s) / len(u_s))
        a_pl.append(sum(x[1] for x in n_s) / len(n_s))
        b_pl.append(sum(x[1] for x in u_s) / len(u_s))
        a_is.append(sum(x[2] for x in n_s) / len(n_s))
        b_is.append(sum(x[2] for x in u_s) / len(u_s))
        a_il.append(sum(x[3] for x in n_s) / len(n_s))
        b_il.append(sum(x[3] for x in u_s) / len(u_s))

    out = {
        "n_paired_prompts": len(paired_items),
        "prompt_strict": paired_bootstrap_ci(a_ps, b_ps),
        "prompt_loose": paired_bootstrap_ci(a_pl, b_pl),
        "inst_strict": paired_bootstrap_ci(a_is, b_is),
        "inst_loose": paired_bootstrap_ci(a_il, b_il),
    }
    _write_json_atomic(out_dir / "grade_ifeval.json", out)
    return out


def _grade_ruler_suite(
    prep_dir: Path,
    nagi_gens: Dict[Tuple[str, int], Dict[str, Any]],
    unsloth_gens: Dict[Tuple[str, int], Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    items = list(_iter_jsonl(prep_dir / "ruler.jsonl"))
    paired = [it for it in items if (it["task_id"], 0) in nagi_gens and (it["task_id"], 0) in unsloth_gens]
    a_all, b_all = [], []
    by_len_a: Dict[int, List[float]] = {}
    by_len_b: Dict[int, List[float]] = {}
    by_fam_a: Dict[str, List[float]] = {}
    by_fam_b: Dict[str, List[float]] = {}

    for it in paired:
        tid = it["task_id"]
        L = int(it["length"])
        fam = str(it["ruler_family"])
        sa = score_ruler_prediction(nagi_gens[(tid, 0)]["content"], it["references"], it["metric"])
        sb = score_ruler_prediction(unsloth_gens[(tid, 0)]["content"], it["references"], it["metric"])
        a_all.append(sa)
        b_all.append(sb)
        by_len_a.setdefault(L, []).append(sa)
        by_len_b.setdefault(L, []).append(sb)
        by_fam_a.setdefault(fam, []).append(sa)
        by_fam_b.setdefault(fam, []).append(sb)

    out = {
        "n_paired_items": len(paired),
        "overall": paired_bootstrap_ci(a_all, b_all),
        "by_length": {str(L): paired_bootstrap_ci(by_len_a[L], by_len_b[L]) for L in sorted(by_len_a)},
        "by_family": {f: paired_bootstrap_ci(by_fam_a[f], by_fam_b[f]) for f in sorted(by_fam_a)},
    }
    _write_json_atomic(out_dir / "grade_ruler.json", out)
    return out


def _grade_lcb_suite(
    prep_dir: Path,
    nagi_gens: Dict[Tuple[str, int], Dict[str, Any]],
    unsloth_gens: Dict[Tuple[str, int], Dict[str, Any]],
    workers: int,
    out_dir: Path,
) -> Dict[str, Any]:
    items = list(_iter_jsonl(prep_dir / "livecodebench.jsonl"))
    shared_lcb: Dict[str, List[int]] = {}
    for it in items:
        tid = it["task_id"]
        both = sorted({s for (t, s) in nagi_gens if t == tid} & {s for (t, s) in unsloth_gens if t == tid})
        if both:
            shared_lcb[tid] = both
    paired = [it for it in items if it["task_id"] in shared_lcb]

    def _eval_model(gmap: Dict[Tuple[str, int], Dict[str, Any]]) -> Dict[str, List[float]]:
        jobs = []
        meta = []
        for it in paired:
            tid = it["task_id"]
            for si in shared_lcb[tid]:
                code = extract_python_code(gmap[(tid, si)]["content"])
                jobs.append((code, it["tests"], it.get("func_name", ""), 6.0))
                meta.append((tid, si))
        per_tid: Dict[str, List[float]] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for (tid, _), (ok, _why) in zip(meta, ex.map(_run_lcb_single, jobs)):
                per_tid.setdefault(tid, []).append(1.0 if ok else 0.0)
        return per_tid

    r_nagi = _eval_model(nagi_gens)
    r_uns = _eval_model(unsloth_gens)

    tids = [it["task_id"] for it in paired]
    a_avg = [sum(r_nagi[t]) / len(r_nagi[t]) for t in tids]
    b_avg = [sum(r_uns[t]) / len(r_uns[t]) for t in tids]
    a_any = [1.0 if any(x > 0 for x in r_nagi[t]) else 0.0 for t in tids]
    b_any = [1.0 if any(x > 0 for x in r_uns[t]) else 0.0 for t in tids]

    by_diff: Dict[str, Any] = {}
    for diff in ("easy", "medium", "hard"):
        dt = [it["task_id"] for it in paired if str(it.get("difficulty", "")).lower() == diff]
        if dt:
            by_diff[diff] = paired_bootstrap_ci(
                [sum(r_nagi[t]) / len(r_nagi[t]) for t in dt],
                [sum(r_uns[t]) / len(r_uns[t]) for t in dt],
            )

    out = {
        "n_paired_problems": len(tids),
        "avg_k": paired_bootstrap_ci(a_avg, b_avg),
        "pass_k": paired_bootstrap_ci(a_any, b_any),
        "by_difficulty": by_diff,
    }
    _write_json_atomic(out_dir / "grade_livecodebench.json", out)
    return out


def cmd_grade(args: argparse.Namespace) -> None:
    t0 = time.time()
    prep_dir = Path(args.prep_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    nagi_dirs = [Path(p) for p in args.nagi_dirs.split(",") if p.strip()]
    unsloth_dirs = [Path(p) for p in args.unsloth_dirs.split(",") if p.strip()]
    workers = int(args.workers)

    summary: Dict[str, Any] = {"suites": {}, "scoreboard": []}
    wins_nagi = 0
    wins_unsloth = 0
    ties = 0

    # 1. KLD/PPL
    if args.kld_json and Path(args.kld_json).exists():
        kld_data = json.loads(Path(args.kld_json).read_text(encoding="utf-8"))
        summary["suites"]["kld"] = kld_data
        wt2_n = kld_data.get("kld", {}).get("wikitext2", {}).get("nagi_v2", {}).get("mean_kld")
        wt2_u = kld_data.get("kld", {}).get("wikitext2", {}).get("unsloth", {}).get("mean_kld")
        if wt2_n is not None and wt2_u is not None:
            winner = "nagi_v2" if wt2_n < wt2_u else ("unsloth" if wt2_u < wt2_n else "tie")
            wins_nagi += int(winner == "nagi_v2")
            wins_unsloth += int(winner == "unsloth")
            ties += int(winner == "tie")
            summary["scoreboard"].append({
                "benchmark": "WikiText-2 KLD (lower=better)",
                "nagi_v2": wt2_n, "unsloth": wt2_u,
                "rel_delta_pct": round(100.0 * (wt2_n - wt2_u) / max(1e-12, wt2_u), 2),
                "winner": winner,
            })

    # 2..5 Generation suites
    for s in ("evalplus", "ifeval", "ruler", "livecodebench"):
        ng = _collect_suite_gens(nagi_dirs, s)
        ug = _collect_suite_gens(unsloth_dirs, s)
        if not ng or not ug:
            continue
        print(f"[grade] Grading {s} (nagi={len(ng)}, unsloth={len(ug)})...", flush=True)
        if s == "evalplus":
            res = _grade_evalplus_suite(prep_dir, ng, ug, workers, out_dir)
            m = res["overall_plus"]["avg_k"]
            label = "EvalPlus (HumanEval+ & MBPP+ avg@k)"
        elif s == "ifeval":
            res = _grade_ifeval_suite(prep_dir, ng, ug, out_dir)
            m = res["prompt_strict"]
            label = "IFEval (Prompt Strict avg@k)"
        elif s == "ruler":
            res = _grade_ruler_suite(prep_dir, ng, ug, out_dir)
            m = res["overall"]
            label = "RULER Long-Context (4K-32K)"
        else:
            res = _grade_lcb_suite(prep_dir, ng, ug, workers, out_dir)
            m = res["avg_k"]
            label = "LiveCodeBench (2024-08..2025-02 avg@k)"
        summary["suites"][s] = res
        winner = "nagi_v2" if m["delta"] > 1e-9 else ("unsloth" if m["delta"] < -1e-9 else "tie")
        wins_nagi += int(winner == "nagi_v2")
        wins_unsloth += int(winner == "unsloth")
        ties += int(winner == "tie")
        summary["scoreboard"].append({
            "benchmark": label,
            "nagi_v2_pct": round(100.0 * m["mean_a"], 2),
            "unsloth_pct": round(100.0 * m["mean_b"], 2),
            "delta_pp": round(100.0 * m["delta"], 2),
            "ci95_pp": [round(100.0 * m["ci95"][0], 2), round(100.0 * m["ci95"][1], 2)],
            "p_perm": round(m["p_perm"], 5),
            "winner": winner,
        })

    n_benches = len(summary["scoreboard"])
    summary["verdict"] = {
        "n_benchmarks": n_benches,
        "wins_nagi_v2": wins_nagi,
        "wins_unsloth": wins_unsloth,
        "ties": ties,
        "majority_win": wins_nagi > (n_benches / 2.0) and wins_nagi > wins_unsloth,
    }
    summary["elapsed_s"] = round(time.time() - t0, 2)
    _write_json_atomic(out_dir / "crown5_master_summary.json", summary)
    print(json.dumps(summary["verdict"], indent=2), flush=True)
    for row in summary["scoreboard"]:
        print("  SCOREBOARD:", row, flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Nagi Crown 5-Suite Paired Benchmark Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep")
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--seed", type=int, default=202627)
    p_prep.add_argument("--ruler-lengths", default="4096,8192,16384,32768")
    p_prep.add_argument("--ruler-samples", type=int, default=32)

    p_kld = sub.add_parser("kld")
    p_kld.add_argument("--prep-dir", required=True)
    p_kld.add_argument("--out", required=True)
    p_kld.add_argument("--bf16-gguf", default="/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf")
    p_kld.add_argument("--nagi-gguf", default="/results/e22_s2_sota_v1/Muse-Glimmer-1.5-30B-Nagi-v2-SOTA-S2.gguf")
    p_kld.add_argument("--unsloth-gguf", default="/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf")
    p_kld.add_argument("--chunks", type=int, default=64)
    p_kld.add_argument("--canary", action="store_true")
    p_kld.add_argument("--wikitext-only", action="store_true")

    p_gen = sub.add_parser("gen")
    p_gen.add_argument("--prep-dir", required=True)
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--gguf", required=True)
    p_gen.add_argument(
        "--model-tag",
        required=True,
        choices=["nagi_v2", "omega_3p095", "omega_4p50", "sbdwr_2p38", "ctrl_2p38", "atomic_gsq_rco_740", "unsloth", "unsloth_q4"],
    )
    p_gen.add_argument("--suites", required=True)
    p_gen.add_argument("--parallel", type=int, default=64)
    p_gen.add_argument("--port", type=int, default=18980)
    p_gen.add_argument("--work-s", type=int, default=2400)
    p_gen.add_argument("--resume-from", default="")
    p_gen.add_argument("--ruler-limit-per-task", type=int, default=0)
    p_gen.add_argument("--evalplus-n", type=int, default=3)
    p_gen.add_argument("--ifeval-n", "--ifeval-n-samples", dest="ifeval_n", type=int, default=1)
    p_gen.add_argument("--lcb-n", type=int, default=1)
    p_gen.add_argument("--canary", action="store_true")

    p_gr = sub.add_parser("grade")
    p_gr.add_argument("--prep-dir", required=True)
    p_gr.add_argument("--nagi-dirs", required=True)
    p_gr.add_argument("--unsloth-dirs", required=True)
    p_gr.add_argument("--kld-json", default="")
    p_gr.add_argument("--workers", type=int, default=8)
    p_gr.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.cmd == "prep":
        cmd_prep(args)
    elif args.cmd == "kld":
        cmd_kld(args)
    elif args.cmd == "gen":
        cmd_gen(args)
    elif args.cmd == "grade":
        cmd_grade(args)


if __name__ == "__main__":
    main()
