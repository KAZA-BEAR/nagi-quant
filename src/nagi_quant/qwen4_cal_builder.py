"""Standalone zero-leak 5-domain calibration & holdout builder for `E26` on `Qwen/Qwen4-35B-A3B`.

- Builds compact `e26_cal_v1.pt` (`cal_ids: int32 [256, 1024]`, `cal_dom: int64 [256]`,
  `val_ids: int32 [80, 1024]`, `val_dom: int64 [80]`, `domains`, `meta`) across 5 domains:
  `fineweb`, `code`, `math`, `agentic`, `ifeval`.
- Zero `transformers` version lock: tries `AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B",
  trust_remote_code=False)` and falls back cleanly to `huggingface_hub.hf_hub_download(...,
  "tokenizer-compat/tokenizer.json")` (falling back to `"tokenizer.json"` only if absent) +
  `tokenizers.Tokenizer.from_file(...)`, verifying `eos_token_id == 248044`.
- Enforces an exact raw 8-gram token zero-leak guard between `cal` and `val` (`0` overlaps) AND
  against every eval benchmark file found in `/results/cache/benchmarks/` (`math500`, `humaneval`,
  `mmlu_pro`, `gsm8k`, `evalplus`, `ifeval`), dropping any colliding candidate sequence.
- Fail-closed real-data guard: when `smoke_test=False`, procedural fallback is strictly forbidden
  (`procedural_docs_used == 0`); raises `RuntimeError` if real ungated Parquet-native datasets
  cannot fill every domain's `cal + val` target sequences.
- Supports `--smoke-test` (local offline synthetic verification with `0` network calls) and
  `--c0-cache` (fail-fast `llama-perplexity` probe + `e26_cal_v1.pt` build BEFORE resumable Modal
  `C0` 106.4 GB GGUF download).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen4-35B-A3B"
EXPECTED_EOS_TOKEN_ID = 248044
EXPECTED_VOCAB_SIZE = 248320
DOMAINS: List[str] = ["fineweb", "code", "math", "agentic", "ifeval"]
DEFAULT_N_CAL = 256
DEFAULT_N_VAL = 80
DEFAULT_SEQ_LEN = 1024
DEFAULT_NGRAM_N = 8
DEFAULT_SEED = 202626

BENCHMARK_KEYWORDS: Tuple[str, ...] = (
    "math500",
    "humaneval",
    "mmlu_pro",
    "gsm8k",
    "evalplus",
    "ifeval",
)

C0_HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
C0_REQUIRED_FILES: Tuple[str, ...] = (
    "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
    "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
    "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "imatrix_unsloth.gguf_file",
)


def _split_counts(total: int, n_domains: int = 5) -> List[int]:
    if total < n_domains:
        raise ValueError(f"total={total} must be >= n_domains={n_domains}")
    base, rem = divmod(int(total), int(n_domains))
    return [base + (1 if i < rem else 0) for i in range(n_domains)]


# ---------------------------------------------------------------------------
# 1. Version-Independent Qwen4 Tokenizer Loader (Verified eos_token_id=248044)
# ---------------------------------------------------------------------------


class Qwen4Tokenizer:
    """Unified fast tokenizer wrapper supporting transformers, raw tokenizers.json, and offline smoke."""

    def __init__(
        self,
        encode_fn: Callable[[str], List[int]],
        *,
        eos_token_id: int,
        vocab_size: int,
        backend: str,
        eos_token_str: str = "<|endoftext|>",
        model_id: str = MODEL_ID,
    ) -> None:
        if int(eos_token_id) != EXPECTED_EOS_TOKEN_ID:
            raise ValueError(
                f"Expected Qwen4 eos_token_id={EXPECTED_EOS_TOKEN_ID}, got {eos_token_id}"
            )
        if int(vocab_size) <= EXPECTED_EOS_TOKEN_ID:
            raise ValueError(
                f"Tokenizer vocab_size={vocab_size} does not contain eos_token_id={EXPECTED_EOS_TOKEN_ID}"
            )
        self._encode_fn = encode_fn
        self.eos_token_id = int(eos_token_id)
        self.vocab_size = int(vocab_size)
        self.backend = str(backend)
        self.eos_token_str = str(eos_token_str)
        self.model_id = str(model_id)

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return [int(t) for t in self._encode_fn(text)]


class _SyntheticSmokeTokenizer:
    """Deterministic zero-network tokenizer mapping tokens to [16, 240000) with eos=248044."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\n")

    def __call__(self, text: str) -> List[int]:
        out: List[int] = []
        for m in self._TOKEN_RE.finditer(text):
            tok = m.group(0)
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            tid = 16 + (int.from_bytes(h, "little") % 239_984)
            out.append(tid)
        return out


def _verify_eos_in_hf_config(model_id: str) -> Optional[int]:
    """Best-effort check of `eos_token_id` in HF config.json without importing transformers."""
    try:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=model_id, filename="config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        val = tc.get("eos_token_id")
        if isinstance(val, list) and val:
            val = val[0]
        return int(val) if val is not None else None
    except Exception:
        return None


def load_qwen4_tokenizer(
    model_id: str = MODEL_ID,
    *,
    tokenizer_json: Optional[Path] = None,
    smoke_test: bool = False,
) -> Qwen4Tokenizer:
    """Load Qwen4 tokenizer with guaranteed fallback to `tokenizers.Tokenizer.from_file`."""
    if smoke_test:
        return Qwen4Tokenizer(
            _SyntheticSmokeTokenizer(),
            eos_token_id=EXPECTED_EOS_TOKEN_ID,
            vocab_size=EXPECTED_VOCAB_SIZE,
            backend="synthetic_smoke",
            eos_token_str="<|endoftext|>",
            model_id=model_id,
        )

    # Path 1: Explicit local tokenizer.json file
    if tokenizer_json is not None and Path(tokenizer_json).exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_json))
        vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
        eos_str = tok.id_to_token(EXPECTED_EOS_TOKEN_ID)
        if eos_str is None:
            raise ValueError(
                f"Token ID {EXPECTED_EOS_TOKEN_ID} missing from local tokenizer.json ({tokenizer_json})"
            )
        assert tok.token_to_id(eos_str) == EXPECTED_EOS_TOKEN_ID
        return Qwen4Tokenizer(
            lambda s: tok.encode(s, add_special_tokens=False).ids,
            eos_token_id=EXPECTED_EOS_TOKEN_ID,
            vocab_size=max(vocab_size, EXPECTED_VOCAB_SIZE),
            backend="tokenizers_local",
            eos_token_str=str(eos_str),
            model_id=model_id,
        )

    # Path 2: Try transformers AutoTokenizer first
    transformers_err: Optional[str] = None
    try:
        from transformers import AutoTokenizer  # type: ignore

        hf_tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        eos_tok_str = hf_tok.convert_ids_to_tokens(EXPECTED_EOS_TOKEN_ID)
        if eos_tok_str is None:
            raise ValueError(f"AutoTokenizer missing expected eos_token_id={EXPECTED_EOS_TOKEN_ID}")
        reported_eos = getattr(hf_tok, "eos_token_id", None)
        if isinstance(reported_eos, list):
            reported_eos = reported_eos[0] if reported_eos else None
        if reported_eos is not None and int(reported_eos) != EXPECTED_EOS_TOKEN_ID:
            # Verify 248044 is still the canonical <|endoftext|> / config EOS token
            eot_id = hf_tok.convert_tokens_to_ids("<|endoftext|>")
            if eot_id != EXPECTED_EOS_TOKEN_ID and str(eos_tok_str) not in ("<|endoftext|>", "<|im_end|>"):
                raise ValueError(
                    f"AutoTokenizer eos_token_id={reported_eos} != {EXPECTED_EOS_TOKEN_ID} "
                    f"and id {EXPECTED_EOS_TOKEN_ID} maps to {eos_tok_str!r}"
                )
        vocab_size = int(len(hf_tok))
        print(
            f"[qwen4_cal] Loaded tokenizer via AutoTokenizer | vocab={vocab_size} "
            f"| eos={EXPECTED_EOS_TOKEN_ID} ({eos_tok_str!r})",
            flush=True,
        )
        return Qwen4Tokenizer(
            lambda s: hf_tok.encode(s, add_special_tokens=False),
            eos_token_id=EXPECTED_EOS_TOKEN_ID,
            vocab_size=max(vocab_size, EXPECTED_VOCAB_SIZE),
            backend="transformers",
            eos_token_str=str(eos_tok_str),
            model_id=model_id,
        )
    except Exception as exc:
        transformers_err = f"{type(exc).__name__}: {exc}"
        print(
            f"[qwen4_cal] AutoTokenizer unavailable ({transformers_err}); "
            f"falling back to direct tokenizers.Tokenizer from tokenizer-compat/tokenizer.json",
            flush=True,
        )

    # Path 3: Zero-transformers-dependency direct tokenizer.json via huggingface_hub + tokenizers
    # Qwen/Qwen4-35B-A3B ships tokenizer-compat/tokenizer.json (root tokenizer.json is HTTP 404).
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_file: Optional[str] = None
    tok_filename: Optional[str] = None
    dl_errors: List[str] = []
    for cand_fname in ("tokenizer-compat/tokenizer.json", "tokenizer.json"):
        try:
            tok_file = hf_hub_download(repo_id=model_id, filename=cand_fname)
            tok_filename = cand_fname
            break
        except Exception as exc:
            dl_errors.append(f"{cand_fname}: {type(exc).__name__}: {exc}")
    if tok_file is None:
        raise RuntimeError(
            f"Failed to download tokenizer json from {model_id} "
            f"(tried tokenizer-compat/tokenizer.json then tokenizer.json; "
            f"errors={dl_errors}; prior AutoTokenizer error={transformers_err})"
        )

    tok = Tokenizer.from_file(tok_file)
    vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
    eos_str = tok.id_to_token(EXPECTED_EOS_TOKEN_ID)
    if eos_str is None:
        raise RuntimeError(
            f"Direct {tok_filename} from {model_id} missing eos_token_id={EXPECTED_EOS_TOKEN_ID} "
            f"(vocab_size={vocab_size}, prior AutoTokenizer error: {transformers_err})"
        )
    assert tok.token_to_id(eos_str) == EXPECTED_EOS_TOKEN_ID
    cfg_eos = _verify_eos_in_hf_config(model_id)
    if cfg_eos is not None and cfg_eos != EXPECTED_EOS_TOKEN_ID:
        raise RuntimeError(
            f"HF config.json eos_token_id={cfg_eos} != expected {EXPECTED_EOS_TOKEN_ID}"
        )
    print(
        f"[qwen4_cal] Loaded direct tokenizers.Tokenizer ({tok_filename} -> {tok_file}) | "
        f"vocab={vocab_size} | eos={EXPECTED_EOS_TOKEN_ID} ({eos_str!r}) | cfg_eos={cfg_eos}",
        flush=True,
    )
    return Qwen4Tokenizer(
        lambda s: tok.encode(s, add_special_tokens=False).ids,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        vocab_size=max(vocab_size, EXPECTED_VOCAB_SIZE),
        backend="tokenizers_direct",
        eos_token_str=str(eos_str),
        model_id=model_id,
    )


# ---------------------------------------------------------------------------
# 2. Exact Raw 8-Gram Token Zero-Leak Guard
# ---------------------------------------------------------------------------


def extract_ngram_keys(seq: Sequence[int], n: int = DEFAULT_NGRAM_N) -> List[bytes]:
    """Return exact 4*n-byte keys for every contiguous token n-gram in `seq`."""
    length = len(seq)
    if length < n:
        return []
    arr = np.asarray(seq, dtype=np.int32)
    raw = arr.tobytes()
    step = 4
    span = step * n
    return [raw[i * step : i * step + span] for i in range(length - n + 1)]


def add_seq_ngrams(target: Set[bytes], seq: Sequence[int], n: int = DEFAULT_NGRAM_N) -> None:
    length = len(seq)
    if length < n:
        return
    arr = np.asarray(seq, dtype=np.int32)
    raw = arr.tobytes()
    step = 4
    span = step * n
    for i in range(length - n + 1):
        target.add(raw[i * step : i * step + span])


def seq_has_ngram_overlap(
    seq: Sequence[int],
    forbidden_a: Set[bytes],
    forbidden_b: Optional[Set[bytes]] = None,
    n: int = DEFAULT_NGRAM_N,
) -> bool:
    length = len(seq)
    if length < n or (not forbidden_a and not forbidden_b):
        return False
    arr = np.asarray(seq, dtype=np.int32)
    raw = arr.tobytes()
    step = 4
    span = step * n
    if forbidden_b:
        for i in range(length - n + 1):
            key = raw[i * step : i * step + span]
            if key in forbidden_a or key in forbidden_b:
                return True
        return False
    for i in range(length - n + 1):
        if raw[i * step : i * step + span] in forbidden_a:
            return True
    return False


def audit_exact_ngram_zero_leak(
    cal_ids: torch.Tensor,
    val_ids: torch.Tensor,
    eval_ngrams: Set[bytes],
    *,
    n: int = DEFAULT_NGRAM_N,
) -> Dict[str, Any]:
    """Fail-closed exact n-gram audit between `cal` and `val` and against `eval_ngrams`."""
    cal_np = cal_ids.detach().cpu().numpy().astype(np.int32, copy=False)
    val_np = val_ids.detach().cpu().numpy().astype(np.int32, copy=False)

    val_ngrams: Set[bytes] = set()
    val_eval_overlaps = 0
    val_eval_seqs = 0
    for row in val_np:
        keys = extract_ngram_keys(row, n=n)
        hit = 0
        for k in keys:
            val_ngrams.add(k)
            if k in eval_ngrams:
                hit += 1
        if hit:
            val_eval_overlaps += hit
            val_eval_seqs += 1

    cal_val_overlaps = 0
    cal_val_seqs = 0
    cal_eval_overlaps = 0
    cal_eval_seqs = 0
    for row in cal_np:
        keys = extract_ngram_keys(row, n=n)
        hv = 0
        he = 0
        for k in keys:
            if k in val_ngrams:
                hv += 1
            if k in eval_ngrams:
                he += 1
        if hv:
            cal_val_overlaps += hv
            cal_val_seqs += 1
        if he:
            cal_eval_overlaps += he
            cal_eval_seqs += 1

    zero_ok = (cal_val_overlaps == 0) and (cal_eval_overlaps == 0) and (val_eval_overlaps == 0)
    return {
        "ngram_n": int(n),
        "n_cal_seqs": int(cal_np.shape[0]),
        "n_val_seqs": int(val_np.shape[0]),
        "unique_val_ngrams": len(val_ngrams),
        "indexed_eval_ngrams": len(eval_ngrams),
        "cal_val_8gram_overlaps": int(cal_val_overlaps),
        "cal_val_colliding_seqs": int(cal_val_seqs),
        "cal_eval_8gram_overlaps": int(cal_eval_overlaps),
        "cal_eval_colliding_seqs": int(cal_eval_seqs),
        "val_eval_8gram_overlaps": int(val_eval_overlaps),
        "val_eval_colliding_seqs": int(val_eval_seqs),
        "zero_leak_verified": bool(zero_ok),
    }


# ---------------------------------------------------------------------------
# 3. Eval Benchmark Indexer (`/results/cache/benchmarks/`)
# ---------------------------------------------------------------------------


def _extract_strings_from_obj(obj: Any, out: List[str], *, min_chars: int = 16) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= min_chars:
            out.append(s)
    elif isinstance(obj, list):
        for item in obj:
            _extract_strings_from_obj(item, out, min_chars=min_chars)
    elif isinstance(obj, dict):
        priority_keys = (
            "problem",
            "question",
            "prompt",
            "instruction",
            "text",
            "content",
            "input",
            "canonical_solution",
            "solution",
            "answer",
            "query",
        )
        matched = False
        for k in priority_keys:
            if k in obj and isinstance(obj[k], str):
                s = obj[k].strip()
                if len(s) >= min_chars:
                    out.append(s)
                    matched = True
        if not matched:
            for v in obj.values():
                _extract_strings_from_obj(v, out, min_chars=min_chars)


def _load_texts_from_benchmark_file(path: Path) -> List[str]:
    out: List[str] = []
    suf = path.suffix.lower()
    try:
        if suf == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        _extract_strings_from_obj(json.loads(line), out)
                    except json.JSONDecodeError:
                        if len(line) >= 16:
                            out.append(line)
        elif suf == ".json":
            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            _extract_strings_from_obj(obj, out)
        elif suf in (".txt", ".md"):
            raw = path.read_text(encoding="utf-8", errors="ignore")
            for para in raw.split("\n\n"):
                s = para.strip()
                if len(s) >= 24:
                    out.append(s)
    except Exception as exc:
        print(f"[qwen4_cal] WARNING: failed to parse benchmark file {path}: {exc}", flush=True)
    return out


def index_eval_benchmarks(
    tokenizer: Qwen4Tokenizer,
    bench_dir: Path,
    *,
    extra_bench_dirs: Sequence[Path] = (),
    ngram_n: int = DEFAULT_NGRAM_N,
) -> Tuple[Set[bytes], List[Dict[str, Any]]]:
    """Scan `/results/cache/benchmarks/` (and optional extras) and index all exact eval 8-grams."""
    eval_ngrams: Set[bytes] = set()
    scanned: List[Dict[str, Any]] = []
    candidate_files: List[Path] = []

    if bench_dir.exists() and bench_dir.is_dir():
        for p in sorted(bench_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".json", ".jsonl", ".txt"):
                candidate_files.append(p)

    for extra_d in extra_bench_dirs:
        if extra_d.exists() and extra_d.is_dir():
            for p in sorted(extra_d.iterdir()):
                if not p.is_file() or p.suffix.lower() not in (".json", ".jsonl", ".txt"):
                    continue
                low = p.name.lower()
                if any(kw in low for kw in BENCHMARK_KEYWORDS):
                    candidate_files.append(p)

    seen_paths: Set[Path] = set()
    for fp in candidate_files:
        rp = fp.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        texts = _load_texts_from_benchmark_file(fp)
        before = len(eval_ngrams)
        for txt in texts:
            ids = tokenizer.encode(txt[:8192])
            if len(ids) >= ngram_n:
                add_seq_ngrams(eval_ngrams, ids, n=ngram_n)
        scanned.append(
            {
                "file": str(fp),
                "n_texts": len(texts),
                "added_ngrams": len(eval_ngrams) - before,
            }
        )
    print(
        f"[qwen4_cal] Indexed {len(eval_ngrams)} eval {ngram_n}-grams from {len(scanned)} benchmark files",
        flush=True,
    )
    return eval_ngrams, scanned


# ---------------------------------------------------------------------------
# 4. Five-Domain Real Data Sourcing + Deterministic Procedural Fallbacks
# ---------------------------------------------------------------------------


def _format_hf_row(row: Mapping[str, Any], domain: str) -> str:
    """Extract clean natural text from heterogeneous HF dataset schemas without repeating long wrappers."""
    if domain == "fineweb":
        for k in ("text", "content", "article"):
            v = row.get(k)
            if isinstance(v, str) and len(v.strip()) >= 200:
                return v.strip()
        return ""

    if domain == "code":
        for k in ("content", "code"):
            v = row.get(k)
            if isinstance(v, str) and len(v.strip()) >= 200:
                return v.strip()
        instr = str(row.get("instruction") or row.get("prompt") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or row.get("response") or row.get("solution") or "").strip()
        if instr and out:
            parts = [instr]
            if inp:
                parts.append(inp)
            parts.append(out)
            return "\n\n".join(parts)
        return ""

    if domain == "math":
        for k in ("text", "content"):
            v = row.get(k)
            if isinstance(v, str) and len(v.strip()) >= 200:
                return v.strip()
        q = str(row.get("problem") or row.get("question") or row.get("query") or "").strip()
        a = str(row.get("solution") or row.get("answer") or row.get("response") or "").strip()
        if q and a:
            return f"{q}\n\n{a}"
        return ""

    if domain == "agentic":
        # glaive-function-calling-v2: keep real tool-call dialogue (`chat`) and drop repetitive
        # pretty-printed OpenAPI `"parameters": {\n        "type": "object"` schema headers.
        if row.get("chat"):
            chat_txt = str(row.get("chat") or "").strip()
            chat_txt = chat_txt.replace("<|endoftext|>", "\n").strip()
            return chat_txt
        # apigen-function-calling / query + answers (omit repetitive OpenAPI schema boilerplate)
        if row.get("query") and row.get("answers"):
            q = str(row.get("query") or "").strip()
            ans = row.get("answers")
            a_s = ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)
            return f"{q}\n{a_s}"
        # conversations / messages list (skip boilerplate system tool-schema turn)
        conv = row.get("conversations") or row.get("messages")
        if isinstance(conv, list) and conv:
            segs: List[str] = []
            for turn in conv:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("from") or turn.get("role") or "").strip()
                val = str(turn.get("value") or turn.get("content") or "").strip()
                if role.lower() == "system":
                    continue
                if val:
                    segs.append(f"[{role}] {val}" if role else val)
            return "\n".join(segs)
        return ""

    if domain == "ifeval":
        msgs = row.get("messages") or row.get("conversations")
        if isinstance(msgs, list) and msgs:
            segs = []
            for turn in msgs:
                if not isinstance(turn, dict):
                    continue
                val = str(turn.get("content") or turn.get("value") or "").strip()
                if val:
                    segs.append(val)
            return "\n\n".join(segs)
        p = str(row.get("prompt") or row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        r = str(row.get("response") or row.get("output") or "").strip()
        parts = [x for x in (p, inp, r) if x]
        return "\n\n".join(parts)

    return ""


def _load_cached_fineweb(cache_root: Path, max_docs: int = 1200) -> Tuple[List[str], List[str]]:
    """Load cached `/results/cache/fineweb_edu_*.json` files if present."""
    docs: List[str] = []
    used: List[str] = []
    pattern = str(cache_root / "fineweb_edu_*.json")
    matches = sorted(glob.glob(pattern), key=lambda p: os.path.getsize(p), reverse=True)
    for m in matches:
        try:
            data = json.loads(Path(m).read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, list):
                for item in data:
                    txt = item if isinstance(item, str) else (item.get("text", "") if isinstance(item, dict) else "")
                    txt = str(txt).strip()
                    if len(txt) >= 300:
                        docs.append(txt[:16_000])
                        if len(docs) >= max_docs:
                            break
                used.append(m)
            if len(docs) >= max_docs:
                break
        except Exception as exc:
            print(f"[qwen4_cal] WARNING: could not read {m}: {exc}", flush=True)
    return docs, used


# Ordered per-domain verified ungated Parquet-native HF streaming specs:
# (repo_id, config_name, split, min_int_score)
HF_DOMAIN_SOURCES: Dict[str, List[Tuple[str, Optional[str], str, int]]] = {
    "fineweb": [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 3),
        ("wikimedia/wikipedia", "20231101.en", "train", 0),
    ],
    "code": [
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train", 0),
        ("sahil2801/CodeAlpaca-20k", None, "train", 0),
        ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", 0),
        ("nampdn-ai/tiny-codes", None, "train", 0),
    ],
    "math": [
        ("HuggingFaceTB/finemath", "finemath-4plus", "train", 0),
        ("open-web-math/open-web-math", None, "train", 0),
        ("AI-MO/NuminaMath-CoT", None, "train", 0),
    ],
    "agentic": [
        ("glaiveai/glaive-function-calling-v2", None, "train", 0),
        ("argilla/apigen-function-calling", None, "train", 0),
    ],
    "ifeval": [
        ("allenai/tulu-3-sft-personas-instruction-following", None, "train", 0),
        ("argilla/ifeval-like-data", "filtered", "train", 0),
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", 0),
    ],
}

# Optional cross-dataset disjoint val sources (eliminates within-repo JSON/tag template collisions
# and makes holdout evaluation strictly out-of-distribution across datasets).
HF_VAL_ONLY_SOURCES: Dict[str, List[Tuple[str, Optional[str], str, int]]] = {
    "agentic": [
        ("interstellarninja/hermes_reasoning_tool_use", None, "train", 0),
        ("NousResearch/hermes-function-calling-v1", "func_calling", "train", 0),
        ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", 0),
    ],
}


def _stream_hf_domain_docs(
    domain: str,
    target_chars: int,
    *,
    max_docs: int = 1200,
    seed: int = DEFAULT_SEED,
    max_rows_per_source: int = 4500,
    per_source_timeout_s: float = 45.0,
    sources_override: Optional[Sequence[Tuple[str, Optional[str], str, int]]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Stream real text docs from HF with deterministic per-source fallback (never crashes)."""
    from datasets import load_dataset  # type: ignore

    docs: List[str] = []
    total_chars = 0
    log: List[Dict[str, Any]] = []
    seen_fp: Set[str] = set()

    source_list = sources_override if sources_override is not None else HF_DOMAIN_SOURCES[domain]
    for repo_id, config_name, split, min_score in source_list:
        if total_chars >= target_chars and len(docs) >= max_docs // 2:
            break
        t_src = time.time()
        kept = 0
        scanned = 0
        err_msg: Optional[str] = None
        try:
            kwargs: Dict[str, Any] = {"split": split, "streaming": True}
            if config_name is not None:
                kwargs["name"] = config_name
            ds = load_dataset(repo_id, **kwargs)
            skip_n = 500 if domain == "fineweb" and "fineweb" in repo_id else 0
            for raw_i, row in enumerate(ds):
                if raw_i < skip_n:
                    continue
                scanned += 1
                if scanned > max_rows_per_source or (time.time() - t_src) > per_source_timeout_s:
                    break
                if min_score > 0:
                    try:
                        sc = int(row.get("int_score", 0) or 0)
                    except Exception:
                        sc = 0
                    if sc < min_score:
                        continue
                txt = _format_hf_row(row, domain)
                if len(txt) < 120:
                    continue
                txt = txt[:16_000]
                fp = hashlib.blake2b(re.sub(r"\s+", " ", txt[:512]).encode("utf-8"), digest_size=12).hexdigest()
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
                docs.append(txt)
                total_chars += len(txt)
                kept += 1
                if total_chars >= target_chars and len(docs) >= 120:
                    break
                if len(docs) >= max_docs:
                    break
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            print(f"[qwen4_cal] Fallback skip {domain}:{repo_id}({config_name}) -> {err_msg}", flush=True)
        log.append(
            {
                "repo": repo_id,
                "config": config_name,
                "split": split,
                "scanned": scanned,
                "kept": kept,
                "elapsed_s": round(time.time() - t_src, 2),
                "error": err_msg,
            }
        )
    return docs, log


# ---------------------------------------------------------------------------
# 5. Zero-Overlap Procedural Fallback Generators (Disjoint Partition by Split)
# ---------------------------------------------------------------------------

_VOCAB_POOL_A = (
    "astrophysics", "thermodynamics", "hydrology", "crystallography", "paleontology",
    "seismology", "aerodynamics", "electromagnetism", "spectroscopy", "geodesy",
    "cartography", "metallurgy", "biochemistry", "oceanography", "acoustics",
    "photonics", "tribology", "rheology", "mycology", "entomology",
    "glaciology", "volcanology", "dendrology", "limnology", "mineralogy",
    "petrology", "stratigraphy", "climatology", "radiometry", "interferometry",
)
_VOCAB_POOL_B = (
    "calibration", "oscillation", "diffraction", "propagation", "equilibrium",
    "attenuation", "dispersion", "refraction", "conduction", "convection",
    "adsorption", "flocculation", "sedimentation", "sublimation", "ionization",
    "polarization", "resonance", "hysteresis", "viscosity", "permittivity",
    "conductivity", "susceptibility", "anisotropy", "homogeneity", "stochasticity",
    "periodicity", "monotonicity", "orthogonality", "convexity", "ergodicity",
)
_VOCAB_ADJS = (
    "laminar", "turbulent", "isotropic", "anisotropic", "adiabatic", "isothermal",
    "harmonic", "anharmonic", "ballistic", "diffusive", "coherent", "incoherent",
    "asymptotic", "transient", "stationary", "quasiperiodic", "nonlocal", "dissipative",
    "conservative", "reversible", "irreversible", "degenerate", "symmetric", "chiral",
)
_VOCAB_VERBS = (
    "modulates", "stabilizes", "amplifies", "attenuates", "couples", "decouples",
    "constrains", "partitions", "transforms", "propagates", "integrates", "estimates",
    "quantifies", "interpolates", "extrapolates", "regularizes", "orthogonalizes", "decomposes",
)


def _generate_procedural_doc(domain: str, split_tag: str, doc_idx: int, rng: random.Random) -> str:
    """Generate high-entropy, split-disjoint procedural documents with zero cal/val 8-gram collisions."""
    is_cal = split_tag == "cal"
    pool_a = _VOCAB_POOL_A[0::2] if is_cal else _VOCAB_POOL_A[1::2]
    pool_b = _VOCAB_POOL_B[0::2] if is_cal else _VOCAB_POOL_B[1::2]
    adjs = _VOCAB_ADJS[0::2] if is_cal else _VOCAB_ADJS[1::2]
    verbs = _VOCAB_VERBS[0::2] if is_cal else _VOCAB_VERBS[1::2]
    pfx = "c" if is_cal else "v"
    tag = f"{domain}_{pfx}_{doc_idx:05d}"
    lines: List[str] = []

    if domain == "fineweb":
        for p in range(22):
            a, c = rng.sample(pool_a, 2)
            b = rng.choice(pool_b)
            adj1, adj2 = rng.sample(adjs, 2)
            v1, v2 = rng.sample(verbs, 2)
            sid = f"{tag}_{p}_{rng.randint(100000, 999999)}"
            if is_cal:
                lines.append(
                    f"Archive {sid} documents {adj1} {a} field notes from {rng.randint(1790, 2024)} "
                    f"tracking {rng.randint(100, 99999)} readings: {adj2} {b} {v1} {c} flux "
                    f"at ratio {rng.randint(10, 999)}/{rng.randint(1000, 9999)} while {v2} drift "
                    f"band {rng.randint(50, 8500)}m station {pfx}{rng.randint(1000, 9999)}."
                )
            else:
                lines.append(
                    f"Monograph {sid} catalogs {adj1} {a} measurements dated {rng.randint(1790, 2024)} "
                    f"spanning {rng.randint(100, 99999)} probes; {adj2} {b} {v1} {c} profiles "
                    f"near index {rng.randint(10, 999)}:{rng.randint(1000, 9999)} and {v2} residual "
                    f"stratum {rng.randint(50, 8500)}km beacon {pfx}{rng.randint(1000, 9999)}."
                )
    elif domain == "code":
        cls_name = f"Mod_{tag}_{rng.randint(1000, 9999)}"
        lines.append(f"class {cls_name}:")
        for m in range(16):
            fn = f"{pfx}_op_{rng.choice(pool_b)}_{doc_idx}_{m}"
            u = f"{pfx}{doc_idx}_{m}"
            k1 = rng.randint(2, 127)
            k2 = rng.randint(131, 4093)
            if is_cal:
                lines.append(
                    f"    def {fn}(self, seq_{u}, step_{u}={k1}):\n"
                    f"        tot_{u} = {rng.randint(1, 999)} / {rng.randint(1000, 9999)}\n"
                    f"        for pos_{u}, elem_{u} in enumerate(seq_{u}):\n"
                    f"            if (pos_{u} + step_{u}) % {k2}:\n"
                    f"                tot_{u} += elem_{u} * {rng.randint(2, 89)} / ({rng.randint(10, 99)} + abs(elem_{u}))\n"
                    f"        return tot_{u}\n"
                )
            else:
                lines.append(
                    f"    def {fn}(self, buf_{u}, span_{u}={k1}):\n"
                    f"        res_{u} = {rng.randint(1, 999)} * 1e-{rng.randint(2, 5)}\n"
                    f"        idx_{u} = 0\n"
                    f"        while idx_{u} < len(buf_{u}):\n"
                    f"            res_{u} -= buf_{u}[idx_{u}] / ({k2} + span_{u} + idx_{u})\n"
                    f"            idx_{u} += {rng.randint(1, 7)}\n"
                    f"        return res_{u}\n"
                )
    elif domain == "math":
        for step in range(22):
            a = rng.randint(3, 197)
            b = rng.randint(5, 193)
            c = rng.randint(11, 509)
            d = rng.randint(2, 23)
            u = f"{pfx}{doc_idx}_{step}"
            if is_cal:
                lines.append(
                    f"Proposition {u}: polynomial P_{u}(x)={a}x^{d}+{b}x-{c} modulo {rng.randint(101, 1999)} "
                    f"satisfies remainder R_{u}={(a * b + c) % (a + b + d)} over norm N_{u}={a * a + b * b} "
                    f"giving quotient Q_{u}={(a * b + c) / max(1, a * a + b * b):.6f} slack {rng.randint(1, 9999)}e-6."
                )
            else:
                lines.append(
                    f"Corollary {u}: functional F_{u}(t)={a}t^{d}-{b}t+{c} ring {rng.randint(101, 1999)} "
                    f"yields residue K_{u}={(a * c + b) % (a + b + d)} under weight W_{u}={a * a + c * c} "
                    f"bounding ratio M_{u}={(a * c + b) / max(1, a * a + c * c):.6f} margin {rng.randint(1, 9999)}e-5."
                )
    elif domain == "agentic":
        for t in range(18):
            tool = f"{rng.choice(pool_a)}_{rng.choice(pool_b)}_{pfx}_{doc_idx}_{t}"
            req = f"{pfx}req_{doc_idx}_{t}_{rng.randint(1000, 9999)}"
            chk = hashlib.blake2b(req.encode(), digest_size=6).hexdigest()
            if is_cal:
                lines.append(
                    f"INVOKE {tool} id={req} shard={rng.randint(0, 255)} ms={rng.randint(10, 4000)} "
                    f"zone={rng.choice(adjs)}_{rng.randint(1, 99)} -> ACK {req} rows={rng.randint(1, 90000)} hash={chk}"
                )
            else:
                lines.append(
                    f"DISPATCH {tool} token={req} bucket={rng.randint(0, 255)} ttl={rng.randint(10, 4000)} "
                    f"cluster={rng.choice(adjs)}_{rng.randint(1, 99)} => DONE {req} items={rng.randint(1, 90000)} digest={chk}"
                )
    else:  # ifeval
        for item in range(20):
            topic = f"{rng.choice(adjs)} {rng.choice(pool_a)} {rng.choice(pool_b)}"
            kw = f"{rng.choice(verbs)}_{pfx}_{doc_idx}_{item}"
            cnt = rng.randint(2, 9)
            code = hashlib.blake2b(f"{tag}_{item}".encode(), digest_size=4).hexdigest()
            if is_cal:
                lines.append(
                    f"Directive {code}: condense {topic} into {cnt} clauses embedding '{kw}' tag {rng.randint(10000, 99999)}. "
                    f"Output {code}: <{kw}> datum {item} records {rng.randint(10, 9999)} units across {cnt} bins ok_{code}."
                )
            else:
                lines.append(
                    f"Constraint {code}: rewrite {topic} using {cnt} entries containing '{kw}' stamp {rng.randint(10000, 99999)}. "
                    f"Answer {code}: [{kw}] entry {item} logs {rng.randint(10, 9999)} ticks over {cnt} slots pass_{code}."
                )
    return "\n".join(lines)


def _pack_clean_sequences(
    docs: Sequence[str],
    tokenizer: Qwen4Tokenizer,
    *,
    target_n: int,
    seq_len: int,
    forbidden_a: Set[bytes],
    forbidden_b: Optional[Set[bytes]],
    ngram_n: int,
    domain: str,
    split_tag: str,
    rng: random.Random,
    register_into: Optional[Set[bytes]] = None,
    allow_procedural_fallback: bool = False,
) -> Tuple[List[List[int]], Dict[str, int]]:
    """Pack exact `seq_len` sequences from `docs`, dropping any sequence with forbidden n-gram overlap.

    Fail-closed: when `allow_procedural_fallback=False`, raises `RuntimeError` if real `docs`
    cannot supply `target_n` clean sequences (never silently synthesizes procedural text).
    """
    accepted: List[List[int]] = []
    candidates_checked = 0
    dropped_overlap = 0
    dropped_docs_overlap = 0
    procedural_docs_used = 0
    eos = tokenizer.eos_token_id
    buf: List[int] = []

    def _drain_buffer() -> None:
        nonlocal buf, candidates_checked, dropped_overlap
        while len(buf) >= seq_len and len(accepted) < target_n:
            cand = buf[:seq_len]
            buf = buf[seq_len:]
            candidates_checked += 1
            if seq_has_ngram_overlap(cand, forbidden_a, forbidden_b, n=ngram_n):
                dropped_overlap += 1
                continue
            accepted.append(cand)
            if register_into is not None:
                add_seq_ngrams(register_into, cand, n=ngram_n)

    for doc in docs:
        if len(accepted) >= target_n:
            break
        ids = tokenizer.encode(doc)
        if not ids:
            continue
        # Per-document filter BEFORE packing prevents 1 colliding doc from poisoning clean neighbors
        if seq_has_ngram_overlap(ids, forbidden_a, forbidden_b, n=ngram_n):
            dropped_docs_overlap += 1
            continue
        buf.extend(ids)
        buf.append(eos)
        _drain_buffer()

    # Deterministic procedural fallback ONLY when explicitly enabled (smoke_test=True)
    if allow_procedural_fallback:
        max_proc = max(64, target_n * 8)
        while len(accepted) < target_n and procedural_docs_used < max_proc:
            pdoc = _generate_procedural_doc(domain, split_tag, procedural_docs_used, rng)
            procedural_docs_used += 1
            ids = tokenizer.encode(pdoc)
            if not ids:
                continue
            if seq_has_ngram_overlap(ids, forbidden_a, forbidden_b, n=ngram_n):
                dropped_docs_overlap += 1
                continue
            buf.extend(ids)
            buf.append(eos)
            _drain_buffer()

    if len(accepted) < target_n:
        raise RuntimeError(
            f"Domain {domain!r} ({split_tag}) could only produce {len(accepted)}/{target_n} "
            f"clean {seq_len}-token sequences from {len(docs)} real docs "
            f"(checked={candidates_checked}, dropped_overlap={dropped_overlap}, "
            f"dropped_docs_overlap={dropped_docs_overlap}, "
            f"allow_procedural_fallback={allow_procedural_fallback})"
        )

    return accepted, {
        "accepted": len(accepted),
        "candidates_checked": candidates_checked,
        "dropped_overlap": dropped_overlap,
        "dropped_docs_overlap": dropped_docs_overlap,
        "procedural_docs_used": procedural_docs_used,
    }


# ---------------------------------------------------------------------------
# 6. End-to-End Dataset Builder & Validator
# ---------------------------------------------------------------------------


def build_e26_calibration(
    *,
    out_path: Path,
    model_id: str = MODEL_ID,
    cache_root: Path = Path("/results/cache"),
    bench_dir: Path = Path("/results/cache/benchmarks"),
    extra_bench_dirs: Sequence[Path] = (Path("/results/crown5_prep_v1"),),
    tokenizer_json: Optional[Path] = None,
    n_cal: int = DEFAULT_N_CAL,
    n_val: int = DEFAULT_N_VAL,
    seq_len: int = DEFAULT_SEQ_LEN,
    ngram_n: int = DEFAULT_NGRAM_N,
    seed: int = DEFAULT_SEED,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Build and atomically save `e26_cal_v1.pt` with fail-closed exact 8-gram zero-leak verification."""
    t0 = time.time()
    rng = random.Random(int(seed))
    cal_counts = _split_counts(n_cal, len(DOMAINS))
    val_counts = _split_counts(n_val, len(DOMAINS))

    tokenizer = load_qwen4_tokenizer(
        model_id=model_id,
        tokenizer_json=tokenizer_json,
        smoke_test=smoke_test,
    )
    eval_ngrams, scanned_benches = index_eval_benchmarks(
        tokenizer,
        bench_dir=bench_dir,
        extra_bench_dirs=extra_bench_dirs if not smoke_test else (),
        ngram_n=ngram_n,
    )

    val_seqs_all: List[List[int]] = []
    val_dom_all: List[int] = []
    cal_seqs_all: List[List[int]] = []
    cal_dom_all: List[int] = []
    val_ngrams: Set[bytes] = set()
    per_domain_meta: Dict[str, Any] = {}

    # Stage A: gather raw documents per domain and split strictly disjointly into (val_docs, cal_docs)
    domain_splits: Dict[str, Tuple[List[str], List[str], Dict[str, Any]]] = {}
    for d_idx, d_name in enumerate(DOMAINS):
        need_c = cal_counts[d_idx]
        need_v = val_counts[d_idx]
        # ~3.5x oversampling budget in chars (~4.2 chars/tok) to comfortably absorb collision drops
        target_chars = int((need_c + need_v) * seq_len * 4.2 * 3.5)
        docs: List[str] = []
        src_info: Dict[str, Any] = {"cached_files": [], "hf_sources": []}

        if not smoke_test:
            if d_name == "fineweb":
                c_docs, c_files = _load_cached_fineweb(cache_root, max_docs=1600)
                docs.extend(c_docs)
                src_info["cached_files"] = c_files
            if sum(len(x) for x in docs) < target_chars:
                hf_docs, hf_log = _stream_hf_domain_docs(
                    d_name,
                    target_chars=max(0, target_chars - sum(len(x) for x in docs)),
                    max_docs=2400,
                    seed=seed + d_idx * 97,
                )
                docs.extend(hf_docs)
                src_info["hf_sources"] = hf_log

        # Deduplicate docs globally within domain before splitting
        dedup_docs: List[str] = []
        seen_doc: Set[str] = set()
        for txt in docs:
            norm_k = hashlib.blake2b(re.sub(r"\s+", " ", txt[:512]).encode("utf-8"), digest_size=12).hexdigest()
            if norm_k in seen_doc:
                continue
            seen_doc.add(norm_k)
            dedup_docs.append(txt)

        d_rng = random.Random(int(seed) + d_idx * 1009)
        if not smoke_test and d_name in HF_VAL_ONLY_SOURCES:
            val_target_chars = int(need_v * seq_len * 4.2 * 3.5)
            v_hf_docs, v_hf_log = _stream_hf_domain_docs(
                d_name,
                target_chars=val_target_chars,
                max_docs=1000,
                seed=seed + 777 + d_idx * 97,
                sources_override=HF_VAL_ONLY_SOURCES[d_name],
            )
            src_info["hf_val_sources"] = v_hf_log
            d_rng.shuffle(v_hf_docs)
            d_rng.shuffle(dedup_docs)
            val_docs = v_hf_docs
            cal_docs = dedup_docs
        else:
            d_rng.shuffle(dedup_docs)
            val_frac = (need_v * 1.35) / max(1.0, float(need_c) + need_v * 1.35)
            n_val_docs = int(round(len(dedup_docs) * val_frac))
            if dedup_docs:
                n_val_docs = max(1, min(len(dedup_docs) - 1, n_val_docs)) if len(dedup_docs) >= 2 else 1
            val_docs = dedup_docs[:n_val_docs]
            cal_docs = dedup_docs[n_val_docs:]
        src_info["dedup_docs_total"] = len(dedup_docs)
        src_info["val_docs_pool"] = len(val_docs)
        src_info["cal_docs_pool"] = len(cal_docs)
        domain_splits[d_name] = (val_docs, cal_docs, src_info)

    # Stage B: Pack ALL val sequences first (filtered against eval_ngrams) and register ALL val 8-grams
    # Registering val across all domains before packing cal guarantees ZERO cross-domain cal<->val overlaps too!
    for d_idx, d_name in enumerate(DOMAINS):
        val_docs, _, src_info = domain_splits[d_name]
        v_rng = random.Random(int(seed) + 5000 + d_idx * 131)
        v_seqs, v_stats = _pack_clean_sequences(
            val_docs,
            tokenizer,
            target_n=val_counts[d_idx],
            seq_len=seq_len,
            forbidden_a=eval_ngrams,
            forbidden_b=None,
            ngram_n=ngram_n,
            domain=d_name,
            split_tag="val",
            rng=v_rng,
            register_into=val_ngrams,
            allow_procedural_fallback=smoke_test,
        )
        val_seqs_all.extend(v_seqs)
        val_dom_all.extend([d_idx] * len(v_seqs))
        per_domain_meta[d_name] = {"sources": src_info, "val": v_stats}

    # Stage C: Pack ALL cal sequences (filtered against BOTH eval_ngrams AND all val_ngrams!)
    for d_idx, d_name in enumerate(DOMAINS):
        _, cal_docs, _ = domain_splits[d_name]
        c_rng = random.Random(int(seed) + 9000 + d_idx * 173)
        c_seqs, c_stats = _pack_clean_sequences(
            cal_docs,
            tokenizer,
            target_n=cal_counts[d_idx],
            seq_len=seq_len,
            forbidden_a=eval_ngrams,
            forbidden_b=val_ngrams,
            ngram_n=ngram_n,
            domain=d_name,
            split_tag="cal",
            rng=c_rng,
            register_into=None,
            allow_procedural_fallback=smoke_test,
        )
        cal_seqs_all.extend(c_seqs)
        cal_dom_all.extend([d_idx] * len(c_seqs))
        per_domain_meta[d_name]["cal"] = c_stats

    procedural_docs_used = sum(
        int(d_meta["val"]["procedural_docs_used"]) + int(d_meta["cal"]["procedural_docs_used"])
        for d_meta in per_domain_meta.values()
    )
    if not smoke_test:
        if procedural_docs_used != 0:
            raise RuntimeError(
                f"Fail-closed guard violated: procedural_docs_used={procedural_docs_used} != 0 "
                f"when smoke_test=False"
            )
        assert procedural_docs_used == 0

    cal_ids = torch.tensor(cal_seqs_all, dtype=torch.int32)
    cal_dom = torch.tensor(cal_dom_all, dtype=torch.int64)
    val_ids = torch.tensor(val_seqs_all, dtype=torch.int32)
    val_dom = torch.tensor(val_dom_all, dtype=torch.int64)

    # Hard structural & range invariants
    assert cal_ids.shape == (n_cal, seq_len) and cal_ids.dtype == torch.int32
    assert cal_dom.shape == (n_cal,) and cal_dom.dtype == torch.int64
    assert val_ids.shape == (n_val, seq_len) and val_ids.dtype == torch.int32
    assert val_dom.shape == (n_val,) and val_dom.dtype == torch.int64
    assert int(cal_ids.min().item()) >= 0 and int(cal_ids.max().item()) < tokenizer.vocab_size
    assert int(val_ids.min().item()) >= 0 and int(val_ids.max().item()) < tokenizer.vocab_size

    # Stage D: Fail-closed independent exact 8-gram zero-leak audit
    audit = audit_exact_ngram_zero_leak(cal_ids, val_ids, eval_ngrams, n=ngram_n)
    if not audit["zero_leak_verified"]:
        raise RuntimeError(f"Zero-leak exact {ngram_n}-gram audit FAILED: {audit}")

    meta: Dict[str, Any] = {
        "schema_version": "e26_cal_v1",
        "model_id": model_id,
        "tokenizer_backend": tokenizer.backend,
        "eos_token_id": tokenizer.eos_token_id,
        "eos_token_str": tokenizer.eos_token_str,
        "vocab_size": tokenizer.vocab_size,
        "seq_len": int(seq_len),
        "n_cal": int(n_cal),
        "n_val": int(n_val),
        "cal_counts": cal_counts,
        "val_counts": val_counts,
        "seed": int(seed),
        "smoke_test": bool(smoke_test),
        "procedural_docs_used": int(procedural_docs_used),
        "benchmarks_scanned": scanned_benches,
        "per_domain": per_domain_meta,
        "zero_leak_audit": audit,
        "build_wall_s": round(time.time() - t0, 2),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    payload = {
        "cal_ids": cal_ids,
        "cal_dom": cal_dom,
        "val_ids": val_ids,
        "val_dom": val_dom,
        "domains": list(DOMAINS),
        "meta": meta,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    print(
        f"[qwen4_cal] Saved {out_path} ({out_path.stat().st_size:,} B) in {meta['build_wall_s']}s | "
        f"zero_leak_audit={audit}",
        flush=True,
    )
    return meta


def validate_cal_pt(
    path: Path,
    *,
    expected_n_cal: int = DEFAULT_N_CAL,
    expected_n_val: int = DEFAULT_N_VAL,
    expected_seq_len: int = DEFAULT_SEQ_LEN,
    ngram_n: int = DEFAULT_NGRAM_N,
    allow_smoke_test: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify an existing `e26_cal_v1.pt` matches exact shapes, dtypes, eos_token_id, and 0 cal-val 8-gram overlap."""
    if not path.exists() or not path.is_file():
        return False, {"reason": "missing"}
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(obj, dict):
            return False, {"reason": "not_a_dict"}
        for k in ("cal_ids", "cal_dom", "val_ids", "val_dom", "domains", "meta"):
            if k not in obj:
                return False, {"reason": f"missing_key:{k}"}
        cal_ids = obj["cal_ids"]
        cal_dom = obj["cal_dom"]
        val_ids = obj["val_ids"]
        val_dom = obj["val_dom"]
        if cal_ids.dtype != torch.int32 or tuple(cal_ids.shape) != (expected_n_cal, expected_seq_len):
            return False, {"reason": f"bad_cal_ids:{cal_ids.dtype}:{tuple(cal_ids.shape)}"}
        if cal_dom.dtype != torch.int64 or tuple(cal_dom.shape) != (expected_n_cal,):
            return False, {"reason": f"bad_cal_dom:{cal_dom.dtype}:{tuple(cal_dom.shape)}"}
        if val_ids.dtype != torch.int32 or tuple(val_ids.shape) != (expected_n_val, expected_seq_len):
            return False, {"reason": f"bad_val_ids:{val_ids.dtype}:{tuple(val_ids.shape)}"}
        if val_dom.dtype != torch.int64 or tuple(val_dom.shape) != (expected_n_val,):
            return False, {"reason": f"bad_val_dom:{val_dom.dtype}:{tuple(val_dom.shape)}"}
        if list(obj["domains"]) != DOMAINS:
            return False, {"reason": f"bad_domains:{obj['domains']}"}
        meta = obj["meta"]
        if int(meta.get("eos_token_id", -1)) != EXPECTED_EOS_TOKEN_ID:
            return False, {"reason": f"bad_eos_token_id:{meta.get('eos_token_id')}"}
        if not allow_smoke_test and bool(meta.get("smoke_test", False)):
            return False, {"reason": "is_smoke_test_artifact"}
        proc_top = int(meta.get("procedural_docs_used", 0) or 0)
        proc_per_dom = 0
        per_dom = meta.get("per_domain")
        if isinstance(per_dom, dict):
            for dm in per_dom.values():
                if isinstance(dm, dict):
                    proc_per_dom += int((dm.get("val") or {}).get("procedural_docs_used", 0) or 0)
                    proc_per_dom += int((dm.get("cal") or {}).get("procedural_docs_used", 0) or 0)
        proc_total = max(proc_top, proc_per_dom)
        if not allow_smoke_test and proc_total != 0:
            return False, {"reason": f"procedural_docs_used:{proc_total}"}
        audit = audit_exact_ngram_zero_leak(cal_ids, val_ids, set(), n=ngram_n)
        if audit["cal_val_8gram_overlaps"] != 0:
            return False, {"reason": f"cal_val_overlap:{audit['cal_val_8gram_overlaps']}"}
        if not bool(meta.get("zero_leak_audit", {}).get("zero_leak_verified", False)):
            return False, {"reason": "meta_zero_leak_not_verified"}
        return True, {
            "status": "valid",
            "bytes": path.stat().st_size,
            "tokenizer_backend": meta.get("tokenizer_backend"),
            "eos_token_id": meta.get("eos_token_id"),
            "procedural_docs_used": proc_total,
            "zero_leak_audit": meta.get("zero_leak_audit"),
        }
    except Exception as exc:
        return False, {"reason": f"load_error:{type(exc).__name__}:{exc}"}


# ---------------------------------------------------------------------------
# 7. Modal C0 Cache Orchestration Helper (Resumable HF Downloads + Probe)
# ---------------------------------------------------------------------------


def probe_llama_cpp_qwen4exp() -> Dict[str, Any]:
    """Probe `/app/llama-perplexity --version` and binary support for `qwen4exp`."""
    out: Dict[str, Any] = {
        "llama_perplexity_path": "/app/llama-perplexity",
        "llama_perplexity_exists": Path("/app/llama-perplexity").exists(),
        "version_rc": None,
        "version_stdout": "",
        "version_stderr": "",
        "qwen4exp_supported": False,
        "binary_markers": {},
    }
    if out["llama_perplexity_exists"]:
        try:
            res = subprocess.run(
                ["/app/llama-perplexity", "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            out["version_rc"] = int(res.returncode)
            out["version_stdout"] = res.stdout.strip()[:2000]
            out["version_stderr"] = res.stderr.strip()[:2000]
        except Exception as exc:
            out["version_error"] = f"{type(exc).__name__}: {exc}"

    scan_paths: List[Path] = []
    for base in ("/app/llama-perplexity", "/app/llama-server", "/app/llama-cli"):
        p = Path(base)
        if p.exists() and p.is_file():
            scan_paths.append(p)
    app_dir = Path("/app")
    if app_dir.exists():
        for p in sorted(app_dir.glob("libllama.so*")):
            if p.is_file() and not p.is_symlink():
                scan_paths.append(p)

    any_qwen4exp = False
    for p in scan_paths:
        try:
            raw = p.read_bytes()
            has_q4exp = b"qwen4exp" in raw
            has_ple = b"per_layer_token_embd" in raw
            has_q4 = b"qwen4" in raw
            out["binary_markers"][str(p)] = {
                "size_bytes": len(raw),
                "has_qwen4exp": has_q4exp,
                "has_per_layer_token_embd": has_ple,
                "has_qwen4": has_q4,
            }
            if has_q4exp:
                any_qwen4exp = True
        except Exception as exc:
            out["binary_markers"][str(p)] = {"error": str(exc)}
    out["qwen4exp_supported"] = bool(any_qwen4exp)
    return out


def run_c0_cache_pipeline(
    *,
    cache_dir: Path = Path("/results/cache/qwen4_35b"),
    out_summary: Path,
    hf_repo: str = C0_HF_REPO,
    files: Sequence[str] = C0_REQUIRED_FILES,
    model_id: str = MODEL_ID,
    cache_root: Path = Path("/results/cache"),
    bench_dir: Path = Path("/results/cache/benchmarks"),
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Fail-fast probe + `e26_cal_v1.pt` build FIRST, then resumable exact-size 106.4 GB GGUF download."""
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Step 1 (instant, <1s): Probe llama.cpp binary qwen4exp support BEFORE any bulk download
    llama_probe = probe_llama_cpp_qwen4exp()
    print(
        f"[c0_cache] llama.cpp probe: exists={llama_probe['llama_perplexity_exists']} "
        f"| qwen4exp_supported={llama_probe['qwen4exp_supported']} | rc={llama_probe['version_rc']}",
        flush=True,
    )

    # Step 2 (fail-fast, <60s): Build or verify e26_cal_v1.pt BEFORE the 106.4 GB GGUF download loop
    cal_pt = cache_dir / "e26_cal_v1.pt"
    is_valid, val_info = validate_cal_pt(cal_pt, allow_smoke_test=False)
    if is_valid:
        print(f"[c0_cache] SKIP calibration build (already valid): {cal_pt}", flush=True)
        cal_summary = {"action": "skipped_valid", "path": str(cal_pt), "validation": val_info}
    else:
        print(f"[c0_cache] BUILD calibration ({val_info.get('reason')}): {cal_pt}", flush=True)
        cal_meta = build_e26_calibration(
            out_path=cal_pt,
            model_id=model_id,
            cache_root=cache_root,
            bench_dir=bench_dir,
            seed=seed,
        )
        cal_summary = {"action": "built", "path": str(cal_pt), "meta": cal_meta}

    # Step 3 (bulk 106.4 GB download): Resolve remote sizes & download missing GGUF shards resumably
    api = HfApi()
    path_infos = api.get_paths_info(repo_id=hf_repo, paths=list(files), repo_type="model")
    expected_sizes: Dict[str, int] = {}
    for info in path_infos:
        p_str = str(getattr(info, "path", getattr(info, "rfilename", "")))
        sz = getattr(info, "size", None)
        lfs = getattr(info, "lfs", None)
        if (sz is None or int(sz) <= 0) and lfs is not None:
            sz = lfs.get("size") if isinstance(lfs, dict) else getattr(lfs, "size", None)
        if p_str and sz is not None:
            expected_sizes[p_str] = int(sz)

    missing_remote = [f for f in files if f not in expected_sizes or expected_sizes[f] <= 0]
    if missing_remote:
        raise RuntimeError(f"Could not resolve expected remote sizes in {hf_repo} for: {missing_remote}")

    # Step 3: Download the 5 required GGUFs (smallest first -> verifies speed on 389 MB imatrix in <3s!).
    # Stage through local NVMe `/tmp/qwen4_dl` with `HF_HUB_ENABLE_HF_TRANSFER=1` + `HF_HUB_DISABLE_XET=1`
    # to eliminate Modal Volume FUSE random-write stalls, then sequential 64 MB slab copy into `cache_dir`.
    import shutil
    import huggingface_hub as _hf_hub

    try:
        import hf_transfer  # type: ignore  # noqa: F401
        hf_tr_ok = True
    except Exception:
        hf_tr_ok = False
    print(
        f"[c0_cache] Fast-download env: huggingface_hub={_hf_hub.__version__} | "
        f"hf_transfer={hf_tr_ok} | HF_HUB_ENABLE_HF_TRANSFER={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER')} | "
        f"HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}",
        flush=True,
    )

    stale_cache = cache_dir / ".cache"
    if stale_cache.exists():
        print(f"[c0_cache] Cleaning stale FUSE partial cache: {stale_cache}", flush=True)
        shutil.rmtree(stale_cache, ignore_errors=True)

    files_ordered = sorted(files, key=lambda r: expected_sizes[r])
    stage_root = Path("/tmp/qwen4_dl")
    stage_root.mkdir(parents=True, exist_ok=True)

    file_records: List[Dict[str, Any]] = []
    for rel in files_ordered:
        exp_sz = expected_sizes[rel]
        local_p = cache_dir / rel
        t_f = time.time()
        if local_p.exists() and local_p.stat().st_size == exp_sz:
            print(f"[c0_cache] SKIP (exact size {exp_sz:,} B): {rel}", flush=True)
            file_records.append(
                {
                    "file": rel,
                    "path": str(local_p),
                    "expected_bytes": exp_sz,
                    "actual_bytes": exp_sz,
                    "action": "skipped_exact_size",
                    "elapsed_s": round(time.time() - t_f, 2),
                }
            )
            continue

        print(f"[c0_cache] DOWNLOAD ({exp_sz / (1024**3):.3f} GiB -> /tmp NVMe): {hf_repo}/{rel}", flush=True)
        dl_p = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=rel,
                local_dir=str(stage_root),
            )
        )
        t_dl = round(time.time() - t_f, 2)
        act_sz = dl_p.stat().st_size
        if act_sz != exp_sz:
            raise RuntimeError(
                f"Downloaded size mismatch for {rel}: expected {exp_sz:,} B, got {act_sz:,} B"
            )
        dl_mbps = round((act_sz / 1e6) / max(t_dl, 0.01), 1)
        print(f"[c0_cache] NVMe READY ({act_sz:,} B in {t_dl}s, {dl_mbps} MB/s) -> streaming to Volume", flush=True)

        local_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_vol = local_p.with_suffix(local_p.suffix + ".tmp")
        t_cp0 = time.time()
        buf_sz = 64 * 1024 * 1024
        with open(dl_p, "rb") as fin, open(tmp_vol, "wb") as fout:
            while True:
                chunk = fin.read(buf_sz)
                if not chunk:
                    break
                fout.write(chunk)
        os.replace(tmp_vol, local_p)
        try:
            dl_p.unlink()
        except OSError:
            pass
        t_cp = round(time.time() - t_cp0, 2)
        dt_f = round(time.time() - t_f, 2)
        cp_mbps = round((act_sz / 1e6) / max(t_cp, 0.01), 1)
        mbps = round((act_sz / 1e6) / max(dt_f, 0.01), 1)
        print(
            f"[c0_cache] VOLUME READY ({act_sz:,} B | dl={t_dl}s [{dl_mbps} MB/s] | "
            f"vol_copy={t_cp}s [{cp_mbps} MB/s] | tot={dt_f}s): {local_p}",
            flush=True,
        )
        file_records.append(
            {
                "file": rel,
                "path": str(local_p),
                "expected_bytes": exp_sz,
                "actual_bytes": act_sz,
                "action": "downloaded",
                "elapsed_s": dt_f,
                "dl_s": t_dl,
                "vol_copy_s": t_cp,
                "throughput_mb_s": mbps,
            }
        )

    summary = {
        "status": "ok",
        "hf_repo": hf_repo,
        "cache_dir": str(cache_dir),
        "files": file_records,
        "total_cached_bytes": sum(r["actual_bytes"] for r in file_records),
        "calibration": cal_summary,
        "llama_cpp_probe": llama_probe,
        "wall_s": round(time.time() - t0, 2),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    tmp_s = out_summary.with_suffix(out_summary.suffix + ".tmp")
    tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_s, out_summary)
    return summary


# ---------------------------------------------------------------------------
# 8. Offline Smoke Test (`--smoke-test`, 0 Network Calls)
# ---------------------------------------------------------------------------


def run_offline_smoke_test(out_path: Optional[Path] = None, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Run full-shape offline smoke test including planted eval-leak & cal-val-leak trap verification."""
    with tempfile.TemporaryDirectory(prefix="e26_cal_smoke_") as td:
        td_path = Path(td)
        bench_dir = td_path / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)

        # Plant synthetic eval benchmark files covering all 6 benchmark keywords
        trap_phrase = "unique planted benchmark trap sequence alpha beta gamma delta epsilon zeta"
        (bench_dir / "math500_test.json").write_text(
            json.dumps([{"problem": f"Solve {trap_phrase} for x = 42."}]),
            encoding="utf-8",
        )
        (bench_dir / "humaneval_test.json").write_text(
            json.dumps([{"prompt": "def unique_humaneval_trap_fn(alpha, beta, gamma, delta, epsilon): return 0"}]),
            encoding="utf-8",
        )
        (bench_dir / "mmlu_pro_all_test_questions.json").write_text(
            json.dumps(["Which law governs unique_mmlu_pro_trap_question_token_stream_check?"]),
            encoding="utf-8",
        )
        (bench_dir / "gsm8k_test.json").write_text(
            json.dumps([{"question": "Janet has unique gsm8k benchmark leak detector apples on Tuesday."}]),
            encoding="utf-8",
        )
        (bench_dir / "evalplus.jsonl").write_text(
            json.dumps({"prompt": "def evalplus_sentinel_leak_detector_alpha_beta_gamma(n): pass"}) + "\n",
            encoding="utf-8",
        )
        (bench_dir / "ifeval.jsonl").write_text(
            json.dumps({"prompt": "Write exactly three lines mentioning ifeval sentinel detector alpha beta."}) + "\n",
            encoding="utf-8",
        )

        # 1. Verify the 8-gram trap detector catches a deliberate eval collision
        tok = load_qwen4_tokenizer(smoke_test=True)
        eval_ngrams, scanned = index_eval_benchmarks(tok, bench_dir=bench_dir, ngram_n=DEFAULT_NGRAM_N)
        assert len(scanned) == 6 and len(eval_ngrams) > 0
        trap_ids = tok.encode(f"Prefix context before {trap_phrase} and suffix text.")
        assert seq_has_ngram_overlap(trap_ids, eval_ngrams, n=DEFAULT_NGRAM_N), "Trap 8-gram was NOT caught!"

        # 2. Verify cal-vs-val collision detector catches an injected shared 8-gram
        clean_a = torch.arange(100, 100 + 64, dtype=torch.int32).unsqueeze(0)
        leak_b = torch.arange(100, 100 + 64, dtype=torch.int32).unsqueeze(0)
        bad_audit = audit_exact_ngram_zero_leak(clean_a, leak_b, set(), n=DEFAULT_NGRAM_N)
        assert not bad_audit["zero_leak_verified"] and bad_audit["cal_val_8gram_overlaps"] > 0

        # 3. Build full-shape [256, 1024] + [80, 1024] artifact completely offline
        pt_target = out_path if out_path is not None else (td_path / "e26_cal_v1.pt")
        meta = build_e26_calibration(
            out_path=pt_target,
            bench_dir=bench_dir,
            extra_bench_dirs=(),
            n_cal=DEFAULT_N_CAL,
            n_val=DEFAULT_N_VAL,
            seq_len=DEFAULT_SEQ_LEN,
            ngram_n=DEFAULT_NGRAM_N,
            seed=seed,
            smoke_test=True,
        )
        loaded = torch.load(pt_target, map_location="cpu", weights_only=False)
        assert loaded["cal_ids"].shape == (DEFAULT_N_CAL, DEFAULT_SEQ_LEN)
        assert loaded["cal_ids"].dtype == torch.int32
        assert loaded["cal_dom"].shape == (DEFAULT_N_CAL,)
        assert loaded["cal_dom"].dtype == torch.int64
        assert loaded["val_ids"].shape == (DEFAULT_N_VAL, DEFAULT_SEQ_LEN)
        assert loaded["val_ids"].dtype == torch.int32
        assert loaded["val_dom"].shape == (DEFAULT_N_VAL,)
        assert loaded["val_dom"].dtype == torch.int64
        assert loaded["domains"] == DOMAINS
        assert loaded["meta"]["eos_token_id"] == EXPECTED_EOS_TOKEN_ID
        assert loaded["meta"]["zero_leak_audit"]["zero_leak_verified"] is True
        assert loaded["meta"]["zero_leak_audit"]["cal_val_8gram_overlaps"] == 0
        assert loaded["meta"]["zero_leak_audit"]["cal_eval_8gram_overlaps"] == 0
        assert loaded["meta"]["zero_leak_audit"]["val_eval_8gram_overlaps"] == 0
        ok_prod, info_prod = validate_cal_pt(pt_target, allow_smoke_test=False)
        assert not ok_prod and info_prod.get("reason") == "is_smoke_test_artifact"
        ok_smoke, _ = validate_cal_pt(pt_target, allow_smoke_test=True)
        assert ok_smoke

        # 4. Verify fail-closed zero-procedural guards when smoke_test=False
        fail_closed_raised = False
        try:
            _pack_clean_sequences(
                [],
                tok,
                target_n=1,
                seq_len=64,
                forbidden_a=set(),
                forbidden_b=None,
                ngram_n=DEFAULT_NGRAM_N,
                domain="math",
                split_tag="cal",
                rng=random.Random(0),
                allow_procedural_fallback=False,
            )
        except RuntimeError:
            fail_closed_raised = True
        assert fail_closed_raised, "Fail-closed guard failed to raise on empty real docs!"

        tampered_pt = td_path / "e26_cal_tampered.pt"
        tampered_obj = dict(loaded)
        tampered_meta = dict(loaded["meta"])
        tampered_meta["smoke_test"] = False
        tampered_obj["meta"] = tampered_meta
        torch.save(tampered_obj, tampered_pt)
        ok_tamp, info_tamp = validate_cal_pt(tampered_pt, allow_smoke_test=False)
        assert not ok_tamp and str(info_tamp.get("reason", "")).startswith("procedural_docs_used:"), (
            f"Expected procedural_docs_used rejection, got: {ok_tamp}, {info_tamp}"
        )

        return {
            "status": "smoke_test_ok",
            "network_calls": 0,
            "trap_detection_verified": True,
            "fail_closed_zero_procedural_verified": True,
            "cal_ids_shape": list(loaded["cal_ids"].shape),
            "cal_ids_dtype": str(loaded["cal_ids"].dtype),
            "cal_dom_shape": list(loaded["cal_dom"].shape),
            "cal_dom_dtype": str(loaded["cal_dom"].dtype),
            "val_ids_shape": list(loaded["val_ids"].shape),
            "val_ids_dtype": str(loaded["val_ids"].dtype),
            "val_dom_shape": list(loaded["val_dom"].shape),
            "val_dom_dtype": str(loaded["val_dom"].dtype),
            "domains": loaded["domains"],
            "eos_token_id": loaded["meta"]["eos_token_id"],
            "zero_leak_audit": loaded["meta"]["zero_leak_audit"],
            "build_wall_s": meta["build_wall_s"],
        }


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="E26 Zero-Leak 5-Domain Calibration Builder for Qwen/Qwen4-35B-A3B"
    )
    p.add_argument("--out", type=Path, default=Path("/results/cache/qwen4_35b/e26_cal_v1.pt"))
    p.add_argument("--model-id", type=str, default=MODEL_ID)
    p.add_argument("--cache-root", type=Path, default=Path("/results/cache"))
    p.add_argument("--bench-dir", type=Path, default=Path("/results/cache/benchmarks"))
    p.add_argument("--tokenizer-json", type=Path, default=None)
    p.add_argument("--n-cal", type=int, default=DEFAULT_N_CAL)
    p.add_argument("--n-val", type=int, default=DEFAULT_N_VAL)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--ngram-n", type=int, default=DEFAULT_NGRAM_N)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--smoke-test", action="store_true", help="Run offline synthetic smoke test (0 network calls)")
    p.add_argument("--c0-cache", action="store_true", help="Run C0 GGUF caching + calibration + llama.cpp probe")
    p.add_argument("--cache-dir", type=Path, default=Path("/results/cache/qwen4_35b"))
    p.add_argument("--out-summary", type=Path, default=None)
    p.add_argument("--hf-repo", type=str, default=C0_HF_REPO)
    args = p.parse_args(argv)

    if args.smoke_test:
        res = run_offline_smoke_test(seed=args.seed)
        print(json.dumps(res, indent=2), flush=True)
        return

    if args.c0_cache:
        out_s = args.out_summary if args.out_summary is not None else Path(os.environ.get("OUT", ".")) / "c0_cache_summary.json"
        res = run_c0_cache_pipeline(
            cache_dir=args.cache_dir,
            out_summary=out_s,
            hf_repo=args.hf_repo,
            model_id=args.model_id,
            cache_root=args.cache_root,
            bench_dir=args.bench_dir,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    meta = build_e26_calibration(
        out_path=args.out,
        model_id=args.model_id,
        cache_root=args.cache_root,
        bench_dir=args.bench_dir,
        tokenizer_json=args.tokenizer_json,
        n_cal=args.n_cal,
        n_val=args.n_val,
        seq_len=args.seq_len,
        ngram_n=args.ngram_n,
        seed=args.seed,
        smoke_test=False,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    cli_main()
