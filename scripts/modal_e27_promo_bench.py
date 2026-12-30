"""Detached, Server-Bounded Modal Orchestrator for `E27` Dual-Packed Promo Benchmarking & Release Upload.

- Reuses the EXACT byte-for-byte cached `gpu_image` & `cpu_image` from `scripts/modal_crown5.py` (`0s` rebuild!).
- Bundles `src/nagi_quant/crown5_eval.py` for official dataset builders, loop auditing, paired statistics,
  and official EvalPlus / LiveCodeBench v6 / Google IFEval graders.
- Enforces strict server-side bounds (`retries=0`, `max_containers=1`, `single_use_containers=True`,
  `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`, replay guard `/results/<job>`,
  atomic `compute.json` + `status.json` + `vol.commit()`).
- Integrates `ledger.py` additive hardware cost quoting & `--budget-cap` fail-closed pre-flight guard.
- Supports 4 clean CLI stages (`--stage {prep_prompts,dual_gen,cpu_grade,hf_upload}`):
    * `prep_prompts` (CPU `4c/16G`, `work_s=300`, `timeout_s=480`):
      Builds & caches deterministic zero-leak prompt suites (`EvalPlus 542x3` + `LiveCodeBench v6 175x3`
      + `IFEval 541x1`) into `/results/cache/qwen4_35b/e27_promo_prompts/`.
    * `dual_gen` (`H200`, `4c/64G`, `work_s=2400`, `timeout_s=2700`):
      Stages `/tmp/e27_bench_a/` & `/tmp/e27_bench_b/` split-shard symlinks (`0` mutation of `/results/`),
      spawns TWO isolated `/app/llama-server` processes concurrently on `1x H200` (ports `8081` & `8082`),
      and drives identical paired `(task_id, seed)` streams concurrently with `flush_every=8`, 3-channel
      loop detection, `--deadline-ts` graceful checkpointing, and `--resume-job` support.
    * `cpu_grade` (CPU `8c/32G`, `work_s=900`, `timeout_s=1200`):
      Runs official `evalplus`, `LiveCodeBench`, and Google `IFEval` graders across all completed model
      `.jsonl` outputs, computing strict paired `(task_id, seed)` accuracy, `avg@3`, `pass@3`, exact
      McNemar p-values, token counts, and `0-loop` rates -> `/results/<job>/e27_promo_grade_summary.json`.
    * `hf_upload` (CPU `4c/16G`, `work_s=900`, `timeout_s=1200`):
      Streams finalized Shard-1 GGUFs + shared `10.73 GiB` `Shard-2` PLE + `mmproj-BF16.gguf` + Model Card
      `README.md` + figures directly from Modal Volume to Hugging Face Hub using `HF_TOKEN` secret/env.
- Supports local `--dry-run` (`$0.00` cloud spend, zero Modal auth / HF token / network calls required).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "nagi-e27-promo-bench"
VOLUME_NAME = "unilut3-results"

CACHE_DIR_DEFAULT = "/results/cache/qwen4_35b"
PROMPTS_DIR_DEFAULT = "/results/cache/qwen4_35b/e27_promo_prompts"
SHARED_Q4_PLE_RELPATH = "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SHARED_Q4_PLE_BYTES = 11_520_258_240
SHARED_Q8_PLE_RELPATH = "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
MMPROJ_BF16_RELPATH = "mmproj-BF16.gguf"
MMPROJ_BF16_BYTES = 902_822_144

VALID_STAGES = ("prep_prompts", "dual_gen", "cpu_grade", "hf_upload")
VALID_SUITES = ("evalplus", "livecodebench", "ifeval")
VALID_REASONING_EFFORTS = ("off", "low", "high", "xhigh")
VALID_LCB_RELEASES = ("v6", "v5")
VALID_SHARED_PLE_MODES = ("per_tier", "single")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

TIER_OUTPUT_FILENAMES: Dict[str, str] = {
    "iq2_xxs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "Qwen4-35B-A3B-Nagi-E27-IQ2_S-00001-of-00002.gguf",
    "q2_k_xl": "Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf",
    "iq4_xs": "Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf",
}

TIER_HF_SUBDIRS: Dict[str, str] = {
    "iq2_xxs": "Nagi-E27-IQ2_XXS",
    "iq2_xs": "Nagi-E27-IQ2_XS",
    "iq2_s": "Nagi-E27-IQ2_S",
    "q2_k_xl": "Nagi-E27-Q2_K_XL",
    "iq4_xs": "Nagi-E27-IQ4_XS",
}

DEFAULT_RELEASE_TIERS = ("iq2_xxs", "q2_k_xl", "iq4_xs")

BUNDLE_ITEMS: List[str] = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/crown5_eval.py",
]

# Server-side container bounds per stage (zero-idle, single-use, retries=0, max_containers=1)
STAGE_BOUNDS: Dict[str, Dict[str, Any]] = {
    "prep_prompts": {
        "gpu": None,
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 16384,
        "memory_gib": 16,
        "work_s": 300,
        "deadline_offset_s": 260,
        "timeout_s": 480,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "dual_gen": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 840,
        "deadline_offset_s": 780,
        "timeout_s": 1080,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "cpu_grade": {
        "gpu": None,
        "cpu": 8.0,
        "cpu_burst": 8.0,
        "memory_mb": 32768,
        "memory_gib": 32,
        "work_s": 1500,
        "deadline_offset_s": 1440,
        "timeout_s": 1800,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "hf_upload": {
        "gpu": None,
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 16384,
        "memory_gib": 16,
        "work_s": 1200,
        "deadline_offset_s": 1740,
        "timeout_s": 1800,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
}

# Verified additive Modal billing rates (`modal billing rates --json`, matches ledger.py FALLBACK_RATES)
FALLBACK_MODAL_RATES: Dict[str, float] = {
    "cpu_hour_cost": 0.04730,
    "mem_gib_hour_cost": 0.00800,
    "gpu_hour_cost_h200": 4.99000,
}


# ---------------------------------------------------------------------------
# Ledger Quoting, Fail-Closed Budget Guard & Input Validation
# ---------------------------------------------------------------------------

def _resolve_ledger_script() -> Optional[Path]:
    candidates = [
        os.environ.get("MODAL_LEDGER_SCRIPT", ""),
        str(REPO_ROOT / "scripts" / "ledger.py"),
        str(Path.home() / ".gemini" / "config" / "skills" / "modal" / "scripts" / "ledger.py"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def compute_additive_modal_quote(
    stage: str,
    *,
    offline_rates: bool = True,
    safety_factor: float = 1.10,
) -> Dict[str, Any]:
    """Exact `ledger.py` additive Modal cost quote (`GPU + CPU + RAM`, `(timeout + startup + 152s) * 1.10`)."""
    bounds = STAGE_BOUNDS[stage]
    ledger_py = _resolve_ledger_script()

    if ledger_py is not None and offline_rates:
        cmd = [
            sys.executable,
            str(ledger_py),
            "quote",
            "--offline",
            "--gpu",
            str(bounds["gpu"] or "none"),
            "--cpu",
            str(bounds["cpu"]),
            "--cpu-burst",
            str(bounds["cpu_burst"]),
            "--memory-gib",
            str(bounds["memory_gib"]),
            "--work-s",
            str(bounds["work_s"]),
            "--timeout-s",
            str(bounds["timeout_s"]),
            "--startup-s",
            "90",
            "--safety-factor",
            str(safety_factor),
        ]
        out = subprocess.check_output(cmd, text=True, timeout=15)
        q = json.loads(out)
        q["ledger_script"] = str(ledger_py)
        return q

    gpu_hr = FALLBACK_MODAL_RATES["gpu_hour_cost_h200"] if bounds["gpu"] == "H200" else 0.0
    eff_cpu = max(float(bounds["cpu"]), float(bounds["cpu_burst"]))
    eff_mem = float(bounds["memory_gib"])
    cpu_hr = eff_cpu * FALLBACK_MODAL_RATES["cpu_hour_cost"]
    mem_hr = eff_mem * FALLBACK_MODAL_RATES["mem_gib_hour_cost"]
    total_hr = gpu_hr + cpu_hr + mem_hr
    rate_s = total_hr / 3600.0
    startup_s = 90.0
    overhead_s = 152.0
    worst_s = float(bounds["timeout_s"]) + startup_s + overhead_s
    reserve_usd = math.ceil((worst_s * rate_s * float(safety_factor)) * 100.0) / 100.0
    expected_usd = round((float(bounds["work_s"]) + startup_s) * rate_s, 4)
    return {
        "rate_source": "fallback-2026-12-23",
        "ledger_script": str(ledger_py) if ledger_py else None,
        "gpu": bounds["gpu"] or "none",
        "cpu_billable": eff_cpu,
        "memory_gib": eff_mem,
        "total_hour_usd": round(total_hr, 5),
        "work_s": float(bounds["work_s"]),
        "timeout_s": float(bounds["timeout_s"]),
        "worst_case_s": worst_s,
        "expected_usd": expected_usd,
        "reserve_usd": reserve_usd,
    }


def validate_budget_and_ledger(
    *,
    stage: str,
    job: str,
    budget_cap: Optional[float],
    ledger_path: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    """Fail-closed `$0.00` budget cap & `ledger.py` reservation guard."""
    quote = compute_additive_modal_quote(stage, offline_rates=dry_run)
    reserve_usd = float(quote["reserve_usd"])
    ledger_py = _resolve_ledger_script()
    bounds = STAGE_BOUNDS[stage]

    reserve_cmd = (
        f"python3 {str(ledger_py) if ledger_py else 'scripts/ledger.py'} reserve "
        f"--ledger {ledger_path or 'runs/ledger_e27_promo.json'} --job {job} "
        f"--gpu {bounds['gpu'] or 'none'} --cpu {bounds['cpu']} --cpu-burst {bounds['cpu_burst']} "
        f"--memory-gib {bounds['memory_gib']} --work-s {bounds['work_s']} --timeout-s {bounds['timeout_s']}"
    )

    if budget_cap is not None:
        if float(budget_cap) <= 0.0:
            raise ValueError(f"--budget-cap must be > 0, got {budget_cap}")
        if reserve_usd > float(budget_cap) + 1e-9:
            raise ValueError(
                f"Budget guard REFUSED at $0.00: stage={stage!r} worst-case reservation "
                f"${reserve_usd:.2f} exceeds --budget-cap ${float(budget_cap):.2f}"
            )

    ledger_verified = False
    if not dry_run:
        if budget_cap is None:
            raise ValueError(
                "Live cloud dispatch REFUSED at $0.00: explicit --budget-cap <usd> is mandatory"
            )
        if not ledger_path:
            raise ValueError(
                f"Live cloud dispatch REFUSED at $0.00: --ledger <path> is mandatory (run `{reserve_cmd}` first)"
            )
        lp = Path(ledger_path)
        if not lp.is_file():
            raise FileNotFoundError(f"Ledger file not found: {lp}")
        lstate = json.loads(lp.read_text(encoding="utf-8"))
        if lstate.get("closed"):
            raise ValueError(f"Ledger {lp} is closed")
        jrec = (lstate.get("jobs") or {}).get(job)
        if not jrec or jrec.get("status") != "reserved":
            raise ValueError(
                f"Job {job!r} is not in 'reserved' status in {lp} (run `{reserve_cmd}` before launching)"
            )
        if float(jrec.get("reserved_usd", 0.0)) + 1e-9 < reserve_usd:
            raise ValueError(
                f"Ledger under-reserved for {job!r}: reserved ${float(jrec.get('reserved_usd', 0.0)):.2f} < ${reserve_usd:.2f}"
            )
        ledger_verified = True

    return {
        "quote": quote,
        "budget_cap_usd": float(budget_cap) if budget_cap is not None else None,
        "within_budget_cap": True if budget_cap is None else (reserve_usd <= float(budget_cap) + 1e-9),
        "ledger_path": ledger_path,
        "ledger_reservation_verified": ledger_verified,
        "recommended_reserve_cmd": reserve_cmd,
    }


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            p = repo_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing required bundle item: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def _validate_job_id(val: str, flag_name: str = "--job") -> None:
    if not _JOB_ID_RE.match(val):
        raise ValueError(f"Invalid {flag_name} {val!r}: must match {_JOB_ID_RE.pattern}")


def _validate_label(val: str, flag_name: str) -> None:
    if not _LABEL_RE.match(val):
        raise ValueError(f"Invalid {flag_name} {val!r}: must match {_LABEL_RE.pattern}")


def _parse_suites(suites_csv: str) -> List[str]:
    out = [s.strip().lower() for s in suites_csv.split(",") if s.strip()]
    if not out:
        raise ValueError("--suites must contain at least one suite")
    for s in out:
        if s not in VALID_SUITES:
            raise ValueError(f"Unknown suite {s!r}; expected subset of {VALID_SUITES}")
    return list(dict.fromkeys(out))


def _parse_tiers(tiers_csv: str) -> List[str]:
    out = [t.strip().lower() for t in tiers_csv.split(",") if t.strip()]
    if not out:
        raise ValueError("--tiers must contain at least one tier")
    for t in out:
        if t not in TIER_OUTPUT_FILENAMES:
            raise ValueError(f"Unknown tier {t!r}; expected subset of {tuple(TIER_OUTPUT_FILENAMES)}")
    return list(dict.fromkeys(out))


def _chat_template_kwargs(reasoning_effort: str) -> Dict[str, Any]:
    """Build Qwen4-compatible `--chat-template-kwargs` without conflicting thinking flags."""
    eff = str(reasoning_effort).strip().lower()
    if eff not in VALID_REASONING_EFFORTS:
        raise ValueError(f"Invalid --reasoning-effort {reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}")
    if eff == "off":
        return {"enable_thinking": False}
    return {"reasoning_effort": eff}


def _suite_gen_config(
    suite: str,
    *,
    evalplus_n: int = 3,
    lcb_n: int = 3,
    ifeval_n: int = 1,
    reasoning_effort: str = "low",
    top_k: int = 20,
    max_tokens_evalplus: int = 0,
    max_tokens_lcb: int = 0,
    max_tokens_ifeval: int = 0,
    canary: bool = False,
) -> Dict[str, Any]:
    """Deterministic paired sampling & Qwen4-safe max_tokens per suite (`temp=0.0` for n=1; `0.6/0.95` for n=3)."""
    is_off = str(reasoning_effort).strip().lower() == "off"
    if suite == "evalplus":
        n_samp = 1 if canary else int(evalplus_n)
        max_tok = int(max_tokens_evalplus) if int(max_tokens_evalplus) > 0 else (2048 if is_off else 4096)
    elif suite == "livecodebench":
        n_samp = 1 if canary else int(lcb_n)
        max_tok = int(max_tokens_lcb) if int(max_tokens_lcb) > 0 else (4096 if is_off else 8192)
    elif suite == "ifeval":
        n_samp = 1 if canary else int(ifeval_n)
        max_tok = int(max_tokens_ifeval) if int(max_tokens_ifeval) > 0 else (2048 if is_off else 4096)
    else:
        raise ValueError(f"Unknown suite: {suite!r}")

    if n_samp <= 1:
        temp, top_p, eff_top_k = 0.0, 1.0, 1
    else:
        temp, top_p, eff_top_k = 0.6, 0.95, int(top_k)

    return {
        "suite": suite,
        "n_samples": max(1, n_samp),
        "temperature": temp,
        "top_p": top_p,
        "top_k": eff_top_k,
        "max_tokens": max_tok,
    }


def _resolve_server_ctx_size(parallel: int, slot_ctx: int, ctx_size_override: int = 0) -> Dict[str, Any]:
    """Compute safe `llama-server -c` budget for `-np <parallel>`.

    Note: Upstream `llama-server` treats `-c` as the TOTAL KV pool divided across `-np` parallel slots
    (static partitioning) or shared across active slots (`--kv-unified`). Passing `-c 32768` with `-np 48`
    leaves only `682` tokens/slot and truncates/fails on coding/IFEval prompts. Setting
    `ctx_size = slot_ctx * parallel` (`8192 * 48 = 393,216` or `10240 * 48 = 491,520`) guarantees full
    per-slot context while consuming only `~4.0–5.0 GiB` VRAM per server on Qwen4-35B-A3B (`10` QSA layers,
    `2` KV heads, `256` head_dim, `Q8_0` K/V). An explicit `--ctx-size` override is respected if provided.
    """
    par = max(1, int(parallel))
    if int(ctx_size_override) > 0:
        total_ctx = int(ctx_size_override)
        eff_per_slot = total_ctx // par
        mode = "explicit_total_ctx_override"
    else:
        eff_per_slot = max(2048, int(slot_ctx))
        total_ctx = eff_per_slot * par
        mode = "slot_ctx_x_parallel"
    # Qwen4-35B-A3B: 10 QSA layers x 2 (K+V) x 2 heads x 256 dim x 1.0625 B (Q8_0) = 10,880 B/token
    kv_gib_per_server = round((total_ctx * 10 * 2 * 2 * 256 * 1.0625) / (1024.0 ** 3), 2)
    # 30 DeltaNet layers x 32 heads x 128 x 128 x 4 B (FP32 state) = 60 MiB/slot
    ssm_gib_per_server = round((par * 30 * 32 * 128 * 128 * 4) / (1024.0 ** 3), 2)
    return {
        "parallel": par,
        "total_ctx": total_ctx,
        "effective_ctx_per_slot": eff_per_slot,
        "ctx_sizing_mode": mode,
        "est_kv_q8_gib_per_server": kv_gib_per_server,
        "est_deltanet_ssm_gib_per_server": ssm_gib_per_server,
        "est_both_servers_kv_plus_ssm_gib": round(2.0 * (kv_gib_per_server + ssm_gib_per_server), 2),
        "warn_low_per_slot_ctx": eff_per_slot < 4096,
    }


def _strip_think_tags(text: str) -> str:
    """Strip inline `<think>...</think>` blocks and orphaned `</think>` prefixes (Qwen4 Jinja appends `<think>`)."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = cleaned[cleaned.lower().rfind("</think>") + len("</think>") :]
    # Handle truncated unclosed `<think>` prefix if finish_reason == "length"
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _stage_split_shard_dir(
    stage_dir: Path,
    shard1: Path,
    shard2: Optional[Path],
) -> Tuple[Path, List[Path]]:
    """Create isolated split-shard symlinks under `/tmp/e27_bench_{a,b}` with `0` mutation of `/results/`."""
    if not shard1.exists():
        raise FileNotFoundError(f"Shard-1 GGUF not found: {shard1}")
    if shard2 is not None and not shard2.exists():
        raise FileNotFoundError(f"Shard-2 PLE GGUF not found: {shard2}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    created: List[Path] = []
    s1_abs = os.path.abspath(str(shard1))
    m = re.match(r"^(.*)-00001-of-00002\.gguf$", shard1.name)
    if m and shard2 is not None:
        stem = m.group(1)
        staged_s1 = stage_dir / f"{stem}-00001-of-00002.gguf"
        staged_s2 = stage_dir / f"{stem}-00002-of-00002.gguf"
        os.symlink(s1_abs, str(staged_s1))
        os.symlink(os.path.abspath(str(shard2)), str(staged_s2))
        created.extend([staged_s1, staged_s2])
    else:
        staged_s1 = stage_dir / shard1.name
        os.symlink(s1_abs, str(staged_s1))
        created.append(staged_s1)
    return staged_s1, created


def _cleanup_stage_dir(stage_dir: Path, created: Sequence[Path]) -> None:
    for p in created:
        try:
            if p.is_symlink() or p.exists():
                os.unlink(p)
        except OSError:
            pass
    try:
        shutil.rmtree(stage_dir, ignore_errors=True)
    except OSError:
        pass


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_hf_upload_plan(
    *,
    repo_id: str,
    compile_job: str,
    tiers: Sequence[str],
    cache_dir: str,
    shared_ple_mode: str = "per_tier",
    include_mmproj: bool = True,
    readme_file: str = "",
    figures_dir: str = "",
    extra_ggufs: str = "",
) -> Dict[str, Any]:
    """Build deterministic Volume -> Hugging Face Hub streaming plan (used by both `--dry-run` and live upload)."""
    if shared_ple_mode not in VALID_SHARED_PLE_MODES:
        raise ValueError(f"Invalid --shared-ple-mode {shared_ple_mode!r}; expected one of {VALID_SHARED_PLE_MODES}")

    gguf_pairs: List[Dict[str, str]] = []
    ple_vol = f"{cache_dir}/{SHARED_Q4_PLE_RELPATH}"
    if compile_job:
        _validate_job_id(compile_job, "--compile-job")
        for t in tiers:
            fname = TIER_OUTPUT_FILENAMES[t]
            s1_vol = f"/results/{compile_job}/ggufs/{fname}"
            if shared_ple_mode == "per_tier":
                sub = TIER_HF_SUBDIRS[t]
                s1_repo = f"{sub}/{fname}"
                s2_fname = fname.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
                s2_repo = f"{sub}/{s2_fname}"
                gguf_pairs.append({"kind": "shard1", "tier": t, "vol_path": s1_vol, "path_in_repo": s1_repo})
                gguf_pairs.append({"kind": "shard2_ple_shared", "tier": t, "vol_path": ple_vol, "path_in_repo": s2_repo})
            else:
                gguf_pairs.append({"kind": "shard1", "tier": t, "vol_path": s1_vol, "path_in_repo": fname})
        if shared_ple_mode == "single":
            gguf_pairs.append({
                "kind": "shard2_ple_shared",
                "tier": "shared",
                "vol_path": ple_vol,
                "path_in_repo": "Qwen4-35B-A3B-Nagi-E27-PLE-00002-of-00002.gguf",
            })

    if include_mmproj:
        gguf_pairs.append({
            "kind": "mmproj",
            "tier": "shared",
            "vol_path": f"{cache_dir}/{MMPROJ_BF16_RELPATH}",
            "path_in_repo": MMPROJ_BF16_RELPATH,
        })

    if extra_ggufs:
        for item in extra_ggufs.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid --extra-ggufs entry {item!r}: expected vol_path=path_in_repo")
            vp, rp = item.split("=", 1)
            gguf_pairs.append({"kind": "extra", "tier": "extra", "vol_path": vp.strip(), "path_in_repo": rp.strip()})

    figures: List[str] = []
    if figures_dir:
        fdir = Path(figures_dir)
        if fdir.is_dir():
            for ext in ("*.png", "*.svg", "*.webp", "*.jpg"):
                for p in sorted(fdir.glob(ext)):
                    figures.append(f"assets/{p.name}")

    return {
        "repo_id": repo_id,
        "compile_job": compile_job or None,
        "tiers": list(tiers),
        "shared_ple_mode": shared_ple_mode,
        "include_mmproj": bool(include_mmproj),
        "gguf_uploads": gguf_pairs,
        "readme_file": readme_file or None,
        "readme_exists_locally": bool(readme_file and Path(readme_file).is_file()),
        "figures_dir": figures_dir or None,
        "figure_assets": figures,
        "hf_token_present_in_env": bool(os.environ.get("HF_TOKEN", "").strip()),
    }


def _dry_run_report(
    *,
    stage: str,
    job: str,
    budget_cap: Optional[float] = None,
    ledger_path: Optional[str] = None,
    cache_dir: str = CACHE_DIR_DEFAULT,
    prompts_dir: str = PROMPTS_DIR_DEFAULT,
    lcb_release: str = "v6",
    pair_name: str = "iq2_xxs_vs_unsloth",
    model_a_label: str = "nagi_e27_iq2_xxs",
    model_a_shard1: str = "/results/e27_compile40_multi_v1/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    model_a_shard2: str = f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}",
    model_b_label: str = "unsloth_ud_iq2_xxs",
    model_b_shard1: str = f"{CACHE_DIR_DEFAULT}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    model_b_shard2: str = f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}",
    suites: str = "evalplus,livecodebench,ifeval",
    evalplus_n: int = 3,
    lcb_n: int = 3,
    ifeval_n: int = 1,
    reasoning_effort: str = "low",
    parallel: int = 48,
    slot_ctx: int = 12288,
    ctx_size: int = 0,
    top_k: int = 20,
    resume_job: str = "",
    seed: int = 202627,
    canary: bool = False,
    gen_jobs: str = "e27_dual_iq2xxs_v1",
    pairs: str = "",
    workers: int = 8,
    repo_id: str = "nagisanzenin/Qwen4-35B-A3B-Nagi-E27-GGUF",
    compile_job: str = "e27_compile40_multi_v1",
    tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
    shared_ple_mode: str = "per_tier",
    include_mmproj: bool = True,
    readme_file: str = "",
    figures_dir: str = "",
    extra_ggufs: str = "",
) -> Dict[str, Any]:
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid --stage {stage!r}; expected one of {VALID_STAGES}")
    _validate_job_id(job, "--job")
    if lcb_release not in VALID_LCB_RELEASES:
        raise ValueError(f"Invalid --lcb-release {lcb_release!r}; expected one of {VALID_LCB_RELEASES}")
    if resume_job:
        for rj in resume_job.split(","):
            rj = rj.strip()
            if rj:
                _validate_job_id(rj, "--resume-job")
                if rj == job:
                    raise ValueError("--resume-job must differ from --job")

    budget_info = validate_budget_and_ledger(
        stage=stage, job=job, budget_cap=budget_cap, ledger_path=ledger_path, dry_run=True
    )
    missing_items = [rel for rel in BUNDLE_ITEMS if not (REPO_ROOT / rel).exists()]
    bundle_bytes = len(_build_bundle(REPO_ROOT)) if not missing_items else None

    bounds = dict(STAGE_BOUNDS[stage])
    bounds["replay_guard_path"] = f"/results/{job}"

    stage_plan: Dict[str, Any]
    if stage == "prep_prompts":
        stage_plan = {
            "prompts_dir": prompts_dir,
            "lcb_release": lcb_release,
            "suites": {
                "evalplus": {"items": 542, "humaneval_plus": 164, "mbpp_plus": 378, "n_samples_target": 3, "generations_per_model": 1626},
                "livecodebench": {"release": lcb_release, "items_expected": 175 if lcb_release == "v6" else 279, "n_samples_target": 3, "generations_per_model": 525 if lcb_release == "v6" else 837},
                "ifeval": {"items": 541, "n_samples_target": 1, "generations_per_model": 541},
            },
            "total_generations_per_model": 2692 if lcb_release == "v6" else 3004,
            "reuses_crown5_eval_builders": True,
            "output_summary": f"/results/{job}/prep_prompts_summary.json",
        }
    elif stage == "dual_gen":
        _validate_label(pair_name, "--pair-name")
        _validate_label(model_a_label, "--model-a-label")
        _validate_label(model_b_label, "--model-b-label")
        if model_a_label == model_b_label:
            raise ValueError("--model-a-label and --model-b-label must be distinct")
        suite_list = _parse_suites(suites)
        tpl_kw = _chat_template_kwargs(reasoning_effort)
        ctx_info = _resolve_server_ctx_size(parallel=parallel, slot_ctx=slot_ctx, ctx_size_override=ctx_size)
        suite_cfgs = {
            s: _suite_gen_config(
                s,
                evalplus_n=evalplus_n,
                lcb_n=lcb_n,
                ifeval_n=ifeval_n,
                reasoning_effort=reasoning_effort,
                top_k=top_k,
                canary=canary,
            )
            for s in suite_list
        }
        stage_plan = {
            "pair_name": pair_name,
            "prompts_dir": prompts_dir,
            "resume_job": resume_job or None,
            "canary": bool(canary),
            "seed_base": int(seed),
            "flush_every": 8,
            "three_channel_loop_audit": True,
            "chat_template_kwargs": tpl_kw,
            "kv_and_memory_budget": {
                **ctx_info,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "flash_attn": "on",
                "est_peak_vram_gib_worst_pair": round(60.52 + ctx_info["est_both_servers_kv_plus_ssm_gib"] + 7.0, 2),
                "h200_vram_gib": 141.0,
            },
            "servers": [
                {
                    "slot": "A",
                    "port": 8081,
                    "label": model_a_label,
                    "shard1": model_a_shard1,
                    "shard2": model_a_shard2,
                    "stage_dir": "/tmp/e27_bench_a",
                    "out_dir": f"/results/{job}/{model_a_label}",
                },
                {
                    "slot": "B",
                    "port": 8082,
                    "label": model_b_label,
                    "shard1": model_b_shard1,
                    "shard2": model_b_shard2,
                    "stage_dir": "/tmp/e27_bench_b",
                    "out_dir": f"/results/{job}/{model_b_label}",
                },
            ],
            "suite_sampling_configs": suite_cfgs,
            "output_summary": f"/results/{job}/dual_gen_summary.json",
        }
    elif stage == "cpu_grade":
        gjobs = [g.strip() for g in gen_jobs.split(",") if g.strip()]
        if not gjobs:
            raise ValueError("--gen-jobs must be non-empty for --stage cpu_grade")
        stage_plan = {
            "prompts_dir": prompts_dir,
            "gen_jobs": [g if g.startswith("/") else f"/results/{g}" for g in gjobs],
            "explicit_pairs": [p.strip() for p in pairs.split(",") if p.strip()] if pairs else "auto_from_dual_gen_summaries",
            "workers": int(workers),
            "graders": ["evalplus (HumanEval+ & MBPP+)", "LiveCodeBench v6 isolated subprocess", "Google IFEval (/opt/ifeval)"],
            "metrics": ["strict paired (task_id, seed)", "avg@3", "pass@3", "exact two-sided McNemar p", "paired bootstrap 95% CI", "token counts", "0-loop rate"],
            "output_summary": f"/results/{job}/e27_promo_grade_summary.json",
        }
    else:
        tier_list = _parse_tiers(tiers)
        stage_plan = {
            **_build_hf_upload_plan(
                repo_id=repo_id,
                compile_job=compile_job,
                tiers=tier_list,
                cache_dir=cache_dir,
                shared_ple_mode=shared_ple_mode,
                include_mmproj=include_mmproj,
                readme_file=readme_file,
                figures_dir=figures_dir,
                extra_ggufs=extra_ggufs,
            ),
            "output_summary": f"/results/{job}/hf_upload_summary.json",
        }

    return {
        "status": "dry_run_ok" if not missing_items else "dry_run_missing_bundle_items",
        "modal_app": APP_NAME,
        "modal_volume": VOLUME_NAME,
        "stage": stage,
        "job": job,
        "image_cache_match": "exact_modal_crown5_gpu_and_cpu_image_0s_rebuild",
        "bundle_valid": len(missing_items) == 0,
        "missing_bundle_items": missing_items,
        "bundle_files": list(BUNDLE_ITEMS),
        "bundle_gz_bytes": bundle_bytes,
        "budget_guard": budget_info,
        "server_bounds": bounds,
        "stage_plan": stage_plan,
    }


# ---------------------------------------------------------------------------
# Container Workers (Executed inside Modal Containers Only)
# ---------------------------------------------------------------------------

def _extract_bundle(bundle_b64: str) -> Path:
    root = Path("/root/proj")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(root)
    src_p = str(root / "src")
    if src_p not in sys.path:
        sys.path.insert(0, src_p)
    return root


def _impl_prep_prompts(
    *,
    out_dir: Path,
    prompts_dir: Path,
    lcb_release: str = "v6",
    seed: int = 202627,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    from datasets import load_dataset
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from huggingface_hub import hf_hub_download
    from nagi_quant import crown5_eval as c5

    t0 = time.time()
    prompts_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = prompts_dir / "manifest.json"
    ep_path = prompts_dir / "evalplus.jsonl"
    lcb_path = prompts_dir / "livecodebench.jsonl"
    if_path = prompts_dir / "ifeval.jsonl"

    # Idempotent cache check
    if not force_rebuild and manifest_p.exists() and ep_path.exists() and lcb_path.exists() and if_path.exists():
        try:
            old_m = json.loads(manifest_p.read_text(encoding="utf-8"))
            old_sha = old_m.get("sha256") or {}
            if (
                old_m.get("lcb_release") == lcb_release
                and old_sha.get("evalplus.jsonl") == c5.sha256_file(ep_path)
                and old_sha.get("livecodebench.jsonl") == c5.sha256_file(lcb_path)
                and old_sha.get("ifeval.jsonl") == c5.sha256_file(if_path)
            ):
                summary = {
                    "status": "ok",
                    "action": "reused_verified_cache",
                    "prompts_dir": str(prompts_dir),
                    "manifest": old_m,
                    "wall_s": round(time.time() - t0, 2),
                }
                _write_json_atomic(out_dir / "prep_prompts_summary.json", summary)
                return summary
        except Exception:
            pass

    # 1. EvalPlus (HumanEval+ 164 + MBPP+ 378 = 542) — exact crown5_eval.py prompt format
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
    ep_tmp = ep_path.with_suffix(".jsonl.tmp")
    with ep_tmp.open("w", encoding="utf-8") as f:
        for r in ep_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(ep_tmp, ep_path)

    # 2. Google IFEval (541 prompts verbatim) — exact crown5_eval.py format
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
    if_tmp = if_path.with_suffix(".jsonl.tmp")
    with if_tmp.open("w", encoding="utf-8") as f:
        for r in if_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(if_tmp, if_path)

    # 3. LiveCodeBench v6 (test6.jsonl: 2025-02-01..2025-05-01, 175 problems) or v5 fallback
    if lcb_release == "v6":
        lcb_files = ["test6.jsonl"]
        date_lo, date_hi = "2025-02-01", "2025-06-01"
    else:
        lcb_files = ["test4.jsonl", "test5.jsonl", "test6.jsonl"]
        date_lo, date_hi = "2024-08-01", "2025-02-01"

    seen_qids = set()
    lcb_rows: List[Dict[str, Any]] = []
    for fname in lcb_files:
        fp = Path(hf_hub_download("livecodebench/code_generation_lite", filename=fname, repo_type="dataset"))
        for row in _iter_jsonl(fp):
            qid = str(row.get("question_id") or "")
            if not qid or qid in seen_qids:
                continue
            cdate = str(row.get("contest_date") or "")[:10]
            if lcb_release == "v5" and not (date_lo <= cdate <= date_hi):
                continue
            if lcb_release == "v6" and cdate and cdate < date_lo:
                continue
            pub_tests = c5.decode_lcb_tests(row.get("public_test_cases"))
            priv_tests = c5.decode_lcb_tests(row.get("private_test_cases"))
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
                "prompt": c5.build_lcb_prompt(row),
                "n_public_tests": len(pub_tests),
                "n_private_tests": len(priv_tests),
                "tests": all_tests,
            })
    lcb_rows.sort(key=lambda x: (x["contest_date"], x["task_id"]))
    lcb_tmp = lcb_path.with_suffix(".jsonl.tmp")
    with lcb_tmp.open("w", encoding="utf-8") as f:
        for r in lcb_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(lcb_tmp, lcb_path)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(seed),
        "lcb_release": lcb_release,
        "counts": {
            "evalplus": len(ep_rows),
            "evalplus_humaneval": len(he_plus),
            "evalplus_mbpp": len(mbpp_plus),
            "livecodebench": len(lcb_rows),
            "ifeval": len(if_rows),
        },
        "target_generations_per_model": len(ep_rows) * 3 + len(lcb_rows) * 3 + len(if_rows),
        "sha256": {
            "evalplus.jsonl": c5.sha256_file(ep_path),
            "livecodebench.jsonl": c5.sha256_file(lcb_path),
            "ifeval.jsonl": c5.sha256_file(if_path),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(manifest_p, manifest)
    summary = {
        "status": "ok",
        "action": "built",
        "prompts_dir": str(prompts_dir),
        "manifest": manifest,
        "wall_s": manifest["elapsed_s"],
    }
    _write_json_atomic(out_dir / "prep_prompts_summary.json", summary)
    print(f"[prep_prompts] DONE: {manifest['counts']} in {manifest['elapsed_s']}s", flush=True)
    return summary


def _start_dual_llama_server(
    *,
    staged_shard1: Path,
    port: int,
    parallel: int,
    total_ctx: int,
    template_kwargs: Dict[str, Any],
    log_path: Path,
    threads_http: int = 16,
) -> subprocess.Popen:
    srv_bin = shutil.which("llama-server") or "/app/llama-server"
    if not Path(srv_bin).exists():
        raise FileNotFoundError(f"llama-server binary not found at {srv_bin}")
    cmd = [
        str(srv_bin),
        "-m", str(staged_shard1),
        "-ngl", "99",
        "-fa", "on",
        "--jinja",
        "--chat-template-kwargs", json.dumps(template_kwargs),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "-np", str(int(parallel)),
        "-c", str(int(total_ctx)),
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--threads-http", str(int(threads_http)),
        "-b", "4096",
        "-ub", "2048",
    ]
    print(f"[dual_gen:port={port}] + {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    proc._log_file = log_f  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


def _wait_server_healthy(proc: subprocess.Popen, port: int, timeout_s: float = 300.0) -> float:
    t0 = time.time()
    log_path: Path = getattr(proc, "_log_path")
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            lf: Optional[BinaryIO] = getattr(proc, "_log_file", None)
            if lf is not None:
                try:
                    lf.flush()
                except Exception:
                    pass
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server on port {port} exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if int(r.status) == 200:
                    dt = round(time.time() - t0, 2)
                    print(f"[dual_gen:port={port}] Healthy in {dt}s", flush=True)
                    return dt
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server on port {port} did not become healthy within {timeout_s}s")


def _stop_server_clean(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        except OSError:
            pass
    lf: Optional[BinaryIO] = getattr(proc, "_log_file", None)
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass


def _chat_one_qwen4(
    *,
    port: int,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    req_timeout: float,
    detect_loop_fn: Any,
    has_leak_fn: Any,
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
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=max(30.0, min(360.0, float(req_timeout))))
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if int(resp.status) != 200:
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
    looped, loop_kind = detect_loop_fn(content + "\n" + reasoning)
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "loop": bool(looped),
        "loop_kind": str(loop_kind),
        "harmony_leak": bool(has_leak_fn(content)),
    }


def _drive_one_model_suites(
    *,
    model_label: str,
    port: int,
    out_model_dir: Path,
    prior_model_dirs: Sequence[Path],
    suite_items_map: Mapping[str, List[Dict[str, Any]]],
    suite_cfgs: Mapping[str, Dict[str, Any]],
    parallel: int,
    seed_base: int,
    deadline_ts: float,
    stop_flag: threading.Event,
    flush_every: int = 8,
) -> Dict[str, Any]:
    from nagi_quant import crown5_eval as c5

    out_model_dir.mkdir(parents=True, exist_ok=True)
    suite_stats: Dict[str, Any] = {}

    for suite, items in suite_items_map.items():
        if stop_flag.is_set() or time.time() >= deadline_ts:
            suite_stats[suite] = {"suite": suite, "status": "skipped_deadline"}
            continue
        cfg = suite_cfgs[suite]
        n_samples = int(cfg["n_samples"])
        out_jsonl = out_model_dir / f"{suite}_gens.jsonl"

        # Carry forward valid completed records from resume jobs so out_model_dir is self-contained
        done_rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for pdir in prior_model_dirs:
            pfile = pdir / f"{suite}_gens.jsonl"
            for row in _iter_jsonl(pfile):
                if row.get("error") is None:
                    done_rows[(str(row["task_id"]), int(row["sample_idx"]))] = row
        if done_rows and not out_jsonl.exists():
            with out_jsonl.open("w", encoding="utf-8") as f_seed:
                for key in sorted(done_rows):
                    f_seed.write(json.dumps(done_rows[key], ensure_ascii=False) + "\n")
                f_seed.flush()
                os.fsync(f_seed.fileno())

        jobs: List[Tuple[Dict[str, Any], int, int]] = []
        for item in items:
            for si in range(n_samples):
                key = (str(item["task_id"]), si)
                if key not in done_rows:
                    jobs.append((item, si, int(seed_base) + si))
        # Longest prompts first -> maximizes continuous-batching GPU saturation
        jobs.sort(key=lambda x: (-len(str(x[0]["prompt"])), str(x[0]["task_id"]), x[1]))

        total_target = len(items) * n_samples
        resumed_cnt = len(done_rows)
        print(
            f"[dual_gen:{model_label}:{suite}] target={total_target}, resumed={resumed_cnt}, pending={len(jobs)} "
            f"(n={n_samples}, temp={cfg['temperature']}, top_p={cfg['top_p']}, max_tok={cfg['max_tokens']})",
            flush=True,
        )
        if not jobs:
            suite_stats[suite] = {
                "suite": suite,
                "completed": total_target,
                "total": total_target,
                "resumed": resumed_cnt,
                "written_this_run": 0,
                "errors": 0,
                "loops": 0,
                "completion_tokens": 0,
                "elapsed_s": 0.0,
                "status": "complete",
            }
            continue

        q: queue.Queue = queue.Queue()
        for jb in jobs:
            q.put(jb)

        lock = threading.Lock()
        st = {
            "written": 0,
            "ok_written": 0,
            "errors": 0,
            "loops": 0,
            "truncations": 0,
            "tot_comp_tok": 0,
            "last_flush": time.time(),
        }
        t_s = time.time()
        f = out_jsonl.open("a", encoding="utf-8")

        def _worker() -> None:
            while not stop_flag.is_set() and time.time() < deadline_ts:
                try:
                    item, si, req_seed = q.get_nowait()
                except queue.Empty:
                    return
                t_req = time.time()
                last_err: Optional[str] = None
                rec: Optional[Dict[str, Any]] = None
                for _attempt in range(2):
                    rem = deadline_ts - time.time()
                    if stop_flag.is_set() or rem <= 5.0:
                        return
                    try:
                        res = _chat_one_qwen4(
                            port=port,
                            prompt=str(item["prompt"]),
                            max_tokens=int(cfg["max_tokens"]),
                            temperature=float(cfg["temperature"]),
                            top_p=float(cfg["top_p"]),
                            top_k=int(cfg["top_k"]),
                            seed=req_seed,
                            req_timeout=min(360.0, rem),
                            detect_loop_fn=c5.detect_repetition_loop,
                            has_leak_fn=c5.has_harmony_leak,
                        )
                        rec = {
                            "model_label": model_label,
                            "suite": suite,
                            "task_id": str(item["task_id"]),
                            "sample_idx": si,
                            "seed": req_seed,
                            "elapsed_s": round(time.time() - t_req, 2),
                            "error": None,
                            **res,
                        }
                        break
                    except Exception as exc:
                        last_err = str(exc)
                        if "timed out" in last_err.lower() or stop_flag.is_set() or time.time() >= deadline_ts:
                            break
                        time.sleep(1.0)
                if rec is None:
                    rec = {
                        "model_label": model_label,
                        "suite": suite,
                        "task_id": str(item["task_id"]),
                        "sample_idx": si,
                        "seed": req_seed,
                        "elapsed_s": round(time.time() - t_req, 2),
                        "error": last_err or "aborted",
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
                    st["written"] += 1
                    if rec["error"] is None:
                        st["ok_written"] += 1
                    else:
                        st["errors"] += 1
                    if rec["loop"]:
                        st["loops"] += 1
                    if rec.get("finish_reason") == "length":
                        st["truncations"] += 1
                    st["tot_comp_tok"] += int(rec["completion_tokens"])
                    now = time.time()
                    if (
                        st["written"] % int(flush_every) == 0
                        or (now - st["last_flush"]) >= 15.0
                        or st["written"] == len(jobs)
                    ):
                        f.flush()
                        os.fsync(f.fileno())
                        st["last_flush"] = now
                        if st["written"] % 32 == 0 or st["written"] == len(jobs):
                            dt = max(1e-3, now - t_s)
                            rate = st["tot_comp_tok"] / dt
                            print(
                                f"[dual_gen:{model_label}:{suite}] {resumed_cnt + st['ok_written']}/{total_target} "
                                f"({rate:.0f} tok/s, errs={st['errors']}, loops={st['loops']}, "
                                f"trunc={st['truncations']}, dt={dt:.0f}s)",
                                flush=True,
                            )

        n_workers = min(int(parallel), len(jobs))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker) for _ in range(n_workers)]
            for fut in as_completed(futs):
                fut.result()
        f.flush()
        os.fsync(f.fileno())
        f.close()

        final_done = resumed_cnt + st["ok_written"]
        suite_stats[suite] = {
            "suite": suite,
            "completed": final_done,
            "total": total_target,
            "resumed": resumed_cnt,
            "written_this_run": st["written"],
            "ok_written_this_run": st["ok_written"],
            "errors": st["errors"],
            "loops": st["loops"],
            "truncations": st["truncations"],
            "completion_tokens": st["tot_comp_tok"],
            "zero_loop_rate": round(1.0 - (st["loops"] / max(1, st["ok_written"])), 6),
            "elapsed_s": round(time.time() - t_s, 2),
            "status": "complete" if final_done >= total_target else "partial",
        }

    return {
        "model_label": model_label,
        "port": int(port),
        "out_dir": str(out_model_dir),
        "suites": suite_stats,
        "all_complete": all(v.get("status") == "complete" for v in suite_stats.values()),
    }


def _impl_dual_gen(
    *,
    out_dir: Path,
    prompts_dir: Path,
    pair_name: str,
    model_a_label: str,
    model_a_shard1: str,
    model_a_shard2: str,
    model_b_label: str,
    model_b_shard1: str,
    model_b_shard2: str,
    suites: Sequence[str],
    evalplus_n: int,
    lcb_n: int,
    ifeval_n: int,
    reasoning_effort: str,
    parallel: int,
    slot_ctx: int,
    ctx_size: int,
    top_k: int,
    resume_job: str,
    seed_base: int,
    deadline_ts: float,
    canary: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    stop_flag = threading.Event()

    def _on_sigterm(_sig: int, _frm: Any) -> None:
        print("[dual_gen] Received SIGTERM — stopping cleanly after in-flight completions!", flush=True)
        stop_flag.set()

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    stage_a_dir = Path("/tmp/e27_bench_a")
    stage_b_dir = Path("/tmp/e27_bench_b")
    created_a: List[Path] = []
    created_b: List[Path] = []
    proc_a: Optional[subprocess.Popen] = None
    proc_b: Optional[subprocess.Popen] = None

    try:
        # 1. Load frozen prompt suites once in memory (shared read-only across Model A & B)
        suite_items_map: Dict[str, List[Dict[str, Any]]] = {}
        suite_cfgs: Dict[str, Dict[str, Any]] = {}
        for s in suites:
            pfile = prompts_dir / f"{s}.jsonl"
            if not pfile.exists():
                raise FileNotFoundError(f"Missing prompt suite {pfile} (run --stage prep_prompts first)")
            items = list(_iter_jsonl(pfile))
            if canary:
                if s == "evalplus":
                    he = [x for x in items if x.get("dataset") == "humaneval"][:4]
                    mb = [x for x in items if x.get("dataset") == "mbpp"][:4]
                    items = he + mb
                else:
                    items = items[:8]
            suite_items_map[s] = items
            suite_cfgs[s] = _suite_gen_config(
                s,
                evalplus_n=evalplus_n,
                lcb_n=lcb_n,
                ifeval_n=ifeval_n,
                reasoning_effort=reasoning_effort,
                top_k=top_k,
                canary=canary,
            )

        # 2. Stage clean /tmp/e27_bench_a and /tmp/e27_bench_b split-shard symlinks (0 /results mutation)
        s1_a = Path(model_a_shard1)
        s2_a = Path(model_a_shard2) if model_a_shard2 else None
        s1_b = Path(model_b_shard1)
        s2_b = Path(model_b_shard2) if model_b_shard2 else None
        staged_a, created_a = _stage_split_shard_dir(stage_a_dir, s1_a, s2_a)
        staged_b, created_b = _stage_split_shard_dir(stage_b_dir, s1_b, s2_b)

        tpl_kw = _chat_template_kwargs(reasoning_effort)
        eff_par = min(16, int(parallel)) if canary else int(parallel)
        ctx_info = _resolve_server_ctx_size(parallel=eff_par, slot_ctx=slot_ctx, ctx_size_override=ctx_size)
        total_ctx = int(ctx_info["total_ctx"])

        # 3. Spawn TWO isolated llama-server processes concurrently on ports 8081 & 8082
        log_a = out_dir / f"llama_server_{model_a_label}_8081.log"
        log_b = out_dir / f"llama_server_{model_b_label}_8082.log"
        proc_a = _start_dual_llama_server(
            staged_shard1=staged_a,
            port=8081,
            parallel=eff_par,
            total_ctx=total_ctx,
            template_kwargs=tpl_kw,
            log_path=log_a,
        )
        proc_b = _start_dual_llama_server(
            staged_shard1=staged_b,
            port=8082,
            parallel=eff_par,
            total_ctx=total_ctx,
            template_kwargs=tpl_kw,
            log_path=log_b,
        )

        # Wait concurrently for both servers to report /health == 200
        with ThreadPoolExecutor(max_workers=2) as boot_pool:
            fa = boot_pool.submit(_wait_server_healthy, proc_a, 8081, 300.0)
            fb = boot_pool.submit(_wait_server_healthy, proc_b, 8082, 300.0)
            boot_a_s = fa.result()
            boot_b_s = fb.result()

        # 4. Resolve optional resume dirs per model
        resume_list = [Path(f"/results/{r.strip()}") for r in resume_job.split(",") if r.strip()]
        prior_a = [r / model_a_label for r in resume_list]
        prior_b = [r / model_b_label for r in resume_list]

        # 5. Drive BOTH servers concurrently over identical (task_id, seed) streams!
        with ThreadPoolExecutor(max_workers=2) as drv_pool:
            fut_a = drv_pool.submit(
                _drive_one_model_suites,
                model_label=model_a_label,
                port=8081,
                out_model_dir=out_dir / model_a_label,
                prior_model_dirs=prior_a,
                suite_items_map=suite_items_map,
                suite_cfgs=suite_cfgs,
                parallel=eff_par,
                seed_base=seed_base,
                deadline_ts=deadline_ts,
                stop_flag=stop_flag,
                flush_every=8,
            )
            fut_b = drv_pool.submit(
                _drive_one_model_suites,
                model_label=model_b_label,
                port=8082,
                out_model_dir=out_dir / model_b_label,
                prior_model_dirs=prior_b,
                suite_items_map=suite_items_map,
                suite_cfgs=suite_cfgs,
                parallel=eff_par,
                seed_base=seed_base,
                deadline_ts=deadline_ts,
                stop_flag=stop_flag,
                flush_every=8,
            )
            res_a = fut_a.result()
            res_b = fut_b.result()

        both_complete = bool(res_a["all_complete"] and res_b["all_complete"])
        summary = {
            "status": "ok" if both_complete else "partial_deadline",
            "pair_name": pair_name,
            "canary": bool(canary),
            "prompts_dir": str(prompts_dir),
            "reasoning_effort": reasoning_effort,
            "chat_template_kwargs": tpl_kw,
            "seed_base": int(seed_base),
            "kv_config": ctx_info,
            "boot_s": {"model_a": boot_a_s, "model_b": boot_b_s},
            "models": {
                "model_a": {
                    "label": model_a_label,
                    "shard1": str(s1_a),
                    "shard1_bytes": int(s1_a.stat().st_size),
                    "shard2": str(s2_a) if s2_a else None,
                    "result": res_a,
                },
                "model_b": {
                    "label": model_b_label,
                    "shard1": str(s1_b),
                    "shard1_bytes": int(s1_b.stat().st_size),
                    "shard2": str(s2_b) if s2_b else None,
                    "result": res_b,
                },
            },
            "wall_s": round(time.time() - t0, 2),
        }
        _write_json_atomic(out_dir / "dual_gen_summary.json", summary)
        return summary
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        _stop_server_clean(proc_a)
        _stop_server_clean(proc_b)
        _cleanup_stage_dir(stage_a_dir, created_a)
        _cleanup_stage_dir(stage_b_dir, created_b)


def _impl_cpu_grade(
    *,
    out_dir: Path,
    prompts_dir: Path,
    gen_jobs: Sequence[str],
    explicit_pairs: Sequence[Tuple[str, str]],
    workers: int = 8,
) -> Dict[str, Any]:
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.evaluate import check_correctness, get_groundtruth
    from evalplus.sanitize import sanitize
    from nagi_quant import crown5_eval as c5

    if "/opt/ifeval" not in sys.path and Path("/opt/ifeval").is_dir():
        sys.path.insert(0, "/opt/ifeval")
    import evaluation_lib as ifeval_lib  # type: ignore

    c5._seed_ifeval_determinism()
    try:
        import instructions as ifeval_instructions  # type: ignore

        c5._patch_ifeval_letter_checker(ifeval_instructions)
    except Exception:
        pass

    t0 = time.time()
    job_dirs = [Path(g if g.startswith("/") else f"/results/{g}") for g in gen_jobs]

    # 1. Discover all model generation records & auto-recorded pairs across --gen-jobs
    model_gens: Dict[str, Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]] = {}
    model_telemetry: Dict[str, Dict[str, Dict[str, Any]]] = {}
    auto_pairs: List[Tuple[str, str, str]] = []

    for jdir in job_dirs:
        if not jdir.is_dir():
            raise FileNotFoundError(f"Generation job dir not found: {jdir}")
        sum_p = jdir / "dual_gen_summary.json"
        if sum_p.exists():
            sj = json.loads(sum_p.read_text(encoding="utf-8"))
            ma = (sj.get("models") or {}).get("model_a", {}).get("label")
            mb = (sj.get("models") or {}).get("model_b", {}).get("label")
            pname = sj.get("pair_name") or f"{ma}_vs_{mb}"
            if ma and mb:
                auto_pairs.append((pname, str(ma), str(mb)))

        for sub in sorted(jdir.iterdir()):
            if not sub.is_dir():
                continue
            label = sub.name
            for suite in VALID_SUITES:
                jf = sub / f"{suite}_gens.jsonl"
                if not jf.exists():
                    continue
                smap = model_gens.setdefault(label, {}).setdefault(suite, {})
                tstat = model_telemetry.setdefault(label, {}).setdefault(
                    suite,
                    {"total_rows": 0, "ok_rows": 0, "errors": 0, "loops": 0, "truncations": 0, "prompt_tokens": 0, "completion_tokens": 0},
                )
                for row in _iter_jsonl(jf):
                    tstat["total_rows"] += 1
                    if row.get("error") is None:
                        key = (str(row["task_id"]), int(row["sample_idx"]))
                        smap[key] = row
                    else:
                        tstat["errors"] += 1

    # Recompute exact deduplicated telemetry per (model, suite)
    for label, smaps in model_gens.items():
        for suite, rows_by_key in smaps.items():
            ok_rows = list(rows_by_key.values())
            n_ok = len(ok_rows)
            loops = sum(1 for r in ok_rows if r.get("loop"))
            truncs = sum(1 for r in ok_rows if r.get("finish_reason") == "length")
            ptok = sum(int(r.get("prompt_tokens", 0)) for r in ok_rows)
            ctok = sum(int(r.get("completion_tokens", 0)) for r in ok_rows)
            tstat = model_telemetry[label][suite]
            tstat.update({
                "ok_rows": n_ok,
                "loops": loops,
                "zero_loop_rate": round(1.0 - (loops / max(1, n_ok)), 6),
                "truncations": truncs,
                "truncation_rate": round(truncs / max(1, n_ok), 6),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "mean_prompt_tokens": round(ptok / max(1, n_ok), 2),
                "mean_completion_tokens": round(ctok / max(1, n_ok), 2),
            })

    # 2. Load prompt suites
    ep_items = list(_iter_jsonl(prompts_dir / "evalplus.jsonl")) if (prompts_dir / "evalplus.jsonl").exists() else []
    lcb_items = list(_iter_jsonl(prompts_dir / "livecodebench.jsonl")) if (prompts_dir / "livecodebench.jsonl").exists() else []
    if_items = list(_iter_jsonl(prompts_dir / "ifeval.jsonl")) if (prompts_dir / "ifeval.jsonl").exists() else []
    ep_by_id = {it["task_id"]: it for it in ep_items}
    lcb_by_id = {it["task_id"]: it for it in lcb_items}
    if_by_id = {it["task_id"]: it for it in if_items}

    # 3. Grade each unique model ONCE per suite
    ep_grades: Dict[str, Dict[Tuple[str, int], Tuple[float, float]]] = {}
    lcb_grades: Dict[str, Dict[Tuple[str, int], float]] = {}
    if_grades: Dict[str, Dict[Tuple[str, int], Tuple[float, float, float, float]]] = {}

    if ep_items and any("evalplus" in sm for sm in model_gens.values()):
        he_probs = get_human_eval_plus()
        mbpp_probs = get_mbpp_plus()
        he_gt = get_groundtruth(he_probs, get_human_eval_plus_hash(), [])
        mbpp_gt = get_groundtruth(mbpp_probs, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
        for label, sm in sorted(model_gens.items()):
            gmap = sm.get("evalplus") or {}
            if not gmap:
                continue
            print(f"[cpu_grade] Grading EvalPlus for {label} ({len(gmap)} samples)...", flush=True)
            tasks = []
            for (tid, si), row in sorted(gmap.items()):
                it = ep_by_id.get(tid)
                if it is None:
                    continue
                ds = it["dataset"]
                prob = he_probs[tid] if ds == "humaneval" else mbpp_probs[tid]
                gt = he_gt[tid] if ds == "humaneval" else mbpp_gt[tid]
                ep_name = it["entry_point"]
                clean_txt = _strip_think_tags(str(row.get("content") or ""))
                raw_code = c5.extract_python_code(clean_txt)
                merged = c5.merge_evalplus_prompt_context(str(it.get("raw_prompt") or ""), raw_code, ep_name, ds)
                try:
                    code = sanitize(merged, entrypoint=ep_name)
                except Exception:
                    code = merged
                tasks.append((ds, tid, si, prob, code, gt))
            res_map: Dict[Tuple[str, int], Tuple[float, float]] = {}
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                futs = {}
                for idx, (ds, tid, si, prob, code, gt) in enumerate(tasks):
                    fut = ex.submit(
                        check_correctness,
                        dataset=ds,
                        completion_id=idx,
                        problem=prob,
                        solution=code,
                        expected_output=gt,
                        base_only=False,
                        fast_check=True,
                        identifier=f"{label}_{tid}_{si}",
                        min_time_limit=1.0,
                        gt_time_limit_factor=4.0,
                    )
                    futs[fut] = (tid, si)
                for fut in as_completed(futs):
                    tid, si = futs[fut]
                    try:
                        r = fut.result()
                        b_ok = 1.0 if r["base"][0] == "pass" else 0.0
                        p_ok = 1.0 if (b_ok == 1.0 and r["plus"][0] == "pass") else 0.0
                    except Exception:
                        b_ok, p_ok = 0.0, 0.0
                    res_map[(tid, si)] = (b_ok, p_ok)
            ep_grades[label] = res_map

    if lcb_items and any("livecodebench" in sm for sm in model_gens.values()):
        for label, sm in sorted(model_gens.items()):
            gmap = sm.get("livecodebench") or {}
            if not gmap:
                continue
            print(f"[cpu_grade] Grading LiveCodeBench for {label} ({len(gmap)} samples)...", flush=True)
            jobs_lcb = []
            meta_lcb = []
            for (tid, si), row in sorted(gmap.items()):
                it = lcb_by_id.get(tid)
                if it is None:
                    continue
                clean_txt = _strip_think_tags(str(row.get("content") or ""))
                code = c5.extract_python_code(clean_txt)
                jobs_lcb.append((code, it["tests"], it.get("func_name", ""), 6.0))
                meta_lcb.append((tid, si))
            res_map_lcb: Dict[Tuple[str, int], float] = {}
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                for (tid, si), (ok, _why) in zip(meta_lcb, ex.map(c5._run_lcb_single, jobs_lcb)):
                    res_map_lcb[(tid, si)] = 1.0 if ok else 0.0
            lcb_grades[label] = res_map_lcb

    if if_items and any("ifeval" in sm for sm in model_gens.values()):
        for label, sm in sorted(model_gens.items()):
            gmap = sm.get("ifeval") or {}
            if not gmap:
                continue
            print(f"[cpu_grade] Grading IFEval for {label} ({len(gmap)} samples)...", flush=True)
            res_map_if: Dict[Tuple[str, int], Tuple[float, float, float, float]] = {}
            for (tid, si), row in sorted(gmap.items()):
                it = if_by_id.get(tid)
                if it is None:
                    continue
                item_key = int(it["key"])
                inp = ifeval_lib.InputExample(
                    key=item_key,
                    prompt=str(it["prompt"]),
                    instruction_id_list=list(it["instruction_id_list"]),
                    kwargs=[{k: v for k, v in (kw or {}).items() if v is not None} for kw in it["kwargs"]],
                )
                resp = _strip_think_tags(str(row.get("content") or ""))
                p2r = {inp.prompt: resp}
                c5._seed_ifeval_determinism(item_key)
                st_r = ifeval_lib.test_instruction_following_strict(inp, p2r)
                c5._seed_ifeval_determinism(item_key)
                lo_r = ifeval_lib.test_instruction_following_loose(inp, p2r)
                res_map_if[(tid, si)] = (
                    1.0 if st_r.follow_all_instructions else 0.0,
                    1.0 if lo_r.follow_all_instructions else 0.0,
                    sum(st_r.follow_instruction_list) / max(1, len(st_r.follow_instruction_list)),
                    sum(lo_r.follow_instruction_list) / max(1, len(lo_r.follow_instruction_list)),
                )
            if_grades[label] = res_map_if

    # 4. Per-model standalone metrics
    per_model_summary: Dict[str, Any] = {}
    for label in sorted(model_gens):
        m_out: Dict[str, Any] = {"telemetry": model_telemetry.get(label, {})}
        if label in ep_grades:
            g = ep_grades[label]
            tids_all = sorted({t for (t, _) in g})
            tids_he = [t for t in tids_all if ep_by_id[t]["dataset"] == "humaneval"]
            tids_mb = [t for t in tids_all if ep_by_id[t]["dataset"] == "mbpp"]

            def _ep_single(sub_tids: List[str], idx: int) -> Dict[str, Any]:
                if not sub_tids:
                    return {"n": 0, "avg_k": 0.0, "pass_k": 0.0}
                avgs, anys = [], []
                for t in sub_tids:
                    vals = [g[(t, s)][idx] for (tt, s) in g if tt == t]
                    avgs.append(sum(vals) / len(vals))
                    anys.append(1.0 if any(v > 0.0 for v in vals) else 0.0)
                return {"n": len(sub_tids), "avg_k": round(sum(avgs) / len(avgs), 6), "pass_k": round(sum(anys) / len(anys), 6)}

            m_out["evalplus"] = {
                "overall_plus": _ep_single(tids_all, 1),
                "overall_base": _ep_single(tids_all, 0),
                "humaneval_plus": _ep_single(tids_he, 1),
                "mbpp_plus": _ep_single(tids_mb, 1),
            }
        if label in lcb_grades:
            g_l = lcb_grades[label]
            tids_l = sorted({t for (t, _) in g_l})
            avgs, anys = [], []
            for t in tids_l:
                vals = [g_l[(t, s)] for (tt, s) in g_l if tt == t]
                avgs.append(sum(vals) / len(vals))
                anys.append(1.0 if any(v > 0.0 for v in vals) else 0.0)
            m_out["livecodebench"] = {
                "n": len(tids_l),
                "avg_k": round(sum(avgs) / max(1, len(avgs)), 6),
                "pass_k": round(sum(anys) / max(1, len(anys)), 6),
            }
        if label in if_grades:
            g_i = if_grades[label]
            vals_i = list(g_i.values())
            n_i = max(1, len(vals_i))
            m_out["ifeval"] = {
                "n": len(vals_i),
                "prompt_strict": round(sum(v[0] for v in vals_i) / n_i, 6),
                "prompt_loose": round(sum(v[1] for v in vals_i) / n_i, 6),
                "inst_strict": round(sum(v[2] for v in vals_i) / n_i, 6),
                "inst_loose": round(sum(v[3] for v in vals_i) / n_i, 6),
            }
        per_model_summary[label] = m_out

    # 5. Strict paired (task_id, seed) head-to-head statistics (avg@3, pass@3, exact McNemar p)
    pair_specs: List[Tuple[str, str, str]] = []
    seen_pair_keys = set()
    if explicit_pairs:
        for ma, mb in explicit_pairs:
            k = (ma, mb)
            if k not in seen_pair_keys:
                seen_pair_keys.add(k)
                pair_specs.append((f"{ma}_vs_{mb}", ma, mb))
    else:
        for pname, ma, mb in auto_pairs:
            k = (ma, mb)
            if k not in seen_pair_keys:
                seen_pair_keys.add(k)
                pair_specs.append((pname, ma, mb))

    def _paired_binary_suite(
        map_a: Mapping[Tuple[str, int], float],
        map_b: Mapping[Tuple[str, int], float],
        subset_tids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
        if subset_tids is not None:
            sset = set(subset_tids)
            shared_keys = [k for k in shared_keys if k[0] in sset]
        by_tid: Dict[str, List[int]] = {}
        for tid, si in shared_keys:
            by_tid.setdefault(tid, []).append(si)
        tids = sorted(by_tid)
        a_avg = [sum(map_a[(t, s)] for s in by_tid[t]) / len(by_tid[t]) for t in tids]
        b_avg = [sum(map_b[(t, s)] for s in by_tid[t]) / len(by_tid[t]) for t in tids]
        a_any = [1.0 if any(map_a[(t, s)] > 0.0 for s in by_tid[t]) else 0.0 for t in tids]
        b_any = [1.0 if any(map_b[(t, s)] > 0.0 for s in by_tid[t]) else 0.0 for t in tids]
        a_samp = [map_a[k] for k in shared_keys]
        b_samp = [map_b[k] for k in shared_keys]
        n10_s = sum(1 for a, b in zip(a_samp, b_samp) if a > b)
        n01_s = sum(1 for a, b in zip(a_samp, b_samp) if b > a)
        return {
            "n_paired_problems": len(tids),
            "n_paired_samples": len(shared_keys),
            "avg_k": c5.paired_bootstrap_ci(a_avg, b_avg),
            "pass_k": c5.paired_bootstrap_ci(a_any, b_any),
            "sample_level_mcnemar": {
                "n_samples": len(shared_keys),
                "wins_a": n10_s,
                "wins_b": n01_s,
                "ties": len(shared_keys) - n10_s - n01_s,
                "p_mcnemar": c5.exact_mcnemar_p(n10_s, n01_s),
            },
        }

    paired_comparisons: Dict[str, Any] = {}
    for pname, ma, mb in pair_specs:
        comp: Dict[str, Any] = {"pair_name": pname, "model_a": ma, "model_b": mb, "suites": {}}
        if ma in ep_grades and mb in ep_grades:
            ga_plus = {k: v[1] for k, v in ep_grades[ma].items()}
            gb_plus = {k: v[1] for k, v in ep_grades[mb].items()}
            ga_base = {k: v[0] for k, v in ep_grades[ma].items()}
            gb_base = {k: v[0] for k, v in ep_grades[mb].items()}
            he_tids = [t for t, it in ep_by_id.items() if it["dataset"] == "humaneval"]
            mb_tids = [t for t, it in ep_by_id.items() if it["dataset"] == "mbpp"]
            comp["suites"]["evalplus"] = {
                "overall_plus": _paired_binary_suite(ga_plus, gb_plus),
                "overall_base": _paired_binary_suite(ga_base, gb_base),
                "humaneval_plus": _paired_binary_suite(ga_plus, gb_plus, he_tids),
                "mbpp_plus": _paired_binary_suite(ga_plus, gb_plus, mb_tids),
            }
        if ma in lcb_grades and mb in lcb_grades:
            by_diff: Dict[str, Any] = {}
            for diff in ("easy", "medium", "hard"):
                dtids = [t for t, it in lcb_by_id.items() if str(it.get("difficulty", "")).lower() == diff]
                if dtids:
                    by_diff[diff] = _paired_binary_suite(lcb_grades[ma], lcb_grades[mb], dtids)
            comp["suites"]["livecodebench"] = {
                **_paired_binary_suite(lcb_grades[ma], lcb_grades[mb]),
                "by_difficulty": by_diff,
            }
        if ma in if_grades and mb in if_grades:
            shared_if = sorted(set(if_grades[ma].keys()) & set(if_grades[mb].keys()))
            comp["suites"]["ifeval"] = {
                "n_paired_samples": len(shared_if),
                "prompt_strict": c5.paired_bootstrap_ci(
                    [if_grades[ma][k][0] for k in shared_if], [if_grades[mb][k][0] for k in shared_if]
                ),
                "prompt_loose": c5.paired_bootstrap_ci(
                    [if_grades[ma][k][1] for k in shared_if], [if_grades[mb][k][1] for k in shared_if]
                ),
                "inst_strict": c5.paired_bootstrap_ci(
                    [if_grades[ma][k][2] for k in shared_if], [if_grades[mb][k][2] for k in shared_if]
                ),
                "inst_loose": c5.paired_bootstrap_ci(
                    [if_grades[ma][k][3] for k in shared_if], [if_grades[mb][k][3] for k in shared_if]
                ),
            }
        paired_comparisons[pname] = comp

    summary = {
        "status": "ok",
        "prompts_dir": str(prompts_dir),
        "gen_jobs": [str(p) for p in job_dirs],
        "models_graded": sorted(model_gens.keys()),
        "per_model": per_model_summary,
        "paired_comparisons": paired_comparisons,
        "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "e27_promo_grade_summary.json", summary)
    print(f"[cpu_grade] DONE ({len(model_gens)} models, {len(paired_comparisons)} pairs) in {summary['wall_s']}s", flush=True)
    return summary


def _impl_hf_upload(
    *,
    out_dir: Path,
    repo_id: str,
    gguf_uploads: Sequence[Mapping[str, str]],
    readme_text: str,
    assets_map: Mapping[str, bytes],
    commit_message: str,
) -> Dict[str, Any]:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError(
            "HF_TOKEN is missing in container environment! Export HF_TOKEN locally before running --stage hf_upload."
        )

    from huggingface_hub import CommitOperationAdd, HfApi

    t0 = time.time()
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    ops: List[Any] = []
    uploaded_ggufs: List[Dict[str, Any]] = []
    sha_cache: Dict[str, str] = {}
    for entry in gguf_uploads:
        src = Path(entry["vol_path"])
        repo_path = str(entry["path_in_repo"])
        if not src.exists():
            raise FileNotFoundError(f"Missing GGUF on Modal Volume: {src}")
        src_key = str(src)
        digest = sha_cache.get(src_key)
        if digest is None:
            digest = _sha256_file(src)
            sha_cache[src_key] = digest
        readme_text = readme_text.replace(f"{{{{SHA256:{repo_path}}}}}", digest)
        ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(src)))
        uploaded_ggufs.append({
            "kind": entry.get("kind", "gguf"),
            "tier": entry.get("tier", ""),
            "vol_path": str(src),
            "path_in_repo": repo_path,
            "bytes": int(src.stat().st_size),
            "gib": round(src.stat().st_size / (1024.0 ** 3), 4),
            "sha256": digest,
        })

    uploaded_assets: List[str] = []
    for rel_path, blob in sorted(assets_map.items()):
        ops.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=blob))
        uploaded_assets.append(rel_path)

    if readme_text:
        unresolved = re.findall(r"\{\{SHA256:[^}]+\}\}", readme_text)
        if unresolved:
            raise ValueError(f"Unresolved SHA256 placeholders in README: {unresolved}")
        if uploaded_assets:
            referenced = set(re.findall(r"\]\((assets/[^)]+\.(?:png|svg|webp|jpg))\)", readme_text))
            missing_assets = sorted(referenced - set(uploaded_assets))
            if missing_assets:
                raise ValueError(f"README references assets not uploaded: {missing_assets}")
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")))

    msg = commit_message.strip() or f"Release Qwen4-35B-A3B Nagi E27 ({len(uploaded_ggufs)} GGUF artifacts + Model Card)"
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=msg,
    )
    summary = {
        "status": "ok",
        "repo_id": repo_id,
        "commit_url": getattr(commit_info, "commit_url", ""),
        "commit_oid": getattr(commit_info, "oid", ""),
        "commit_message": msg,
        "uploaded_ggufs": uploaded_ggufs,
        "uploaded_assets": uploaded_assets,
        "uploaded_readme": bool(readme_text),
        "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "hf_upload_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Modal App, Exact Cached Images (`0s` Rebuild) & Bounded Stage Functions
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # EXACT byte-for-byte match to scripts/modal_crown5.py `gpu_image` -> 0s rebuild!
    gpu_image = (
        modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.11")
        .entrypoint([])
        .pip_install(
            "torch==2.6.0",
            "transformers>=4.51,<5.0",
            "huggingface_hub>=0.27.0",
            "hf_transfer>=0.1.9",
            "datasets>=3.0.0",
            "sentencepiece",
            "protobuf",
            "gguf",
            "jsonschema>=4.20",
            "numpy<2.5",
        )
        .env({"HF_XET_HIGH_PERFORMANCE": "1"})
        .run_commands(
            "mkdir -p /opt/llama_scripts && (test -f /app/convert_hf_to_gguf.py || curl -fsSL https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py -o /opt/llama_scripts/convert_hf_to_gguf.py)"
        )
    )

    # EXACT byte-for-byte match to scripts/modal_crown5.py `cpu_image` -> 0s rebuild!
    cpu_image = (
        gpu_image
        .pip_install(
            "evalplus>=0.3.1",
            "nltk>=3.8",
            "langdetect>=1.0.9",
            "immutabledict>=4.2",
            "absl-py>=2.1",
            "scipy>=1.13",
            "numba>=0.60",
        )
        .run_commands(
            "python3 -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\"",
            "mkdir -p /opt/ifeval /tmp/numba_cache && "
            "curl -fsSL https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/instructions_util.py -o /opt/ifeval/instructions_util.py && "
            "curl -fsSL https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/instructions.py -o /opt/ifeval/instructions.py && "
            "curl -fsSL https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/instructions_registry.py -o /opt/ifeval/instructions_registry.py && "
            "curl -fsSL https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/evaluation_lib.py -o /opt/ifeval/evaluation_lib.py && "
            "sed -i 's/from instruction_following_eval import /import /g' /opt/ifeval/*.py",
        )
    )

    _HF_SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []

    def _finalize_modal_job(out: Path, t0: float, hw_label: str, work_s: int, status_payload: Dict[str, Any]) -> None:
        dt = round(time.time() - t0, 2)
        _write_json_atomic(out / "compute.json", {"wall_s": dt, "hardware": hw_label, "work_s": int(work_s)})
        _write_json_atomic(out / "status.json", status_payload)
        vol.commit()

    @app.function(
        image=cpu_image,
        gpu=None,
        cpu=4.0,
        memory=16384,
        volumes={"/results": vol},
        timeout=480,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_prep_prompts(
        job: str,
        bundle_b64: str,
        prompts_dir: str = PROMPTS_DIR_DEFAULT,
        lcb_release: str = "v6",
        seed: int = 202627,
        force_rebuild: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        _validate_job_id(job, "--job")
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)
        status: Dict[str, Any] = {"status": "ok"}
        try:
            _extract_bundle(bundle_b64)
            os.environ["XDG_CACHE_HOME"] = "/results/cache/xdg"
            os.environ["HF_HUB_CACHE"] = "/tmp/hf_hub_cache"
            status = _impl_prep_prompts(
                out_dir=out,
                prompts_dir=Path(prompts_dir),
                lcb_release=lcb_release,
                seed=seed,
                force_rebuild=force_rebuild,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            _finalize_modal_job(out, t0, "CPU-4c-16G-e27-prep-prompts", 300, status)
        return status

    @app.function(
        image=gpu_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1080,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_dual_gen(
        job: str,
        bundle_b64: str,
        pair_name: str,
        model_a_label: str,
        model_a_shard1: str,
        model_a_shard2: str,
        model_b_label: str,
        model_b_shard1: str,
        model_b_shard2: str,
        prompts_dir: str = PROMPTS_DIR_DEFAULT,
        suites: str = "evalplus,livecodebench,ifeval",
        evalplus_n: int = 3,
        lcb_n: int = 3,
        ifeval_n: int = 1,
        reasoning_effort: str = "low",
        parallel: int = 48,
        slot_ctx: int = 12288,
        ctx_size: int = 0,
        top_k: int = 20,
        resume_job: str = "",
        seed_base: int = 202627,
        deadline_ts: float = 0.0,
        canary: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        _validate_job_id(job, "--job")
        _validate_label(pair_name, "--pair-name")
        _validate_label(model_a_label, "--model-a-label")
        _validate_label(model_b_label, "--model-b-label")
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)

        bounds = STAGE_BOUNDS["dual_gen"]
        default_dl = t0 + float(bounds["deadline_offset_s"])
        eff_dl = min(float(deadline_ts), default_dl) if float(deadline_ts) > 0.0 else default_dl

        status: Dict[str, Any] = {"status": "ok"}
        try:
            _extract_bundle(bundle_b64)
            os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["OMP_NUM_THREADS"] = "4"
            suite_list = _parse_suites(suites)
            status = _impl_dual_gen(
                out_dir=out,
                prompts_dir=Path(prompts_dir),
                pair_name=pair_name,
                model_a_label=model_a_label,
                model_a_shard1=model_a_shard1,
                model_a_shard2=model_a_shard2,
                model_b_label=model_b_label,
                model_b_shard1=model_b_shard1,
                model_b_shard2=model_b_shard2,
                suites=suite_list,
                evalplus_n=evalplus_n,
                lcb_n=lcb_n,
                ifeval_n=ifeval_n,
                reasoning_effort=reasoning_effort,
                parallel=parallel,
                slot_ctx=slot_ctx,
                ctx_size=ctx_size,
                top_k=top_k,
                resume_job=resume_job,
                seed_base=seed_base,
                deadline_ts=eff_dl,
                canary=canary,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            _finalize_modal_job(out, t0, f"H200-4c-64G-e27-dual-gen-{pair_name}", int(bounds["work_s"]), status)
        return status

    @app.function(
        image=cpu_image,
        gpu=None,
        cpu=8.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=1800,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_cpu_grade(
        job: str,
        bundle_b64: str,
        gen_jobs: str,
        prompts_dir: str = PROMPTS_DIR_DEFAULT,
        pairs: str = "",
        workers: int = 8,
    ) -> Dict[str, Any]:
        t0 = time.time()
        _validate_job_id(job, "--job")
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)

        status: Dict[str, Any] = {"status": "ok"}
        try:
            _extract_bundle(bundle_b64)
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
            os.environ["XDG_CACHE_HOME"] = "/results/cache/xdg"
            gjobs = [g.strip() for g in gen_jobs.split(",") if g.strip()]
            exp_pairs: List[Tuple[str, str]] = []
            if pairs.strip():
                for item in pairs.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    if ":" not in item:
                        raise ValueError(f"Invalid --pairs entry {item!r}: expected modelA:modelB")
                    a, b = item.split(":", 1)
                    exp_pairs.append((a.strip(), b.strip()))
            status = _impl_cpu_grade(
                out_dir=out,
                prompts_dir=Path(prompts_dir),
                gen_jobs=gjobs,
                explicit_pairs=exp_pairs,
                workers=workers,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            _finalize_modal_job(out, t0, "CPU-8c-32G-e27-cpu-grade", 900, status)
        return status

    @app.function(
        image=cpu_image,
        gpu=None,
        cpu=4.0,
        memory=16384,
        volumes={"/results": vol},
        secrets=_HF_SECRETS,
        timeout=1800,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_hf_upload(
        job: str,
        repo_id: str,
        gguf_uploads: List[Dict[str, str]],
        readme_text: str = "",
        assets_map: Optional[Dict[str, bytes]] = None,
        commit_message: str = "",
    ) -> Dict[str, Any]:
        t0 = time.time()
        _validate_job_id(job, "--job")
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)

        status: Dict[str, Any] = {"status": "ok"}
        try:
            status = _impl_hf_upload(
                out_dir=out,
                repo_id=repo_id,
                gguf_uploads=gguf_uploads,
                readme_text=readme_text,
                assets_map=assets_map or {},
                commit_message=commit_message,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            _finalize_modal_job(out, t0, "CPU-4c-16G-e27-hf-upload", 1200, status)
        return status

    @app.local_entrypoint()
    def modal_main(
        stage: str = "prep_prompts",
        job: str = "e27_promo_dryrun",
        dry_run: bool = False,
        budget_cap: float = 0.0,
        ledger: str = "",
        cache_dir: str = CACHE_DIR_DEFAULT,
        prompts_dir: str = PROMPTS_DIR_DEFAULT,
        lcb_release: str = "v6",
        force_rebuild: bool = False,
        pair_name: str = "iq2_xxs_vs_unsloth",
        model_a_label: str = "nagi_e27_iq2_xxs",
        model_a_shard1: str = "",
        model_a_shard2: str = f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}",
        model_b_label: str = "unsloth_ud_iq2_xxs",
        model_b_shard1: str = "",
        model_b_shard2: str = f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}",
        suites: str = "evalplus,livecodebench,ifeval",
        evalplus_n: int = 3,
        lcb_n: int = 3,
        ifeval_n: int = 1,
        reasoning_effort: str = "low",
        parallel: int = 48,
        slot_ctx: int = 12288,
        ctx_size: int = 0,
        top_k: int = 20,
        resume_job: str = "",
        seed: int = 202627,
        deadline_ts: float = 0.0,
        canary: bool = False,
        gen_jobs: str = "",
        pairs: str = "",
        workers: int = 8,
        repo_id: str = "",
        compile_job: str = "",
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        shared_ple_mode: str = "per_tier",
        include_mmproj: bool = True,
        readme_file: str = "",
        figures_dir: str = "",
        extra_ggufs: str = "",
        commit_message: str = "",
    ) -> None:
        eff_cap = float(budget_cap) if float(budget_cap) > 0.0 else None
        if dry_run:
            rep = _dry_run_report(
                stage=stage,
                job=job,
                budget_cap=eff_cap,
                ledger_path=ledger or None,
                cache_dir=cache_dir,
                prompts_dir=prompts_dir,
                lcb_release=lcb_release,
                pair_name=pair_name,
                model_a_label=model_a_label,
                model_a_shard1=model_a_shard1 or "/results/e27_compile40_multi_v1/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
                model_a_shard2=model_a_shard2,
                model_b_label=model_b_label,
                model_b_shard1=model_b_shard1 or f"{cache_dir}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                model_b_shard2=model_b_shard2,
                suites=suites,
                evalplus_n=evalplus_n,
                lcb_n=lcb_n,
                ifeval_n=ifeval_n,
                reasoning_effort=reasoning_effort,
                parallel=parallel,
                slot_ctx=slot_ctx,
                ctx_size=ctx_size,
                top_k=top_k,
                resume_job=resume_job,
                seed=seed,
                canary=canary,
                gen_jobs=gen_jobs or "e27_dual_iq2xxs_v1",
                pairs=pairs,
                workers=workers,
                repo_id=repo_id or "nagisanzenin/Qwen4-35B-A3B-Nagi-E27-GGUF",
                compile_job=compile_job or "e27_compile40_multi_v1",
                tiers=tiers,
                shared_ple_mode=shared_ple_mode,
                include_mmproj=include_mmproj,
                readme_file=readme_file,
                figures_dir=figures_dir,
                extra_ggufs=extra_ggufs,
            )
            print(json.dumps(rep, indent=2), flush=True)
            if not rep["bundle_valid"]:
                raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")
            return

        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid --stage {stage!r}; expected one of {VALID_STAGES}")
        _validate_job_id(job, "--job")
        validate_budget_and_ledger(
            stage=stage, job=job, budget_cap=eff_cap, ledger_path=ledger or None, dry_run=False
        )

        if stage == "prep_prompts":
            b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
            res = run_stage_prep_prompts.remote(
                job=job,
                bundle_b64=b64,
                prompts_dir=prompts_dir,
                lcb_release=lcb_release,
                seed=seed,
                force_rebuild=force_rebuild,
            )
        elif stage == "dual_gen":
            if not model_a_shard1 or not model_b_shard1:
                raise ValueError("--model-a-shard1 and --model-b-shard1 are required for --stage dual_gen")
            b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
            res = run_stage_dual_gen.remote(
                job=job,
                bundle_b64=b64,
                pair_name=pair_name,
                model_a_label=model_a_label,
                model_a_shard1=model_a_shard1,
                model_a_shard2=model_a_shard2,
                model_b_label=model_b_label,
                model_b_shard1=model_b_shard1,
                model_b_shard2=model_b_shard2,
                prompts_dir=prompts_dir,
                suites=suites,
                evalplus_n=evalplus_n,
                lcb_n=lcb_n,
                ifeval_n=ifeval_n,
                reasoning_effort=reasoning_effort,
                parallel=parallel,
                slot_ctx=slot_ctx,
                ctx_size=ctx_size,
                top_k=top_k,
                resume_job=resume_job,
                seed_base=seed,
                deadline_ts=deadline_ts,
                canary=canary,
            )
        elif stage == "cpu_grade":
            if not gen_jobs.strip():
                raise ValueError("--gen-jobs is required for --stage cpu_grade")
            b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
            res = run_stage_cpu_grade.remote(
                job=job,
                bundle_b64=b64,
                gen_jobs=gen_jobs,
                prompts_dir=prompts_dir,
                pairs=pairs,
                workers=workers,
            )
        else:
            if not repo_id.strip():
                raise ValueError("--repo-id is required for --stage hf_upload")
            if not os.environ.get("HF_TOKEN", "").strip():
                raise ValueError("Live --stage hf_upload REFUSED at $0.00: export HF_TOKEN in local env first")
            tier_list = _parse_tiers(tiers)
            plan = _build_hf_upload_plan(
                repo_id=repo_id,
                compile_job=compile_job,
                tiers=tier_list,
                cache_dir=cache_dir,
                shared_ple_mode=shared_ple_mode,
                include_mmproj=include_mmproj,
                readme_file=readme_file,
                figures_dir=figures_dir,
                extra_ggufs=extra_ggufs,
            )
            readme_text = Path(readme_file).read_text(encoding="utf-8") if readme_file else ""
            assets_map: Dict[str, bytes] = {}
            if figures_dir:
                fdir = Path(figures_dir)
                if not fdir.is_dir():
                    raise FileNotFoundError(f"Missing --figures-dir: {fdir}")
                for ext in ("*.png", "*.svg", "*.webp", "*.jpg"):
                    for p in sorted(fdir.glob(ext)):
                        assets_map[f"assets/{p.name}"] = p.read_bytes()
            res = run_stage_hf_upload.remote(
                job=job,
                repo_id=repo_id,
                gguf_uploads=plan["gguf_uploads"],
                readme_text=readme_text,
                assets_map=assets_map or None,
                commit_message=commit_message,
            )
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="E27 Dual-Packed Promo Benchmark & HF Release Upload Orchestrator (supports local --dry-run)"
    )
    p.add_argument("--stage", choices=VALID_STAGES, default="prep_prompts")
    p.add_argument("--job", type=str, default="e27_promo_dryrun")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--budget-cap", type=float, default=None)
    p.add_argument("--ledger", type=str, default=None)
    p.add_argument("--cache-dir", type=str, default=CACHE_DIR_DEFAULT)
    p.add_argument("--prompts-dir", type=str, default=PROMPTS_DIR_DEFAULT)
    p.add_argument("--lcb-release", choices=VALID_LCB_RELEASES, default="v6")
    p.add_argument("--force-rebuild", action="store_true")
    # dual_gen flags
    p.add_argument("--pair-name", type=str, default="iq2_xxs_vs_unsloth")
    p.add_argument("--model-a-label", type=str, default="nagi_e27_iq2_xxs")
    p.add_argument(
        "--model-a-shard1",
        type=str,
        default="/results/e27_compile40_multi_v1/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    )
    p.add_argument("--model-a-shard2", type=str, default=f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}")
    p.add_argument("--model-b-label", type=str, default="unsloth_ud_iq2_xxs")
    p.add_argument(
        "--model-b-shard1",
        type=str,
        default=f"{CACHE_DIR_DEFAULT}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    )
    p.add_argument("--model-b-shard2", type=str, default=f"{CACHE_DIR_DEFAULT}/{SHARED_Q4_PLE_RELPATH}")
    p.add_argument("--suites", type=str, default="evalplus,livecodebench,ifeval")
    p.add_argument("--evalplus-n", type=int, default=3)
    p.add_argument("--lcb-n", type=int, default=3)
    p.add_argument("--ifeval-n", type=int, default=1)
    p.add_argument("--reasoning-effort", choices=VALID_REASONING_EFFORTS, default="low")
    p.add_argument("--parallel", type=int, default=48)
    p.add_argument("--slot-ctx", type=int, default=12288)
    p.add_argument("--ctx-size", type=int, default=0, help="Optional raw total -c override (0 = slot_ctx * parallel)")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--resume-job", type=str, default="")
    p.add_argument("--seed", type=int, default=202627)
    p.add_argument("--deadline-ts", type=float, default=0.0)
    p.add_argument("--canary", action="store_true")
    # cpu_grade flags
    p.add_argument("--gen-jobs", type=str, default="e27_dual_iq2xxs_v1")
    p.add_argument("--pairs", type=str, default="")
    p.add_argument("--workers", type=int, default=8)
    # hf_upload flags
    p.add_argument("--repo-id", type=str, default="nagisanzenin/Qwen4-35B-A3B-Nagi-E27-GGUF")
    p.add_argument("--compile-job", type=str, default="e27_compile40_multi_v1")
    p.add_argument("--tiers", type=str, default="iq2_xxs,q2_k_xl,iq4_xs")
    p.add_argument("--shared-ple-mode", choices=VALID_SHARED_PLE_MODES, default="per_tier")
    p.add_argument("--no-mmproj", action="store_true")
    p.add_argument("--readme-file", type=str, default="")
    p.add_argument("--figures-dir", type=str, default="")
    p.add_argument("--extra-ggufs", type=str, default="")
    p.add_argument("--commit-message", type=str, default="")

    args = p.parse_args(argv)
    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_e27_promo_bench.py "
            "--stage <prep_prompts|dual_gen|cpu_grade|hf_upload> --budget-cap <usd> --ledger <ledger.json> "
            "--job <job_id>` (pass `--dry-run` for local $0.00 validation)."
        )

    rep = _dry_run_report(
        stage=args.stage,
        job=args.job,
        budget_cap=args.budget_cap,
        ledger_path=args.ledger,
        cache_dir=args.cache_dir,
        prompts_dir=args.prompts_dir,
        lcb_release=args.lcb_release,
        pair_name=args.pair_name,
        model_a_label=args.model_a_label,
        model_a_shard1=args.model_a_shard1,
        model_a_shard2=args.model_a_shard2,
        model_b_label=args.model_b_label,
        model_b_shard1=args.model_b_shard1,
        model_b_shard2=args.model_b_shard2,
        suites=args.suites,
        evalplus_n=args.evalplus_n,
        lcb_n=args.lcb_n,
        ifeval_n=args.ifeval_n,
        reasoning_effort=args.reasoning_effort,
        parallel=args.parallel,
        slot_ctx=args.slot_ctx,
        ctx_size=args.ctx_size,
        top_k=args.top_k,
        resume_job=args.resume_job,
        seed=args.seed,
        canary=args.canary,
        gen_jobs=args.gen_jobs,
        pairs=args.pairs,
        workers=args.workers,
        repo_id=args.repo_id,
        compile_job=args.compile_job,
        tiers=args.tiers,
        shared_ple_mode=args.shared_ple_mode,
        include_mmproj=not args.no_mmproj,
        readme_file=args.readme_file,
        figures_dir=args.figures_dir,
        extra_ggufs=args.extra_ggufs,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["bundle_valid"]:
        raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")


if __name__ == "__main__":
    cli_main()
