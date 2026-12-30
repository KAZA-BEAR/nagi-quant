"""Detached, Server-Bounded Modal Orchestrator for `E27` Single-Tier & Multi-Tier Compilation & Verification.

- Reuses the exact byte-for-byte cached `spin_image` from `modal_e26_qwen4_canary.py` (`0s` rebuild!).
- Enforces strict server-side bounds (`retries=0`, `max_containers=1`, `single_use_containers=True`,
  `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`, replay guard `/results/<job>`,
  process-group `SIGTERM -> SIGKILL` deadline `work_s`, atomic `compute.json` + `status.json` + `vol.commit()`).
- Zero-idle detached pipeline across all 5 target tiers (`--tier {iq2_xxs,iq2_xs,iq2_s,q2_k_xl,iq4_xs}`):
  Single-tier stages (preserved untouched):
    * `canary6`        : 6-layer anchored 2-pass Schur-CDQ + monotone fallback + 40L 5-domain KL (`<= 10 min` H200)
    * `compile40`      : 40-layer deployed-stream single-shot compile + 40L KKT DP + `64 MB`-slab Shard-1 export
    * `eval_kl`        : Full 40-layer 5-domain holdout BF16 KL & tail verification on exported Shard-1 GGUF
    * `bench_llamacpp` : Stock `/app/llama-server` runtime & zero-loop verification
  Multi-tier batch stages:
    * `cache_baselines`: CPU `8c/32G` fast NVMe `/tmp/e27_dl` + `64 MiB`-slab cache of Unsloth `Q2_K_XL` / `IQ4_XS` /
                         shared `10.73 GiB` Q4 PLE Shard-2 / `mmproj-BF16` + ISTA `IQ2_S` / `IQ3_XXS`
    * `canary6_multi`  : Shared-Hessian multi-tier 6L canary across `--tiers` (`H200`, `4c/64G`)
    * `compile40_multi`: Shared-Hessian multi-tier 40L compile + `/results/<job>/ggufs` export with `--resume-job`
    * `eval_kl_batch`  : Single-container 8-model (`3` Nagi + `3` Unsloth + `2` ISTA) 40L 5-domain BF16 KL eval
    * `ppl_batch`      : Single-container 8-model sequential `/app/llama-perplexity` full WT2 PPL + WT2/C4 64c KLD
- Integrates `ledger.py` additive hardware cost quoting & `--budget-cap` fail-closed pre-flight guard.
- Supports local `--dry-run` (`$0.00` cloud spend, zero Modal auth or network calls required).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "nagi-e27-qwen4-single-shot"
VOLUME_NAME = "unilut3-results"

CACHE_DIR_DEFAULT = "/results/cache/qwen4_35b"
HF_GGUF_REPO_DEFAULT = "unsloth/Qwen4-35B-A3B-GGUF"
HF_ISTA_REPO_DEFAULT = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
HF_MODEL_ID_DEFAULT = "Qwen/Qwen4-35B-A3B"

SHARED_Q4_PLE_SHARD2_RELPATH = "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SHARED_Q4_PLE_SHARD2_BYTES = 11_520_258_240
SHARED_Q8_PLE_SHARD2_RELPATH = "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
MMPROJ_BF16_RELPATH = "mmproj-BF16.gguf"
MMPROJ_BF16_BYTES = 902_822_144

SINGLE_TIER_STAGES = ("canary6", "compile40", "eval_kl", "bench_llamacpp")
MULTI_TIER_STAGES = ("cache_baselines", "canary6_multi", "compile40_multi", "eval_kl_batch", "ppl_batch")
VALID_STAGES = SINGLE_TIER_STAGES + MULTI_TIER_STAGES
VALID_TIERS = ("iq2_xxs", "iq2_xs", "iq2_s", "q2_k_xl", "iq4_xs")
DEFAULT_MULTI_TIERS = ("iq2_xxs", "q2_k_xl", "iq4_xs")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

TIER_SHARD1_RELPATHS: Dict[str, str] = {
    "iq2_xxs": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
    "q2_k_xl": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
    "iq4_xs": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
}

TIER_EXACT_BYTES: Dict[str, int] = {
    "iq2_xxs": 12_396_617_824,
    "iq2_xs": 12_999_819_360,
    "iq2_s": 14_020_075_616,
    "q2_k_xl": 16_161_538_144,
    "iq4_xs": 20_516_282_464,
}

TIER_OUTPUT_FILENAMES: Dict[str, str] = {
    "iq2_xxs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "Qwen4-35B-A3B-Nagi-E27-IQ2_S-00001-of-00002.gguf",
    "q2_k_xl": "Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf",
    "iq4_xs": "Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf",
}

ISTA_BASELINE_SPECS: List[Dict[str, Any]] = [
    {
        "label": "ista_gsq_rco_iq2_s",
        "repo_id": HF_ISTA_REPO_DEFAULT,
        "hf_filename": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "cache_relpath": "ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "exact_bytes": 13_386_391_840,
        "ple_relpath": SHARED_Q8_PLE_SHARD2_RELPATH,
    },
    {
        "label": "ista_gsq_rco_iq3_xxs",
        "repo_id": HF_ISTA_REPO_DEFAULT,
        "hf_filename": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "cache_relpath": "ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "exact_bytes": 15_537_914_144,
        "ple_relpath": SHARED_Q8_PLE_SHARD2_RELPATH,
    },
]

# Ordered smallest -> largest for fast throughput verification during `cache_baselines`
CACHE_BASELINES_MANIFEST: List[Dict[str, Any]] = [
    {
        "label": "mmproj_bf16",
        "repo_id": HF_GGUF_REPO_DEFAULT,
        "hf_filename": MMPROJ_BF16_RELPATH,
        "cache_relpath": MMPROJ_BF16_RELPATH,
        "exact_bytes": MMPROJ_BF16_BYTES,
    },
    {
        "label": "unsloth_shared_q4_ple_shard2",
        "repo_id": HF_GGUF_REPO_DEFAULT,
        "hf_filename": SHARED_Q4_PLE_SHARD2_RELPATH,
        "cache_relpath": SHARED_Q4_PLE_SHARD2_RELPATH,
        "exact_bytes": SHARED_Q4_PLE_SHARD2_BYTES,
    },
    {
        "label": "ista_iq2_s_shard1",
        "repo_id": HF_ISTA_REPO_DEFAULT,
        "hf_filename": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "cache_relpath": "ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "exact_bytes": 13_386_391_840,
    },
    {
        "label": "ista_iq3_xxs_shard1",
        "repo_id": HF_ISTA_REPO_DEFAULT,
        "hf_filename": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "cache_relpath": "ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "exact_bytes": 15_537_914_144,
    },
    {
        "label": "unsloth_q2_k_xl_shard1",
        "repo_id": HF_GGUF_REPO_DEFAULT,
        "hf_filename": TIER_SHARD1_RELPATHS["q2_k_xl"],
        "cache_relpath": TIER_SHARD1_RELPATHS["q2_k_xl"],
        "exact_bytes": TIER_EXACT_BYTES["q2_k_xl"],
    },
    {
        "label": "unsloth_iq4_xs_shard1",
        "repo_id": HF_GGUF_REPO_DEFAULT,
        "hf_filename": TIER_SHARD1_RELPATHS["iq4_xs"],
        "cache_relpath": TIER_SHARD1_RELPATHS["iq4_xs"],
        "exact_bytes": TIER_EXACT_BYTES["iq4_xs"],
    },
]

BUNDLE_ITEMS: List[str] = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/qwen4_cal_builder.py",
    "src/nagi_quant/qwen4_moe_canary.py",
    "src/nagi_quant/qwen4_e27_compiler.py",
]

# Server-side container bounds per stage (zero-idle, single-use, retries=0, max_containers=1, timeout_s >= work_s + 240)
STAGE_BOUNDS: Dict[str, Dict[str, Any]] = {
    "canary6": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 840,
        "deadline_offset_s": 780,
        "timeout_s": 1140,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "compile40": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 3300,
        "deadline_offset_s": 3150,
        "timeout_s": 3600,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "eval_kl": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 720,
        "deadline_offset_s": 660,
        "timeout_s": 1020,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "bench_llamacpp": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 720,
        "deadline_offset_s": 660,
        "timeout_s": 1020,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "cache_baselines": {
        "gpu": None,
        "cpu": 8.0,
        "cpu_burst": 8.0,
        "memory_mb": 32768,
        "memory_gib": 32,
        "work_s": 720,
        "deadline_offset_s": 660,
        "timeout_s": 960,
        "startup_timeout_s": 240,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "canary6_multi": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 960,
        "deadline_offset_s": 900,
        "timeout_s": 1260,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "compile40_multi": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 3900,
        "deadline_offset_s": 3750,
        "timeout_s": 4200,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "eval_kl_batch": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 1200,
        "deadline_offset_s": 1140,
        "timeout_s": 1500,
        "startup_timeout_s": 180,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "ppl_batch": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 1600,
        "deadline_offset_s": 1510,
        "timeout_s": 1900,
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
        f"--ledger {ledger_path or 'runs/ledger_e27.json'} --job {job} "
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


def _parse_tiers_csv(tiers_csv: str) -> List[str]:
    out = [t.strip().lower() for t in str(tiers_csv).split(",") if t.strip()]
    if not out:
        raise ValueError("--tiers must specify at least one valid tier")
    for t in out:
        if t not in VALID_TIERS:
            raise ValueError(f"Invalid tier {t!r} in --tiers; expected subset of {VALID_TIERS}")
    return list(dict.fromkeys(out))


def build_competitor_shard1_map(cache_dir: str, tiers: Sequence[str]) -> Dict[str, str]:
    """Map each requested tier to its cached Unsloth competitor Shard-1 GGUF path."""
    return {t: f"{cache_dir}/{TIER_SHARD1_RELPATHS[t]}" for t in tiers}


def build_e27_8model_roster(
    compile_job: str,
    cache_dir: str = CACHE_DIR_DEFAULT,
    tiers: Sequence[str] = DEFAULT_MULTI_TIERS,
) -> List[Dict[str, Any]]:
    """Build deterministic 8-model roster (`3` Nagi + `3` Unsloth + `2` ISTA) with exact Shard-1 & Shard-2 PLE paths."""
    if not _JOB_ID_RE.match(compile_job):
        raise ValueError(f"Invalid --compile-job {compile_job!r}: must match {_JOB_ID_RE.pattern}")
    q4_ple = f"{cache_dir}/{SHARED_Q4_PLE_SHARD2_RELPATH}"
    q8_ple = f"{cache_dir}/{SHARED_Q8_PLE_SHARD2_RELPATH}"
    roster: List[Dict[str, Any]] = []
    for t in tiers:
        roster.append(
            {
                "label": f"nagi_e27_{t}",
                "family": "nagi_e27",
                "tier": t,
                "shard1": f"/results/{compile_job}/ggufs/{TIER_OUTPUT_FILENAMES[t]}",
                "shard2_ple": q4_ple,
                "ple_kind": "q4_shared_10p73gib",
                "max_shard1_bytes": int(TIER_EXACT_BYTES[t]),
            }
        )
    for t in tiers:
        roster.append(
            {
                "label": f"unsloth_ud_{t}",
                "family": "unsloth",
                "tier": t,
                "shard1": f"{cache_dir}/{TIER_SHARD1_RELPATHS[t]}",
                "shard2_ple": q4_ple,
                "ple_kind": "q4_shared_10p73gib",
                "exact_shard1_bytes": int(TIER_EXACT_BYTES[t]),
            }
        )
    for spec in ISTA_BASELINE_SPECS:
        roster.append(
            {
                "label": spec["label"],
                "family": "ista_gsq_rco",
                "tier": spec["label"].replace("ista_gsq_rco_", ""),
                "shard1": f"{cache_dir}/{spec['cache_relpath']}",
                "shard2_ple": q8_ple,
                "ple_kind": "q8_0_20p27gib",
                "exact_shard1_bytes": int(spec["exact_bytes"]),
            }
        )
    return roster


def _parse_llama_perplexity_output(text: str) -> Dict[str, Any]:
    """Parse upstream `llama-perplexity` PPL and `--kl-divergence` metrics (matches `crown5_eval.py`)."""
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


def _project_multi_stage_hw(
    stage: str,
    *,
    tiers: Sequence[str],
    n_canary_layers: int = 6,
    cdq_passes: int = 2,
) -> Dict[str, Any]:
    """Hardware VRAM/RAM/timing projection for the 5 multi-tier batch stages."""
    n_t = max(1, len(tiers))
    if stage == "cache_baselines":
        tot_gib = round(sum(int(x["exact_bytes"]) for x in CACHE_BASELINES_MANIFEST) / (1024.0 ** 3), 2)
        return {
            "stage": stage,
            "tiers": list(tiers),
            "total_download_gib": tot_gib,
            "estimated_wall_s": 360.0,
            "estimated_wall_min": 6.0,
            "peak_vram_gib": 0.0,
            "peak_cpu_ram_gib": 2.4,
            "container_cpu_ram_gib": 32.0,
            "fits_vram_cap_115_gib": True,
            "fits_cpu_ram_cap_45_gib": True,
        }
    if stage == "canary6_multi":
        est_wall_s = round(185.0 + n_t * (int(n_canary_layers) * (8.5 + 3.5 * max(cdq_passes, 1)) + 54.0), 1)
        return {
            "stage": stage,
            "tiers": list(tiers),
            "cdq_passes": int(cdq_passes),
            "estimated_wall_s": est_wall_s,
            "estimated_wall_min": round(est_wall_s / 60.0, 2),
            "peak_vram_gib": 98.5,
            "vram_cap_gib": 115.0,
            "h200_total_vram_gib": 141.0,
            "fits_vram_cap_115_gib": True,
            "peak_cpu_ram_gib": 16.5,
            "cpu_ram_cap_gib": 45.0,
            "container_cpu_ram_gib": 64.0,
            "fits_cpu_ram_cap_45_gib": True,
        }
    if stage == "compile40_multi":
        # Shared Hessian per layer across N tiers: 1x forward/Hessian (~6s/L) + N x CDQ (~11s/L/tier) + N x export
        per_layer_s = 6.0 + n_t * (4.2 * max(cdq_passes, 1) + 4.0)
        est_wall_s = round(35.0 + 40.0 * per_layer_s + n_t * 95.0, 1)
        peak_cpu = round(14.5 + 1.5 * n_t, 2)
        return {
            "stage": stage,
            "tiers": list(tiers),
            "cdq_passes": int(cdq_passes),
            "estimated_wall_s": est_wall_s,
            "estimated_wall_min": round(est_wall_s / 60.0, 2),
            "peak_vram_gib": 16.8,
            "vram_cap_gib": 115.0,
            "h200_total_vram_gib": 141.0,
            "fits_vram_cap_115_gib": True,
            "peak_cpu_ram_gib": peak_cpu,
            "cpu_ram_cap_gib": 45.0,
            "container_cpu_ram_gib": 64.0,
            "fits_cpu_ram_cap_45_gib": peak_cpu < 45.0,
        }
    if stage == "eval_kl_batch":
        n_models = 2 * n_t + len(ISTA_BASELINE_SPECS)
        est_wall_s = round(120.0 + n_models * 65.0, 1)
        return {
            "stage": stage,
            "n_models": n_models,
            "estimated_wall_s": est_wall_s,
            "estimated_wall_min": round(est_wall_s / 60.0, 2),
            "peak_vram_gib": 71.5,
            "vram_cap_gib": 115.0,
            "h200_total_vram_gib": 141.0,
            "fits_vram_cap_115_gib": True,
            "peak_cpu_ram_gib": 10.5,
            "cpu_ram_cap_gib": 45.0,
            "container_cpu_ram_gib": 64.0,
            "fits_cpu_ram_cap_45_gib": True,
        }
    if stage == "ppl_batch":
        n_models = 2 * n_t + len(ISTA_BASELINE_SPECS)
        est_wall_s = round(150.0 + n_models * 135.0, 1)
        return {
            "stage": stage,
            "n_models": n_models,
            "estimated_wall_s": est_wall_s,
            "estimated_wall_min": round(est_wall_s / 60.0, 2),
            "peak_vram_gib": 48.0,
            "vram_cap_gib": 115.0,
            "h200_total_vram_gib": 141.0,
            "fits_vram_cap_115_gib": True,
            "peak_cpu_ram_gib": 26.0,
            "cpu_ram_cap_gib": 45.0,
            "container_cpu_ram_gib": 64.0,
            "fits_cpu_ram_cap_45_gib": True,
        }
    raise ValueError(f"Unknown multi-tier stage: {stage!r}")


def _validate_inputs(
    stage: str,
    tier: str,
    job: str,
    resume_job: str = "",
    cdq_passes: int = 2,
    router_lambda: float = 0.0,
    tiers_csv: str = "",
) -> None:
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid --stage {stage!r}; expected one of {VALID_STAGES}")
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid --tier {tier!r}; expected one of {VALID_TIERS}")
    if tiers_csv:
        _parse_tiers_csv(tiers_csv)
    if not _JOB_ID_RE.match(job):
        raise ValueError(f"Invalid --job {job!r}: must match {_JOB_ID_RE.pattern}")
    if resume_job:
        if not _JOB_ID_RE.match(resume_job):
            raise ValueError(f"Invalid --resume-job {resume_job!r}")
        if resume_job == job:
            raise ValueError("--resume-job must differ from --job (never reuse a Modal job id)")
    if int(cdq_passes) < 0:
        raise ValueError(f"--cdq-passes must be >= 0, got {cdq_passes}")
    if float(router_lambda) < 0.0:
        raise ValueError(f"--router-lambda must be >= 0.0, got {router_lambda}")


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            p = repo_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing required bundle item: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def _dry_run_report(
    *,
    stage: str = "compile40",
    tier: str = "iq2_xxs",
    tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
    job: str = "e27_qwen4_dryrun",
    cache_dir: str = CACHE_DIR_DEFAULT,
    canary_layers: str = "3,4,12,20,31,38",
    cdq_passes: int = 2,
    router_lambda: float = 0.0,
    budget_cap: Optional[float] = None,
    ledger_path: Optional[str] = None,
    resume_job: str = "",
    compile_job: str = "",
    kld_chunks: int = 64,
    kld_ref: str = "auto",
    prep_dir: str = "/results/crown5_prep_v1",
    seed: int = 202627,
) -> Dict[str, Any]:
    _validate_inputs(
        stage,
        tier,
        job,
        resume_job=resume_job,
        cdq_passes=cdq_passes,
        router_lambda=router_lambda,
        tiers_csv=tiers if stage in MULTI_TIER_STAGES else "",
    )
    budget_info = validate_budget_and_ledger(
        stage=stage, job=job, budget_cap=budget_cap, ledger_path=ledger_path, dry_run=True
    )

    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from nagi_quant import qwen4_cal_builder as cal_mod
    from nagi_quant.qwen4_e27_compiler import (
        LAW33_DEFAULT_ROUTER_LAMBDA,
        LAW34_WNORMSORT_MIN_CV,
        QWEN4_TIER_SPECS,
        project_e27_timing_and_memory,
        solve_qwen4_40l_kkt_plan,
    )

    missing_items = [rel for rel in BUNDLE_ITEMS if not (REPO_ROOT / rel).exists()]
    bundle_bytes = len(_build_bundle(REPO_ROOT)) if not missing_items else None
    c_layers = [int(x) for x in canary_layers.split(",") if x.strip()]
    bounds = dict(STAGE_BOUNDS[stage])
    bounds["replay_guard_path"] = f"/results/{job}"

    if stage in SINGLE_TIER_STAGES:
        hw_proj = project_e27_timing_and_memory(
            stage=stage,
            tier=tier if tier in QWEN4_TIER_SPECS else "iq2_xxs",
            n_cal=cal_mod.DEFAULT_N_CAL,
            n_val=cal_mod.DEFAULT_N_VAL,
            seq_len=cal_mod.DEFAULT_SEQ_LEN,
            n_canary_layers=max(1, len(c_layers)),
            cdq_passes=cdq_passes,
        )
        assert hw_proj["fits_vram_cap_115_gib"], f"VRAM projection {hw_proj['peak_vram_gib']} >= 115 GiB!"
        assert hw_proj["fits_cpu_ram_cap_45_gib"], f"CPU RAM projection {hw_proj['peak_cpu_ram_gib']} >= 45 GiB!"

        if tier in QWEN4_TIER_SPECS:
            kkt_audit = solve_qwen4_40l_kkt_plan(tier=tier)
            assert kkt_audit["extra_bytes_vs_target"] <= 0
            tier_spec = QWEN4_TIER_SPECS[tier]
            tier_spec_block = {
                "competitor_label": tier_spec["competitor_label"],
                "competitor_shard1_relpath": TIER_SHARD1_RELPATHS[tier],
                "target_shard1_bytes": tier_spec["exact_shard1_bytes"],
                "target_shard1_gib": round(tier_spec["exact_shard1_bytes"] / (1024.0 ** 3), 6),
                "output_shard1_filename": TIER_OUTPUT_FILENAMES[tier],
            }
            kkt_preview_block = {
                "exact_dp_optimal": kkt_audit["exact_dp_optimal"],
                "target_shard1_bytes": kkt_audit["target_shard1_bytes"],
                "planned_shard1_bytes": kkt_audit["total_shard1_bytes"],
                "extra_bytes_vs_target": kkt_audit["extra_bytes_vs_target"],
                "distortion_ratio_vs_flat": round(kkt_audit["distortion_ratio_vs_flat"], 6),
                "n_upgrades": kkt_audit["n_upgrades"],
                "n_downgrades": kkt_audit["n_downgrades"],
            }
        else:
            tier_spec_block = {
                "competitor_label": f"unsloth/Qwen4-35B-A3B-GGUF:UD-{tier.upper()}",
                "competitor_shard1_relpath": TIER_SHARD1_RELPATHS[tier],
                "target_shard1_bytes": TIER_EXACT_BYTES[tier],
                "target_shard1_gib": round(TIER_EXACT_BYTES[tier] / (1024.0 ** 3), 6),
                "output_shard1_filename": TIER_OUTPUT_FILENAMES[tier],
            }
            kkt_preview_block = {
                "exact_dp_optimal": None,
                "pending_compiler_tier_spec": True,
                "target_shard1_bytes": TIER_EXACT_BYTES[tier],
                "extra_bytes_vs_target": 0,
            }

        return {
            "status": "dry_run_ok" if not missing_items else "dry_run_missing_bundle_items",
            "modal_app": APP_NAME,
            "modal_volume": VOLUME_NAME,
            "stage": stage,
            "tier": tier,
            "job": job,
            "resume_job": resume_job or None,
            "bundle_valid": len(missing_items) == 0,
            "missing_bundle_items": missing_items,
            "bundle_files": list(BUNDLE_ITEMS),
            "bundle_gz_bytes": bundle_bytes,
            "boundary_laws": {
                "law33_router_lambda_default": LAW33_DEFAULT_ROUTER_LAMBDA,
                "law33_router_lambda_active": float(router_lambda),
                "law34_wnormsort_min_cv": LAW34_WNORMSORT_MIN_CV,
            },
            "tier_spec": tier_spec_block,
            "kkt_40l_plan_preview": kkt_preview_block,
            "budget_guard": budget_info,
            "server_bounds": bounds,
            "hardware_and_timing_projection": hw_proj,
            "paths": {
                "cache_dir": cache_dir,
                "bf16_shard1": f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                "bf16_shard2": f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                "ple_q8_gguf": f"{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
                "competitor_shard1": f"{cache_dir}/{TIER_SHARD1_RELPATHS[tier]}",
                "imatrix_path": f"{cache_dir}/imatrix_unsloth.gguf_file",
                "cal_pt": f"{cache_dir}/e26_cal_v1.pt",
                "out_dir": f"/results/{job}",
                "seed": int(seed),
            },
        }

    # Multi-tier stages (`cache_baselines`, `canary6_multi`, `compile40_multi`, `eval_kl_batch`, `ppl_batch`)
    tier_list = _parse_tiers_csv(tiers)
    tiers_csv = ",".join(tier_list)
    eff_compile_job = compile_job or "e27_compile40_multi_v1"
    hw_proj = _project_multi_stage_hw(
        stage, tiers=tier_list, n_canary_layers=max(1, len(c_layers)), cdq_passes=cdq_passes
    )
    assert hw_proj["fits_vram_cap_115_gib"], f"VRAM projection {hw_proj['peak_vram_gib']} >= 115 GiB!"
    assert hw_proj["fits_cpu_ram_cap_45_gib"], f"CPU RAM projection {hw_proj['peak_cpu_ram_gib']} >= 45 GiB!"

    multi_plan: Dict[str, Any]
    if stage == "cache_baselines":
        multi_plan = {
            "env_before_hf_import": {"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_XET": "1"},
            "nvme_stage_dir": "/tmp/e27_dl",
            "slab_copy_bytes": 64 * 1024 * 1024,
            "cache_dir": cache_dir,
            "files": [
                {
                    "label": x["label"],
                    "repo_id": x["repo_id"],
                    "hf_filename": x["hf_filename"],
                    "dest_path": f"{cache_dir}/{x['cache_relpath']}",
                    "exact_bytes": x["exact_bytes"],
                    "gib": round(int(x["exact_bytes"]) / (1024.0 ** 3), 4),
                }
                for x in CACHE_BASELINES_MANIFEST
            ],
            "total_bytes": sum(int(x["exact_bytes"]) for x in CACHE_BASELINES_MANIFEST),
            "output_summary": f"/results/{job}/cache_baselines_summary.json",
        }
    elif stage in ("canary6_multi", "compile40_multi"):
        comp_map = build_competitor_shard1_map(cache_dir, tier_list)
        kkt_by_tier: Dict[str, Any] = {}
        for t in tier_list:
            if t in QWEN4_TIER_SPECS:
                ka = solve_qwen4_40l_kkt_plan(tier=t)
                kkt_by_tier[t] = {
                    "target_shard1_bytes": ka["target_shard1_bytes"],
                    "planned_shard1_bytes": ka["total_shard1_bytes"],
                    "extra_bytes_vs_target": ka["extra_bytes_vs_target"],
                }
            else:
                kkt_by_tier[t] = {
                    "pending_compiler_tier_spec": True,
                    "target_shard1_bytes": TIER_EXACT_BYTES[t],
                    "extra_bytes_vs_target": 0,
                }
        multi_plan = {
            "compiler_mode": stage,
            "tiers": tier_list,
            "competitor_shard1_map": comp_map,
            "kkt_preview_by_tier": kkt_by_tier,
            "output_gguf_dir": f"/results/{job}/ggufs" if stage == "compile40_multi" else None,
            "output_ggufs": (
                {t: f"/results/{job}/ggufs/{TIER_OUTPUT_FILENAMES[t]}" for t in tier_list}
                if stage == "compile40_multi"
                else None
            ),
            "resume_dir": f"/results/{resume_job}/checkpoints" if (stage == "compile40_multi" and resume_job) else None,
            "output_summary": f"/results/{job}/e27_{stage}_summary.json",
        }
    elif stage == "eval_kl_batch":
        roster = build_e27_8model_roster(eff_compile_job, cache_dir=cache_dir, tiers=tier_list)
        models_list = [{"label": m["label"], "shard1_gguf": m["shard1"]} for m in roster]
        multi_plan = {
            "compiler_mode": "eval_kl_batch",
            "compile_job": eff_compile_job,
            "n_models": len(roster),
            "models_json": models_list,
            "roster": roster,
            "output_summary": f"/results/{job}/eval_kl_batch_summary.json",
        }
    else:
        roster = build_e27_8model_roster(eff_compile_job, cache_dir=cache_dir, tiers=tier_list)
        multi_plan = {
            "compile_job": eff_compile_job,
            "n_models": len(roster),
            "corpora_cache_dir": f"{cache_dir}/eval_corpora",
            "reuse_prep_dir": prep_dir,
            "kld_chunks": int(kld_chunks),
            "kld_ref_mode": kld_ref,
            "symlink_stage_prefix": "/tmp/e27_ppl_shards_",
            "zero_results_mutation": True,
            "roster": roster,
            "output_summary": f"/results/{job}/ppl_batch_summary.json",
        }

    return {
        "status": "dry_run_ok" if not missing_items else "dry_run_missing_bundle_items",
        "modal_app": APP_NAME,
        "modal_volume": VOLUME_NAME,
        "stage": stage,
        "tiers": tier_list,
        "tiers_csv": tiers_csv,
        "job": job,
        "resume_job": resume_job or None,
        "bundle_valid": len(missing_items) == 0,
        "missing_bundle_items": missing_items,
        "bundle_files": list(BUNDLE_ITEMS),
        "bundle_gz_bytes": bundle_bytes,
        "boundary_laws": {
            "law33_router_lambda_default": LAW33_DEFAULT_ROUTER_LAMBDA,
            "law33_router_lambda_active": float(router_lambda),
            "law34_wnormsort_min_cv": LAW34_WNORMSORT_MIN_CV,
        },
        "budget_guard": budget_info,
        "server_bounds": bounds,
        "hardware_and_timing_projection": hw_proj,
        "multi_stage_plan": multi_plan,
        "paths": {
            "cache_dir": cache_dir,
            "bf16_shard1": f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "bf16_shard2": f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
            "ple_q8_gguf": f"{cache_dir}/{SHARED_Q8_PLE_SHARD2_RELPATH}",
            "ple_q4_gguf": f"{cache_dir}/{SHARED_Q4_PLE_SHARD2_RELPATH}",
            "imatrix_path": f"{cache_dir}/imatrix_unsloth.gguf_file",
            "cal_pt": f"{cache_dir}/e26_cal_v1.pt",
            "out_dir": f"/results/{job}",
            "seed": int(seed),
        },
    }


def _compute_remaining_stage_budgets(
    stage: str,
    t_entry: float,
    *,
    now_ts: Optional[float] = None,
    cleanup_margin_s: int = 90,
) -> Dict[str, int]:
    """Compute container-entry-relative `rem_work_s` & `deadline_ts` so pre-work downloads NEVER overrun Modal `timeout_s`."""
    now = float(now_ts) if now_ts is not None else time.time()
    bounds = STAGE_BOUNDS[stage]
    elapsed_prep = max(0.0, now - float(t_entry))
    hard_cap_s = max(180.0, float(bounds["timeout_s"]) - float(cleanup_margin_s) - elapsed_prep)
    rem_work_s = max(120, min(int(bounds["work_s"]), int(hard_cap_s)))
    guard_margin = int(bounds["work_s"]) - int(bounds["deadline_offset_s"])
    deadline_ts = int(now) + max(60, rem_work_s - max(45, guard_margin))
    return {"rem_work_s": rem_work_s, "deadline_ts": deadline_ts, "elapsed_prep_s": int(round(elapsed_prep))}


def _stream_competitor_shard1_to_cache(
    cache_dir: str,
    tier: str,
    *,
    hf_repo: str = HF_GGUF_REPO_DEFAULT,
    stream_fetcher: Optional[Any] = None,
    commit_cb: Optional[Any] = None,
) -> str:
    """Verify exact `TIER_EXACT_BYTES[tier]` on `/results/cache` or stream directly to `.gguf.part` (`0` `/tmp` double-copy)."""
    rel = TIER_SHARD1_RELPATHS[tier]
    expected_bytes = int(TIER_EXACT_BYTES[tier])
    dst = Path(cache_dir) / rel
    if dst.exists():
        if int(dst.stat().st_size) == expected_bytes:
            return str(dst)
        os.unlink(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".gguf.part")
    if tmp_dst.exists():
        os.unlink(tmp_dst)

    written = 0
    if stream_fetcher is not None:
        with open(tmp_dst, "wb") as fout:
            for chunk in stream_fetcher(hf_repo, rel):
                if chunk:
                    fout.write(chunk)
                    written += len(chunk)
    else:
        import urllib.request
        from huggingface_hub import build_hf_headers, hf_hub_url

        url = hf_hub_url(repo_id=hf_repo, filename=rel)
        req = urllib.request.Request(url, headers=build_hf_headers())
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dst, "wb") as fout:
            while True:
                buf = resp.read(64 * 1024 * 1024)
                if not buf:
                    break
                fout.write(buf)
                written += len(buf)

    if written != expected_bytes:
        try:
            os.unlink(tmp_dst)
        except OSError:
            pass
        raise RuntimeError(
            f"Downloaded {rel} byte size mismatch: got {written:,} B != expected {expected_bytes:,} B"
        )
    os.replace(tmp_dst, dst)
    if commit_cb is not None:
        commit_cb()
    return str(dst)


try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # Exact byte-for-byte match to modal_e26_qwen4_canary.py `spin_image` -> 0s image rebuild!
    spin_image = (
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
            "mkdir -p /opt/llama_scripts && (test -f /app/convert_hf_to_gguf.py || "
            "curl -fsSL https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py "
            "-o /opt/llama_scripts/convert_hf_to_gguf.py)"
        )
    )

    def _ensure_competitor_shard1_cached(cache_dir: str, tier: str, hf_repo: str = HF_GGUF_REPO_DEFAULT) -> str:
        return _stream_competitor_shard1_to_cache(
            cache_dir, tier, hf_repo=hf_repo, commit_cb=vol.commit
        )

    def _exec_bounded(
        job: str,
        bundle_b64: str,
        cmd: str,
        work_s: int,
        hw_label: str,
    ) -> Dict[str, Any]:
        t0 = time.time()
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)

        root = Path("/root/proj")
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
            tf.extractall(root)

        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HUB_DISABLE_XET": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""),
            "PYTHONPATH": str(root / "src"),
            "HF_HUB_CACHE": "/tmp/hf_hub_cache",
            "OUT": str(out),
        }
        print(f"[{hw_label}] + {cmd}", flush=True)
        proc = subprocess.Popen(cmd, shell=True, cwd=root, env=env, start_new_session=True)
        status: Dict[str, Any] = {"status": "ok"}
        try:
            rc = proc.wait(timeout=work_s)
            if rc != 0:
                status = {"status": "failed", "cmd": cmd, "rc": rc}
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            status = {"status": "deadline", "cmd": cmd}
        finally:
            dt = round(time.time() - t0, 2)
            tmp_c = out / "compute.json.tmp"
            tmp_c.write_text(
                json.dumps({"wall_s": dt, "hardware": hw_label, "work_s": work_s}, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_c, out / "compute.json")
            tmp_s = out / "status.json.tmp"
            tmp_s.write_text(json.dumps(status, indent=2), encoding="utf-8")
            os.replace(tmp_s, out / "status.json")
            vol.commit()
        return status

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1140,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_canary6(
        job: str,
        bundle_b64: str,
        tier: str = "iq2_xxs",
        cache_dir: str = CACHE_DIR_DEFAULT,
        canary_layers: str = "3,4,12,20,31,38",
        cdq_passes: int = 2,
        router_lambda: float = 0.0,
        seed: int = 202627,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        _validate_inputs("canary6", tier, job, cdq_passes=cdq_passes, router_lambda=router_lambda)
        comp_s1 = _ensure_competitor_shard1_cached(cache_dir, tier)
        rem = _compute_remaining_stage_budgets("canary6", t_entry)
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --stage canary6 "
            f"--tier {tier!r} "
            f"--bf16-shard1 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf'!r} "
            f"--bf16-shard2 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf'!r} "
            f"--ple-q8-gguf {f'{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'!r} "
            f"--competitor-shard1 {comp_s1!r} "
            f"--imatrix-path {f'{cache_dir}/imatrix_unsloth.gguf_file'!r} "
            f"--cal-pt {f'{cache_dir}/e26_cal_v1.pt'!r} "
            f"--canary-layers {canary_layers!r} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--router-lambda {float(router_lambda)} "
            f"--deadline-ts {rem['deadline_ts']} "
            f"--seed {int(seed)} "
            "--out-json $OUT/e27_canary6_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label=f"H200-4c-64G-e27-canary6-{tier}"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=3600,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_compile40(
        job: str,
        bundle_b64: str,
        tier: str = "iq2_xxs",
        cache_dir: str = CACHE_DIR_DEFAULT,
        cdq_passes: int = 2,
        router_lambda: float = 0.0,
        resume_job: str = "",
        seed: int = 202627,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        _validate_inputs("compile40", tier, job, resume_job=resume_job, cdq_passes=cdq_passes, router_lambda=router_lambda)
        comp_s1 = _ensure_competitor_shard1_cached(cache_dir, tier)
        rem = _compute_remaining_stage_budgets("compile40", t_entry)
        out_fname = TIER_OUTPUT_FILENAMES[tier]
        resume_flag = f"--resume-dir {f'/results/{resume_job}/checkpoints'!r} " if resume_job else ""
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --stage compile40 "
            f"--tier {tier!r} "
            f"--bf16-shard1 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf'!r} "
            f"--bf16-shard2 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf'!r} "
            f"--ple-q8-gguf {f'{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'!r} "
            f"--competitor-shard1 {comp_s1!r} "
            f"--imatrix-path {f'{cache_dir}/imatrix_unsloth.gguf_file'!r} "
            f"--cal-pt {f'{cache_dir}/e26_cal_v1.pt'!r} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--router-lambda {float(router_lambda)} "
            f"--deadline-ts {rem['deadline_ts']} "
            f"--seed {int(seed)} "
            f"{resume_flag}"
            f"--out-gguf $OUT/{out_fname} "
            "--out-json $OUT/e27_compile40_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label=f"H200-4c-64G-e27-compile40-{tier}"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1020,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_eval_kl(
        job: str,
        bundle_b64: str,
        source_compile_job: str,
        tier: str = "iq2_xxs",
        cache_dir: str = CACHE_DIR_DEFAULT,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        _validate_inputs("eval_kl", tier, job)
        if not _JOB_ID_RE.match(source_compile_job):
            raise ValueError(f"Invalid source_compile_job {source_compile_job!r}")
        comp_s1 = _ensure_competitor_shard1_cached(cache_dir, tier)
        rem = _compute_remaining_stage_budgets("eval_kl", t_entry)
        cand_s1 = f"/results/{source_compile_job}/{TIER_OUTPUT_FILENAMES[tier]}"
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --stage eval_kl "
            f"--tier {tier!r} "
            f"--bf16-shard1 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf'!r} "
            f"--bf16-shard2 {f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf'!r} "
            f"--ple-q8-gguf {f'{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'!r} "
            f"--candidate-shard1 {cand_s1!r} "
            f"--competitor-shard1 {comp_s1!r} "
            f"--cal-pt {f'{cache_dir}/e26_cal_v1.pt'!r} "
            "--out-json $OUT/e27_eval_kl_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label=f"H200-4c-64G-e27-eval-kl-{tier}"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1020,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_bench_llamacpp(
        job: str,
        bundle_b64: str,
        source_compile_job: str,
        tier: str = "iq2_xxs",
        cache_dir: str = CACHE_DIR_DEFAULT,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        _validate_inputs("bench_llamacpp", tier, job)
        if not _JOB_ID_RE.match(source_compile_job):
            raise ValueError(f"Invalid source_compile_job {source_compile_job!r}")
        rem = _compute_remaining_stage_budgets("bench_llamacpp", t_entry)
        cand_s1 = f"/results/{source_compile_job}/{TIER_OUTPUT_FILENAMES[tier]}"
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --stage bench_llamacpp "
            f"--tier {tier!r} "
            f"--candidate-shard1 {cand_s1!r} "
            f"--ple-q8-gguf {f'{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'!r} "
            "--out-json $OUT/e27_bench_llamacpp_summary.json"
        )
        return _exec_bounded(
            job,
            bundle_b64,
            cmd,
            work_s=rem["rem_work_s"],
            hw_label=f"H200-4c-64G-e27-bench-llamacpp-{tier}",
        )

    @app.function(
        image=spin_image,
        gpu=None,
        cpu=8.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=960,
        startup_timeout=240,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_cache_baselines(
        job: str,
        cache_dir: str = CACHE_DIR_DEFAULT,
    ) -> Dict[str, Any]:
        """Fast NVMe `/tmp/e27_dl` + `64 MiB`-slab baseline downloader (sets HF_TRANSFER=1, DISABLE_XET=1 pre-import)."""
        t0 = time.time()
        _validate_inputs("cache_baselines", "iq2_xxs", job)
        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)

        # Must be set BEFORE importing huggingface_hub!
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_HUB_CACHE"] = "/tmp/hf_hub_cache"

        bounds = STAGE_BOUNDS["cache_baselines"]
        work_s = int(bounds["work_s"])
        deadline_ts = t0 + int(bounds["deadline_offset_s"])
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        stale_cache = cdir / ".cache"
        if stale_cache.exists():
            shutil.rmtree(stale_cache, ignore_errors=True)

        stage_root = Path("/tmp/e27_dl")
        stage_root.mkdir(parents=True, exist_ok=True)
        slab_bytes = 64 * 1024 * 1024

        records: List[Dict[str, Any]] = []
        status: Dict[str, Any] = {"status": "ok"}
        try:
            for item in CACHE_BASELINES_MANIFEST:
                label = str(item["label"])
                repo_id = str(item["repo_id"])
                hf_filename = str(item["hf_filename"])
                dst = cdir / str(item["cache_relpath"])
                exp_sz = int(item["exact_bytes"])
                t_f = time.time()

                if dst.exists():
                    cur_sz = int(dst.stat().st_size)
                    if cur_sz == exp_sz:
                        print(f"[cache_baselines] SKIP (exact size {exp_sz:,} B): {dst}", flush=True)
                        records.append({
                            "label": label,
                            "repo_id": repo_id,
                            "hf_filename": hf_filename,
                            "path": str(dst),
                            "expected_bytes": exp_sz,
                            "actual_bytes": cur_sz,
                            "action": "skipped_exact_size",
                            "elapsed_s": round(time.time() - t_f, 2),
                        })
                        continue
                    print(f"[cache_baselines] Removing size-mismatch stale file ({cur_sz:,} != {exp_sz:,}): {dst}", flush=True)
                    os.unlink(dst)

                rem_s = deadline_ts - time.time()
                if rem_s <= 20.0:
                    status = {"status": "deadline", "completed_files": len(records), "total_files": len(CACHE_BASELINES_MANIFEST)}
                    break

                repo_stage = stage_root / re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id)
                repo_stage.mkdir(parents=True, exist_ok=True)
                print(
                    f"[cache_baselines] DOWNLOAD ({exp_sz / (1024**3):.3f} GiB -> /tmp/e27_dl): {repo_id}/{hf_filename}",
                    flush=True,
                )
                dl_script = (
                    "import os, sys; "
                    "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'; "
                    "os.environ['HF_HUB_DISABLE_XET'] = '1'; "
                    "os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'; "
                    "from huggingface_hub import hf_hub_download; "
                    "p = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3]); "
                    "print(p, flush=True)"
                )
                dl_env = {
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "HF_HUB_ENABLE_HF_TRANSFER": "1",
                    "HF_HUB_DISABLE_XET": "1",
                    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                    "HF_HUB_CACHE": "/tmp/hf_hub_cache",
                }
                proc = subprocess.Popen(
                    [sys.executable, "-c", dl_script, repo_id, hf_filename, str(repo_stage)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=dl_env,
                    start_new_session=True,
                )
                try:
                    stdout_s, stderr_s = proc.communicate(timeout=max(30.0, rem_s))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                    status = {"status": "deadline", "active_file": hf_filename, "completed_files": len(records)}
                    break
                if proc.returncode != 0:
                    raise RuntimeError(f"hf_hub_download failed for {repo_id}/{hf_filename} (rc={proc.returncode}): {stderr_s[-1500:]}")

                dl_path = Path(stdout_s.strip().splitlines()[-1])
                t_dl = round(time.time() - t_f, 2)
                act_sz = int(dl_path.stat().st_size)
                if act_sz != exp_sz:
                    try:
                        dl_path.unlink()
                    except OSError:
                        pass
                    raise RuntimeError(
                        f"Downloaded byte mismatch for {repo_id}/{hf_filename}: got {act_sz:,} B != expected {exp_sz:,} B"
                    )
                dl_mbps = round((act_sz / 1e6) / max(t_dl, 0.01), 1)
                print(f"[cache_baselines] NVMe READY ({act_sz:,} B in {t_dl}s, {dl_mbps} MB/s) -> 64 MiB slab copy", flush=True)

                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp_vol = dst.with_suffix(dst.suffix + ".tmp")
                t_cp0 = time.time()
                with open(dl_path, "rb") as fin, open(tmp_vol, "wb") as fout:
                    while True:
                        buf = fin.read(slab_bytes)
                        if not buf:
                            break
                        fout.write(buf)
                os.replace(tmp_vol, dst)
                try:
                    dl_path.unlink()
                except OSError:
                    pass
                vol.commit()
                t_cp = round(time.time() - t_cp0, 2)
                dt_f = round(time.time() - t_f, 2)
                cp_mbps = round((act_sz / 1e6) / max(t_cp, 0.01), 1)
                print(
                    f"[cache_baselines] COMMITTED ({act_sz:,} B | dl={t_dl}s [{dl_mbps} MB/s] | cp={t_cp}s [{cp_mbps} MB/s]): {dst}",
                    flush=True,
                )
                records.append({
                    "label": label,
                    "repo_id": repo_id,
                    "hf_filename": hf_filename,
                    "path": str(dst),
                    "expected_bytes": exp_sz,
                    "actual_bytes": act_sz,
                    "action": "downloaded",
                    "dl_s": t_dl,
                    "vol_copy_s": t_cp,
                    "elapsed_s": dt_f,
                    "dl_mb_s": dl_mbps,
                    "cp_mb_s": cp_mbps,
                })
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "completed_files": len(records)}
            raise
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
            dt = round(time.time() - t0, 2)
            summary = {
                **status,
                "cache_dir": str(cdir),
                "files": records,
                "total_verified_bytes": sum(int(r["actual_bytes"]) for r in records),
                "wall_s": dt,
            }
            tmp_sum = out / "cache_baselines_summary.json.tmp"
            tmp_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            os.replace(tmp_sum, out / "cache_baselines_summary.json")
            tmp_c = out / "compute.json.tmp"
            tmp_c.write_text(
                json.dumps({"wall_s": dt, "hardware": "CPU-8c-32G-e27-cache-baselines", "work_s": work_s}, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_c, out / "compute.json")
            tmp_s = out / "status.json.tmp"
            tmp_s.write_text(json.dumps(status, indent=2), encoding="utf-8")
            os.replace(tmp_s, out / "status.json")
            vol.commit()
        return status

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1260,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_canary6_multi(
        job: str,
        bundle_b64: str,
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        cache_dir: str = CACHE_DIR_DEFAULT,
        canary_layers: str = "3,4,12,20,31,38",
        cdq_passes: int = 2,
        router_lambda: float = 0.0,
        seed: int = 202627,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        tier_list = _parse_tiers_csv(tiers)
        tiers_csv = ",".join(tier_list)
        _validate_inputs("canary6_multi", tier_list[0], job, cdq_passes=cdq_passes, router_lambda=router_lambda, tiers_csv=tiers_csv)
        comp_map: Dict[str, str] = {}
        for t in tier_list:
            comp_map[t] = _ensure_competitor_shard1_cached(cache_dir, t)
        rem = _compute_remaining_stage_budgets("canary6_multi", t_entry)
        comp_map_json = json.dumps(comp_map, sort_keys=True)
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --mode canary6_multi "
            f"--tiers {shlex.quote(tiers_csv)} "
            f"--bf16-shard1 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf')} "
            f"--bf16-shard2 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf')} "
            f"--ple-q8-gguf {shlex.quote(f'{cache_dir}/{SHARED_Q8_PLE_SHARD2_RELPATH}')} "
            f"--competitor-shard1-map {shlex.quote(comp_map_json)} "
            f"--imatrix-path {shlex.quote(f'{cache_dir}/imatrix_unsloth.gguf_file')} "
            f"--cal-pt {shlex.quote(f'{cache_dir}/e26_cal_v1.pt')} "
            f"--canary-layers {shlex.quote(canary_layers)} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--router-lambda {float(router_lambda)} "
            f"--deadline-ts {rem['deadline_ts']} "
            f"--seed {int(seed)} "
            "--out-json $OUT/e27_canary6_multi_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label="H200-4c-64G-e27-canary6-multi"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=4200,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_compile40_multi(
        job: str,
        bundle_b64: str,
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        cache_dir: str = CACHE_DIR_DEFAULT,
        cdq_passes: int = 2,
        router_lambda: float = 0.0,
        resume_job: str = "",
        seed: int = 202627,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        tier_list = _parse_tiers_csv(tiers)
        tiers_csv = ",".join(tier_list)
        _validate_inputs(
            "compile40_multi",
            tier_list[0],
            job,
            resume_job=resume_job,
            cdq_passes=cdq_passes,
            router_lambda=router_lambda,
            tiers_csv=tiers_csv,
        )
        comp_map: Dict[str, str] = {}
        for t in tier_list:
            comp_map[t] = _ensure_competitor_shard1_cached(cache_dir, t)
        rem = _compute_remaining_stage_budgets("compile40_multi", t_entry)
        comp_map_json = json.dumps(comp_map, sort_keys=True)
        resume_flag = f"--resume-dir {shlex.quote(f'/results/{resume_job}/checkpoints')} " if resume_job else ""
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --mode compile40_multi "
            f"--tiers {shlex.quote(tiers_csv)} "
            f"--bf16-shard1 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf')} "
            f"--bf16-shard2 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf')} "
            f"--ple-q8-gguf {shlex.quote(f'{cache_dir}/{SHARED_Q8_PLE_SHARD2_RELPATH}')} "
            f"--competitor-shard1-map {shlex.quote(comp_map_json)} "
            f"--imatrix-path {shlex.quote(f'{cache_dir}/imatrix_unsloth.gguf_file')} "
            f"--cal-pt {shlex.quote(f'{cache_dir}/e26_cal_v1.pt')} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--router-lambda {float(router_lambda)} "
            f"--deadline-ts {rem['deadline_ts']} "
            f"--seed {int(seed)} "
            "--checkpoint-dir $OUT/checkpoints "
            f"{resume_flag}"
            "--out-gguf-dir $OUT/ggufs "
            "--out-json $OUT/e27_compile40_multi_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label="H200-4c-64G-e27-compile40-multi"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1500,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_eval_kl_batch(
        job: str,
        bundle_b64: str,
        compile_job: str,
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        cache_dir: str = CACHE_DIR_DEFAULT,
    ) -> Dict[str, Any]:
        t_entry = time.time()
        tier_list = _parse_tiers_csv(tiers)
        _validate_inputs("eval_kl_batch", tier_list[0], job, tiers_csv=",".join(tier_list))
        roster = build_e27_8model_roster(compile_job, cache_dir=cache_dir, tiers=tier_list)
        models_list = [{"label": m["label"], "shard1_gguf": m["shard1"]} for m in roster]
        models_json = json.dumps(models_list)
        rem = _compute_remaining_stage_budgets("eval_kl_batch", t_entry)
        cmd = (
            "python3 -m nagi_quant.qwen4_e27_compiler --mode eval_kl_batch "
            f"--bf16-shard1 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf')} "
            f"--bf16-shard2 {shlex.quote(f'{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf')} "
            f"--ple-q8-gguf {shlex.quote(f'{cache_dir}/{SHARED_Q8_PLE_SHARD2_RELPATH}')} "
            f"--cal-pt {shlex.quote(f'{cache_dir}/e26_cal_v1.pt')} "
            f"--models-json {shlex.quote(models_json)} "
            "--out-json $OUT/eval_kl_batch_summary.json"
        )
        return _exec_bounded(
            job, bundle_b64, cmd, work_s=rem["rem_work_s"], hw_label="H200-4c-64G-e27-eval-kl-batch"
        )

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1900,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_ppl_batch(
        job: str,
        compile_job: str,
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        cache_dir: str = CACHE_DIR_DEFAULT,
        prep_dir: str = "/results/crown5_prep_v1",
        kld_chunks: int = 64,
        kld_ref: str = "auto",
        ref_kld_dir: str = "",
        ref_shard1: str = "",
        ref_shard2: str = "",
        canary: bool = False,
    ) -> Dict[str, Any]:
        """Sequential 8-model `/app/llama-perplexity` full WT2 PPL + WT2/C4 64c KLD in ONE H200 container."""
        t0 = time.time()
        tier_list = _parse_tiers_csv(tiers)
        _validate_inputs("ppl_batch", tier_list[0], job, tiers_csv=",".join(tier_list))
        roster = build_e27_8model_roster(compile_job, cache_dir=cache_dir, tiers=tier_list)

        out = Path("/results") / job
        if out.exists():
            return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
        out.mkdir(parents=True)
        logs_dir = out / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        bounds = STAGE_BOUNDS["ppl_batch"]
        work_s = int(bounds["work_s"])
        deadline_ts = t0 + int(bounds["deadline_offset_s"])
        chunks = 4 if canary else int(kld_chunks)
        ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
        if not Path(ppl_bin).exists():
            raise FileNotFoundError(f"llama-perplexity binary not found at {ppl_bin}")

        os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_HUB_CACHE"] = "/tmp/hf_hub_cache"

        def _stage_model_symlinks(label: str, s1_p: Path, s2_p: Optional[Path]) -> Tuple[Path, Path]:
            if not s1_p.exists():
                raise FileNotFoundError(f"Shard-1 GGUF not found for {label}: {s1_p}")
            if s2_p is not None and not s2_p.exists():
                raise FileNotFoundError(f"Shard-2 PLE GGUF not found for {label}: {s2_p}")
            sdir = Path(tempfile.mkdtemp(prefix=f"e27_ppl_shards_{label}_"))
            m = re.match(r"^(.*)-00001-of-00002\.gguf$", s1_p.name)
            if m and s2_p is not None:
                stem = m.group(1)
                st1 = sdir / f"{stem}-00001-of-00002.gguf"
                st2 = sdir / f"{stem}-00002-of-00002.gguf"
                os.symlink(os.path.abspath(str(s1_p)), str(st1))
                os.symlink(os.path.abspath(str(s2_p)), str(st2))
            else:
                st1 = sdir / s1_p.name
                os.symlink(os.path.abspath(str(s1_p)), str(st1))
            return sdir, st1

        def _run_ppl_cmd(cmd: List[str], log_file: Path, timeout_rem: float) -> Tuple[str, Dict[str, Any]]:
            print(f"[ppl_batch] + {' '.join(cmd)}", flush=True)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                full_out, _ = proc.communicate(timeout=max(30.0, timeout_rem))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                raise TimeoutError(f"llama-perplexity timed out ({timeout_rem:.0f}s): {' '.join(cmd)}")
            log_file.write_text(full_out or "", encoding="utf-8")
            if proc.returncode != 0:
                raise RuntimeError(f"llama-perplexity failed (rc={proc.returncode}): {(full_out or '')[-2000:]}")
            return full_out or "", _parse_llama_perplexity_output(full_out or "")

        def _ensure_corpora() -> Tuple[Path, Path, str]:
            corpora_dir = Path(cache_dir) / "eval_corpora"
            wt2_dst = corpora_dir / "wikitext2_test.txt"
            c4_dst = corpora_dir / "c4_val.txt"
            if wt2_dst.exists() and wt2_dst.stat().st_size > 0 and c4_dst.exists() and c4_dst.stat().st_size > 0:
                return wt2_dst, c4_dst, "reused_cache_eval_corpora"

            # Reuse existing cached text in /results/ (e.g. crown5_prep_v1) if present
            for cand_dir in (Path(prep_dir), Path("/results/crown5_prep_v1")):
                cw, cc = cand_dir / "wikitext2_test.txt", cand_dir / "c4_val.txt"
                if cw.exists() and cw.stat().st_size > 0 and cc.exists() and cc.stat().st_size > 0:
                    corpora_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cw, wt2_dst)
                    shutil.copy2(cc, c4_dst)
                    vol.commit()
                    return wt2_dst, c4_dst, f"reused_from_{cand_dir}"

            from datasets import load_dataset

            corpora_dir.mkdir(parents=True, exist_ok=True)
            wt2 = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            wt2_tmp = wt2_dst.with_suffix(".txt.tmp")
            wt2_tmp.write_text("\n".join(wt2["text"]), encoding="utf-8")
            os.replace(wt2_tmp, wt2_dst)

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
            c4_tmp = c4_dst.with_suffix(".txt.tmp")
            c4_tmp.write_text("\n\n".join(c4_docs), encoding="utf-8")
            os.replace(c4_tmp, c4_dst)
            vol.commit()
            return wt2_dst, c4_dst, "downloaded_fresh"

        results: Dict[str, Any] = {
            "status": "running",
            "compile_job": compile_job,
            "canary": bool(canary),
            "kld_chunks": chunks,
            "kld_ref_mode": kld_ref,
            "models": {m["label"]: m for m in roster},
            "ppl_full_wikitext2": {},
            "kld": {},
        }
        status: Dict[str, Any] = {"status": "ok"}

        def _flush_summary() -> None:
            results["wall_s"] = round(time.time() - t0, 2)
            tmp_p = out / "ppl_batch_summary.json.tmp"
            tmp_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
            os.replace(tmp_p, out / "ppl_batch_summary.json")
            vol.commit()

        try:
            wt2_path, c4_path, corp_src = _ensure_corpora()
            results["corpora"] = {"wikitext2": str(wt2_path), "c4": str(c4_path), "source": corp_src}

            # Inspect exact `/app/llama-perplexity --help` flags (exact match to crown5_eval.py!)
            help_r = subprocess.run([ppl_bin, "--help"], capture_output=True, text=True, timeout=30)
            help_txt = (help_r.stdout or "") + "\n" + (help_r.stderr or "")
            (logs_dir / "llama_perplexity_help.txt").write_text(help_txt, encoding="utf-8")
            save_flag = "--kl-divergence-base" if "--kl-divergence-base" in help_txt else "--logits-file"
            load_flag = "--kl-divergence-base" if "--kl-divergence-base" in help_txt else "--logits-file"
            has_save_all = bool(re.search(r"(?<!-)--save-all-logits\b", help_txt))
            dump_flag = "--save-all-logits" if has_save_all else save_flag

            # Part A: Full WikiText-2 official PPL across all 8 models (0 GB logits disk!)
            for m in roster:
                rem_s = deadline_ts - time.time()
                if rem_s <= 45.0:
                    status = {"status": "deadline", "phase": "ppl_full_wikitext2", "at_model": m["label"]}
                    results["status"] = "deadline"
                    break
                sdir, staged_s1 = _stage_model_symlinks(m["label"], Path(m["shard1"]), Path(m["shard2_ple"]))
                try:
                    cmd = [
                        ppl_bin, "-m", str(staged_s1), "-f", str(wt2_path),
                        "-c", "512", "-ngl", "99", "-fa", "on", "-b", "512",
                    ]
                    if canary:
                        cmd += ["--chunks", "4"]
                    _, parsed = _run_ppl_cmd(cmd, logs_dir / f"ppl_wt2_{m['label']}.log", rem_s)
                    results["ppl_full_wikitext2"][m["label"]] = parsed
                    print(f"[ppl_batch] Full WT2 PPL [{m['label']}]: {parsed}", flush=True)
                finally:
                    shutil.rmtree(sdir, ignore_errors=True)
                _flush_summary()

            # Resolve KLD reference cleanly (cached .kld -> 3-shard BF16 -> 2-shard Q8_0 -> explicit --ref-shard1)
            ref_info: Dict[str, Any] = {"kind": "none"}
            if kld_ref != "none" and status.get("status") == "ok":
                cand_kld_dir = Path(ref_kld_dir) if ref_kld_dir else (Path(cache_dir) / "ppl_ref_kld")
                wt2_cached = cand_kld_dir / f"wikitext2_{chunks}c.kld"
                c4_cached = cand_kld_dir / f"c4_{chunks}c.kld"
                bf16_1 = Path(cache_dir) / "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
                bf16_2 = Path(cache_dir) / "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
                bf16_3 = Path(cache_dir) / "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf"
                q8_1 = Path(cache_dir) / "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
                q8_2 = Path(cache_dir) / SHARED_Q8_PLE_SHARD2_RELPATH

                if wt2_cached.exists() and wt2_cached.stat().st_size > 0 and c4_cached.exists() and c4_cached.stat().st_size > 0:
                    ref_info = {"kind": "cached_kld", "wikitext2": str(wt2_cached), "c4": str(c4_cached)}
                elif ref_shard1 and Path(ref_shard1).exists():
                    ref_info = {"kind": "explicit_ref", "shards": [ref_shard1] + ([ref_shard2] if ref_shard2 else [])}
                elif kld_ref in ("auto", "bf16") and bf16_1.exists() and bf16_2.exists() and bf16_3.exists():
                    ref_info = {"kind": "bf16_3shard", "shards": [str(bf16_1), str(bf16_2), str(bf16_3)]}
                elif kld_ref in ("auto", "q8_0") and q8_1.exists() and q8_2.exists():
                    ref_info = {"kind": "q8_0_2shard", "shards": [str(q8_1), str(q8_2)]}
                else:
                    ref_info = {
                        "kind": "unavailable",
                        "reason": (
                            "No cached .kld logits, 3-shard BF16 (missing BF16-00003-of-00003.gguf), "
                            "or 2-shard Q8_0 (missing Q8_0-00001-of-00002.gguf) found; falling back to C4 64c PPL only."
                        ),
                    }
            results["kld_reference"] = ref_info

            # Part B: WT2 & C4 `chunks`-chunk KLD (or C4 PPL if reference unavailable)
            if status.get("status") == "ok":
                for cname, cpath in (("wikitext2", wt2_path), ("c4", c4_path)):
                    if status.get("status") != "ok":
                        break
                    if ref_info["kind"] in ("none", "unavailable"):
                        if cname == "c4":
                            results["kld"]["c4_ppl_only"] = {}
                            for m in roster:
                                rem_s = deadline_ts - time.time()
                                if rem_s <= 45.0:
                                    status = {"status": "deadline", "phase": "c4_ppl_only", "at_model": m["label"]}
                                    results["status"] = "deadline"
                                    break
                                sdir, staged_s1 = _stage_model_symlinks(m["label"], Path(m["shard1"]), Path(m["shard2_ple"]))
                                try:
                                    cmd = [
                                        ppl_bin, "-m", str(staged_s1), "-f", str(cpath),
                                        "-c", "512", "--chunks", str(chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                                    ]
                                    _, parsed = _run_ppl_cmd(cmd, logs_dir / f"ppl_c4_{m['label']}.log", rem_s)
                                    results["kld"]["c4_ppl_only"][m["label"]] = parsed
                                finally:
                                    shutil.rmtree(sdir, ignore_errors=True)
                                _flush_summary()
                        continue

                    base_kld: Path
                    owns_temp_kld = False
                    if ref_info["kind"] == "cached_kld":
                        base_kld = Path(ref_info[cname])
                    else:
                        # Check /tmp free space (Qwen4 vocab=248320 -> ~0.48 GiB/chunk FP32 logits)
                        free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
                        need_gb = max(8.0, chunks * 0.52)
                        if free_gb < need_gb and not canary:
                            raise RuntimeError(f"Insufficient /tmp space for {chunks}c KLD logits: {free_gb:.1f} GiB < {need_gb:.1f} GiB")
                        base_kld = Path(f"/tmp/e27_ppl_{cname}_base.kld")
                        if base_kld.exists():
                            base_kld.unlink()
                        owns_temp_kld = True

                    ref_stage_dir: Optional[Path] = None
                    try:
                        if owns_temp_kld:
                            rem_s = deadline_ts - time.time()
                            if rem_s <= 60.0:
                                status = {"status": "deadline", "phase": f"kld_base_{cname}"}
                                results["status"] = "deadline"
                                break
                            ref_shards = [Path(p) for p in ref_info["shards"]]
                            ref_stage_dir = Path(tempfile.mkdtemp(prefix=f"e27_ppl_shards_ref_{cname}_"))
                            for sp in ref_shards:
                                os.symlink(os.path.abspath(str(sp)), str(ref_stage_dir / sp.name))
                            ref_s1 = ref_stage_dir / ref_shards[0].name
                            cmd_base = [
                                ppl_bin, "-m", str(ref_s1), "-f", str(cpath),
                                "-c", "512", "--chunks", str(chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                                dump_flag, str(base_kld),
                            ]
                            _run_ppl_cmd(cmd_base, logs_dir / f"kld_{cname}_ref_base.log", rem_s)
                            if not base_kld.exists() or base_kld.stat().st_size == 0:
                                raise RuntimeError(f"Reference KLD dump did not create {base_kld}")

                        results["kld"][cname] = {"ref_kld_bytes": int(base_kld.stat().st_size)}
                        for m in roster:
                            rem_s = deadline_ts - time.time()
                            if rem_s <= 45.0:
                                status = {"status": "deadline", "phase": f"kld_{cname}", "at_model": m["label"]}
                                results["status"] = "deadline"
                                break
                            sdir, staged_s1 = _stage_model_symlinks(m["label"], Path(m["shard1"]), Path(m["shard2_ple"]))
                            try:
                                cmd_eval = [
                                    ppl_bin, "-m", str(staged_s1), "-f", str(cpath),
                                    "-c", "512", "--chunks", str(chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                                    load_flag, str(base_kld), "--kl-divergence",
                                ]
                                _, parsed = _run_ppl_cmd(cmd_eval, logs_dir / f"kld_{cname}_{m['label']}.log", rem_s)
                                results["kld"][cname][m["label"]] = parsed
                                print(f"[ppl_batch] {cname} KLD [{m['label']}]: {parsed}", flush=True)
                            finally:
                                shutil.rmtree(sdir, ignore_errors=True)
                            _flush_summary()
                    finally:
                        if ref_stage_dir is not None:
                            shutil.rmtree(ref_stage_dir, ignore_errors=True)
                        if owns_temp_kld and base_kld.exists():
                            try:
                                base_kld.unlink()
                            except OSError:
                                pass

            if results.get("status") == "running":
                results["status"] = "ok"
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            results["status"] = "failed"
            results["error"] = status["error"]
            raise
        finally:
            dt = round(time.time() - t0, 2)
            results["wall_s"] = dt
            tmp_sum = out / "ppl_batch_summary.json.tmp"
            tmp_sum.write_text(json.dumps(results, indent=2), encoding="utf-8")
            os.replace(tmp_sum, out / "ppl_batch_summary.json")
            tmp_c = out / "compute.json.tmp"
            tmp_c.write_text(
                json.dumps({"wall_s": dt, "hardware": "H200-4c-64G-e27-ppl-batch", "work_s": work_s}, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_c, out / "compute.json")
            tmp_s = out / "status.json.tmp"
            tmp_s.write_text(json.dumps(status, indent=2), encoding="utf-8")
            os.replace(tmp_s, out / "status.json")
            vol.commit()
        return status

    @app.local_entrypoint()
    def modal_main(
        stage: str = "canary6",
        tier: str = "iq2_xxs",
        tiers: str = "iq2_xxs,q2_k_xl,iq4_xs",
        job: str = "e27_qwen4_canary6_v1",
        dry_run: bool = False,
        budget_cap: float = 0.0,
        ledger: str = "",
        cache_dir: str = CACHE_DIR_DEFAULT,
        canary_layers: str = "3,4,12,20,31,38",
        cdq_passes: int = 2,
        router_lambda: float = 0.0,
        resume_job: str = "",
        source_compile_job: str = "",
        compile_job: str = "",
        prep_dir: str = "/results/crown5_prep_v1",
        kld_chunks: int = 64,
        kld_ref: str = "auto",
        ref_kld_dir: str = "",
        ref_shard1: str = "",
        ref_shard2: str = "",
        canary: bool = False,
        seed: int = 202627,
    ) -> None:
        eff_cap = float(budget_cap) if float(budget_cap) > 0.0 else None
        eff_compile_job = compile_job or source_compile_job
        if dry_run:
            rep = _dry_run_report(
                stage=stage,
                tier=tier,
                tiers=tiers,
                job=job,
                cache_dir=cache_dir,
                canary_layers=canary_layers,
                cdq_passes=cdq_passes,
                router_lambda=router_lambda,
                budget_cap=eff_cap,
                ledger_path=ledger or None,
                resume_job=resume_job,
                compile_job=eff_compile_job,
                kld_chunks=kld_chunks,
                kld_ref=kld_ref,
                prep_dir=prep_dir,
                seed=seed,
            )
            print(json.dumps(rep, indent=2), flush=True)
            if not rep["bundle_valid"]:
                raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")
            return

        _validate_inputs(
            stage,
            tier,
            job,
            resume_job=resume_job,
            cdq_passes=cdq_passes,
            router_lambda=router_lambda,
            tiers_csv=tiers if stage in MULTI_TIER_STAGES else "",
        )
        validate_budget_and_ledger(
            stage=stage, job=job, budget_cap=eff_cap, ledger_path=ledger or None, dry_run=False
        )

        if stage == "cache_baselines":
            res = run_stage_cache_baselines.remote(job=job, cache_dir=cache_dir)
        elif stage == "ppl_batch":
            if not eff_compile_job:
                raise ValueError("--compile-job is required for --stage ppl_batch")
            res = run_stage_ppl_batch.remote(
                job=job,
                compile_job=eff_compile_job,
                tiers=tiers,
                cache_dir=cache_dir,
                prep_dir=prep_dir,
                kld_chunks=kld_chunks,
                kld_ref=kld_ref,
                ref_kld_dir=ref_kld_dir,
                ref_shard1=ref_shard1,
                ref_shard2=ref_shard2,
                canary=canary,
            )
        else:
            b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
            if stage == "canary6":
                res = run_stage_canary6.remote(
                    job=job,
                    bundle_b64=b64,
                    tier=tier,
                    cache_dir=cache_dir,
                    canary_layers=canary_layers,
                    cdq_passes=cdq_passes,
                    router_lambda=router_lambda,
                    seed=seed,
                )
            elif stage == "compile40":
                res = run_stage_compile40.remote(
                    job=job,
                    bundle_b64=b64,
                    tier=tier,
                    cache_dir=cache_dir,
                    cdq_passes=cdq_passes,
                    router_lambda=router_lambda,
                    resume_job=resume_job,
                    seed=seed,
                )
            elif stage == "eval_kl":
                if not eff_compile_job:
                    raise ValueError("--source-compile-job is required for --stage eval_kl")
                res = run_stage_eval_kl.remote(
                    job=job,
                    bundle_b64=b64,
                    source_compile_job=eff_compile_job,
                    tier=tier,
                    cache_dir=cache_dir,
                )
            elif stage == "bench_llamacpp":
                if not eff_compile_job:
                    raise ValueError("--source-compile-job is required for --stage bench_llamacpp")
                res = run_stage_bench_llamacpp.remote(
                    job=job,
                    bundle_b64=b64,
                    source_compile_job=eff_compile_job,
                    tier=tier,
                    cache_dir=cache_dir,
                )
            elif stage == "canary6_multi":
                res = run_stage_canary6_multi.remote(
                    job=job,
                    bundle_b64=b64,
                    tiers=tiers,
                    cache_dir=cache_dir,
                    canary_layers=canary_layers,
                    cdq_passes=cdq_passes,
                    router_lambda=router_lambda,
                    seed=seed,
                )
            elif stage == "compile40_multi":
                res = run_stage_compile40_multi.remote(
                    job=job,
                    bundle_b64=b64,
                    tiers=tiers,
                    cache_dir=cache_dir,
                    cdq_passes=cdq_passes,
                    router_lambda=router_lambda,
                    resume_job=resume_job,
                    seed=seed,
                )
            elif stage == "eval_kl_batch":
                if not eff_compile_job:
                    raise ValueError("--compile-job is required for --stage eval_kl_batch")
                res = run_stage_eval_kl_batch.remote(
                    job=job,
                    bundle_b64=b64,
                    compile_job=eff_compile_job,
                    tiers=tiers,
                    cache_dir=cache_dir,
                )
            else:
                raise ValueError(f"Unhandled stage: {stage!r}")
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="E27 Single-Tier & Multi-Tier Qwen4-35B-A3B Modal Orchestrator (supports local --dry-run)"
    )
    p.add_argument("--stage", choices=VALID_STAGES, default="compile40")
    p.add_argument("--tier", choices=VALID_TIERS, default="iq2_xxs")
    p.add_argument("--tiers", type=str, default="iq2_xxs,q2_k_xl,iq4_xs")
    p.add_argument("--job", type=str, default="e27_qwen4_dryrun")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--budget-cap", type=float, default=None)
    p.add_argument("--ledger", type=str, default=None)
    p.add_argument("--cache-dir", type=str, default=CACHE_DIR_DEFAULT)
    p.add_argument("--canary-layers", type=str, default="3,4,12,20,31,38")
    p.add_argument("--cdq-passes", type=int, default=2)
    p.add_argument("--router-lambda", type=float, default=0.0)
    p.add_argument("--resume-job", type=str, default="")
    p.add_argument("--source-compile-job", type=str, default="")
    p.add_argument("--compile-job", type=str, default="")
    p.add_argument("--prep-dir", type=str, default="/results/crown5_prep_v1")
    p.add_argument("--kld-chunks", type=int, default=64)
    p.add_argument("--kld-ref", choices=("auto", "bf16", "q8_0", "none"), default="auto")
    p.add_argument("--ref-kld-dir", type=str, default="")
    p.add_argument("--ref-shard1", type=str, default="")
    p.add_argument("--ref-shard2", type=str, default="")
    p.add_argument("--canary", action="store_true")
    p.add_argument("--seed", type=int, default=202627)
    args = p.parse_args(argv)

    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_e27_qwen4.py "
            f"--stage <{'|'.join(VALID_STAGES)}> --tier <{'|'.join(VALID_TIERS)}> "
            "--budget-cap <usd> --ledger <ledger.json> --job <job_id>` "
            "(pass `--dry-run` for local $0.00 validation)."
        )

    eff_compile_job = args.compile_job or args.source_compile_job
    rep = _dry_run_report(
        stage=args.stage,
        tier=args.tier,
        tiers=args.tiers,
        job=args.job,
        cache_dir=args.cache_dir,
        canary_layers=args.canary_layers,
        cdq_passes=args.cdq_passes,
        router_lambda=args.router_lambda,
        budget_cap=args.budget_cap,
        ledger_path=args.ledger,
        resume_job=args.resume_job,
        compile_job=eff_compile_job,
        kld_chunks=args.kld_chunks,
        kld_ref=args.kld_ref,
        prep_dir=args.prep_dir,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["bundle_valid"]:
        raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")


if __name__ == "__main__":
    cli_main()
