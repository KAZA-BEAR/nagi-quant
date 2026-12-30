"""Detached, Server-Bounded Modal H200 Orchestrator for `E27` Single-Shot Compilation & Verification.

- Reuses the exact byte-for-byte cached `spin_image` from `modal_e26_qwen4_canary.py` (`0s` rebuild!).
- Enforces strict server-side bounds (`retries=0`, `max_containers=1`, `single_use_containers=True`,
  `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`, replay guard `/results/<job>`,
  process-group `SIGTERM -> SIGKILL` deadline `work_s`, atomic `compute.json` + `status.json` + `vol.commit()`).
- Zero-idle detached multi-stage pipeline (`--stage {canary6,compile40,eval_kl,bench_llamacpp}`) across
  all 3 target battlefronts (`--tier {iq2_xxs,iq2_xs,iq2_s}`):
    * `canary6`       : 6-layer anchored 2-pass Schur-CDQ + monotone fallback + 40L 5-domain KL (`<= 10 min` H200)
    * `compile40`     : 40-layer deployed-stream single-shot compile + 40L KKT DP + `64 MB`-slab Shard-1 export
                        with dynamic `--deadline-ts` atomic per-layer checkpointing (`<= 45 min` H200)
    * `eval_kl`       : Full 40-layer 5-domain holdout BF16 KL & tail verification on exported Shard-1 GGUF
    * `bench_llamacpp`: Stock `/app/llama-cli` & `/app/llama-perplexity` runtime & zero-loop verification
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
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "nagi-e27-qwen4-single-shot"
VOLUME_NAME = "unilut3-results"

CACHE_DIR_DEFAULT = "/results/cache/qwen4_35b"
HF_GGUF_REPO_DEFAULT = "unsloth/Qwen4-35B-A3B-GGUF"
HF_MODEL_ID_DEFAULT = "Qwen/Qwen4-35B-A3B"

VALID_STAGES = ("canary6", "compile40", "eval_kl", "bench_llamacpp")
VALID_TIERS = ("iq2_xxs", "iq2_xs", "iq2_s")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

TIER_SHARD1_RELPATHS: Dict[str, str] = {
    "iq2_xxs": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
}

TIER_EXACT_BYTES: Dict[str, int] = {
    "iq2_xxs": 12_396_617_824,
    "iq2_xs": 12_999_819_360,
    "iq2_s": 14_020_075_616,
}

TIER_OUTPUT_FILENAMES: Dict[str, str] = {
    "iq2_xxs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "Qwen4-35B-A3B-Nagi-E27-IQ2_S-00001-of-00002.gguf",
}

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
        f"--gpu {bounds['gpu']} --cpu {bounds['cpu']} --cpu-burst {bounds['cpu_burst']} "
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


def _validate_inputs(
    stage: str,
    tier: str,
    job: str,
    resume_job: str = "",
    cdq_passes: int = 2,
    router_lambda: float = 0.0,
) -> None:
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid --stage {stage!r}; expected one of {VALID_STAGES}")
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid --tier {tier!r}; expected one of {VALID_TIERS}")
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
    job: str = "e27_qwen4_dryrun",
    cache_dir: str = CACHE_DIR_DEFAULT,
    canary_layers: str = "3,4,12,20,31,38",
    cdq_passes: int = 2,
    router_lambda: float = 0.0,
    budget_cap: Optional[float] = None,
    ledger_path: Optional[str] = None,
    resume_job: str = "",
    seed: int = 202627,
) -> Dict[str, Any]:
    _validate_inputs(stage, tier, job, resume_job=resume_job, cdq_passes=cdq_passes, router_lambda=router_lambda)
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
    hw_proj = project_e27_timing_and_memory(
        stage=stage,
        tier=tier,
        n_cal=cal_mod.DEFAULT_N_CAL,
        n_val=cal_mod.DEFAULT_N_VAL,
        seq_len=cal_mod.DEFAULT_SEQ_LEN,
        n_canary_layers=max(1, len(c_layers)),
        cdq_passes=cdq_passes,
    )
    assert hw_proj["fits_vram_cap_115_gib"], f"VRAM projection {hw_proj['peak_vram_gib']} >= 115 GiB!"
    assert hw_proj["fits_cpu_ram_cap_45_gib"], f"CPU RAM projection {hw_proj['peak_cpu_ram_gib']} >= 45 GiB!"

    kkt_audit = solve_qwen4_40l_kkt_plan(tier=tier)
    assert kkt_audit["extra_bytes_vs_target"] <= 0
    tier_spec = QWEN4_TIER_SPECS[tier]

    bounds = dict(STAGE_BOUNDS[stage])
    bounds["replay_guard_path"] = f"/results/{job}"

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
        "tier_spec": {
            "competitor_label": tier_spec["competitor_label"],
            "competitor_shard1_relpath": TIER_SHARD1_RELPATHS[tier],
            "target_shard1_bytes": tier_spec["exact_shard1_bytes"],
            "target_shard1_gib": round(tier_spec["exact_shard1_bytes"] / (1024.0**3), 6),
            "output_shard1_filename": TIER_OUTPUT_FILENAMES[tier],
        },
        "kkt_40l_plan_preview": {
            "exact_dp_optimal": kkt_audit["exact_dp_optimal"],
            "target_shard1_bytes": kkt_audit["target_shard1_bytes"],
            "planned_shard1_bytes": kkt_audit["total_shard1_bytes"],
            "extra_bytes_vs_target": kkt_audit["extra_bytes_vs_target"],
            "distortion_ratio_vs_flat": round(kkt_audit["distortion_ratio_vs_flat"], 6),
            "n_upgrades": kkt_audit["n_upgrades"],
            "n_downgrades": kkt_audit["n_downgrades"],
        },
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

    @app.local_entrypoint()
    def modal_main(
        stage: str = "canary6",
        tier: str = "iq2_xxs",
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
        seed: int = 202627,
    ) -> None:
        eff_cap = float(budget_cap) if float(budget_cap) > 0.0 else None
        if dry_run:
            rep = _dry_run_report(
                stage=stage,
                tier=tier,
                job=job,
                cache_dir=cache_dir,
                canary_layers=canary_layers,
                cdq_passes=cdq_passes,
                router_lambda=router_lambda,
                budget_cap=eff_cap,
                ledger_path=ledger or None,
                resume_job=resume_job,
                seed=seed,
            )
            print(json.dumps(rep, indent=2), flush=True)
            if not rep["bundle_valid"]:
                raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")
            return

        _validate_inputs(stage, tier, job, resume_job=resume_job, cdq_passes=cdq_passes, router_lambda=router_lambda)
        validate_budget_and_ledger(
            stage=stage, job=job, budget_cap=eff_cap, ledger_path=ledger or None, dry_run=False
        )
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
            if not source_compile_job:
                raise ValueError("--source-compile-job is required for --stage eval_kl")
            res = run_stage_eval_kl.remote(
                job=job,
                bundle_b64=b64,
                source_compile_job=source_compile_job,
                tier=tier,
                cache_dir=cache_dir,
            )
        else:
            if not source_compile_job:
                raise ValueError("--source-compile-job is required for --stage bench_llamacpp")
            res = run_stage_bench_llamacpp.remote(
                job=job,
                bundle_b64=b64,
                source_compile_job=source_compile_job,
                tier=tier,
                cache_dir=cache_dir,
            )
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="E27 Single-Shot Qwen4-35B-A3B Modal H200 Orchestrator (supports local --dry-run)"
    )
    p.add_argument("--stage", choices=VALID_STAGES, default="compile40")
    p.add_argument("--tier", choices=VALID_TIERS, default="iq2_xxs")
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
    p.add_argument("--seed", type=int, default=202627)
    args = p.parse_args(argv)

    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_e27_qwen4.py "
            "--stage <canary6|compile40|eval_kl|bench_llamacpp> --tier <iq2_xxs|iq2_xs|iq2_s> "
            "--budget-cap <usd> --ledger <ledger.json> --job <job_id>` "
            "(pass `--dry-run` for local $0.00 validation)."
        )

    rep = _dry_run_report(
        stage=args.stage,
        tier=args.tier,
        job=args.job,
        cache_dir=args.cache_dir,
        canary_layers=args.canary_layers,
        cdq_passes=args.cdq_passes,
        router_lambda=args.router_lambda,
        budget_cap=args.budget_cap,
        ledger_path=args.ledger,
        resume_job=args.resume_job,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["bundle_valid"]:
        raise SystemExit(f"Dry-run bundle check FAILED: {rep['missing_bundle_items']}")


if __name__ == "__main__":
    cli_main()
