"""Detached, Server-Bounded Modal Orchestrator for `E26` Phase-1 Fail-Fast Canary on `Qwen/Qwen4-35B-A3B`.

- Reuses the exact byte-for-byte cached `spin_image` from `modal_sbdwr.py` (`0s` rebuild!).
- Enforces strict server-side bounds (`retries=0`, `max_containers=1`, `single_use_containers=True`,
  `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`, replay guard `/results/<job>`,
  process-group TERM->KILL deadline `WORK_S`, atomic `status.json` + `compute.json` + `vol.commit()`).
- Two detached stages:
  1. `run_c0_cache` (CPU 8c / 32 GiB RAM, `work_s=720`, `timeout=840`, `startup_timeout=240`):
     fail-fast `/app/llama-perplexity --version` + `qwen4exp` binary support probe and zero-leak
     5-domain `e26_cal_v1.pt` build FIRST, then resumable exact-size download of the 5 required
     files from `unsloth/Qwen4-35B-A3B-GGUF` into `/results/cache/qwen4_35b/`.
  2. `run_c12_canary` (`H200`, CPU 4c / 64 GiB RAM, `work_s=1050`, `timeout=1170`, `startup_timeout=180`):
     executes `python3 -m nagi_quant.qwen4_moe_canary` against `/results/cache/qwen4_35b/...`
     with dynamic `--deadline-ts` (`int(time.time()) + 1010`) and writes
     `/results/<job>/e26_canary_summary.json`.
- Supports local `--dry-run` (`$0.00` cloud spend, no Modal auth or network required).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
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

APP_NAME = "nagi-e26-qwen4-canary"
VOLUME_NAME = "unilut3-results"

CACHE_DIR_DEFAULT = "/results/cache/qwen4_35b"
HF_GGUF_REPO_DEFAULT = "unsloth/Qwen4-35B-A3B-GGUF"
HF_MODEL_ID_DEFAULT = "Qwen/Qwen4-35B-A3B"

C0_REQUIRED_FILES: List[str] = [
    "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
    "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
    "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "imatrix_unsloth.gguf_file",
]

BUNDLE_ITEMS = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/qwen4_cal_builder.py",
    "src/nagi_quant/qwen4_moe_canary.py",
]

VALID_MODES = ("c0-cache", "c12-canary")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

C0_BOUNDS: Dict[str, Any] = {
    "gpu": None,
    "cpu": 8.0,
    "memory_mb": 32768,
    "memory_gib": 32,
    "work_s": 720,
    "timeout_s": 840,
    "startup_timeout_s": 240,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window_s": 2,
    "single_use_containers": True,
}

C12_BOUNDS: Dict[str, Any] = {
    "gpu": "H200",
    "cpu": 4.0,
    "memory_mb": 65536,
    "memory_gib": 64,
    "work_s": 1050,
    "deadline_offset_s": 1010,
    "timeout_s": 1170,
    "startup_timeout_s": 180,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window_s": 2,
    "single_use_containers": True,
}


def _validate_mode_and_job(mode: str, job: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode!r} (expected one of {VALID_MODES})")
    if not _JOB_ID_RE.match(job):
        raise ValueError(
            f"Invalid job id {job!r}: must match {_JOB_ID_RE.pattern} (single safe directory segment)"
        )


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            p = repo_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing bundle item: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def _project_qwen4_vram_and_ram(
    *,
    n_cal: int = 256,
    n_val: int = 80,
    seq_len: int = 1024,
    n_canary_layers: int = 6,
) -> Dict[str, Any]:
    """Hardware VRAM/RAM projection for Qwen4-35B-A3B (`40L`, `d=2048`, `hc=4`, `E=256`, `d_ff=512`)."""
    # 40L BF16 core (34.529B params) + token_embd (0.509B params) = 35.038B * 2 B = 70.075 GB
    trunk_40l_bf16_gb = round((34.5290e9 * 2) / 1e9, 2)
    token_embd_bf16_gb = round((248320 * 2048 * 2) / 1e9, 2)
    one_layer_bf16_gb = round((3 * 256 * 2048 * 512 * 2 + 0.12e9) / 1e9, 2)
    # 4-stream hyper-connection residual tensors [T, 4, 2048] BF16
    cal_tok = int(n_cal) * int(seq_len)
    val_tok = int(n_val) * int(seq_len)
    res_hc_cal_gb = round((cal_tok * 4 * 2048 * 2) / 1e9, 2)
    res_hc_val_gb = round((val_tok * 4 * 2048 * 2) / 1e9, 2)
    # Canary-layer MoE Hessians on GPU: n_canary * (H_in_cal [256,2048,2048] + H_dn_cal/ood 2*[256,512,512]) FP32
    hessian_ws_gb = round(
        (int(n_canary_layers) * (256 * 2048 * 2048 + 2 * 256 * 512 * 512) * 4) / 1e9, 2
    )
    # Router-nullspace rank-256 buffers + CUDA allocator overhead
    router_and_cuda_overhead_gb = 4.2
    peak_full_resident_gb = round(
        trunk_40l_bf16_gb
        + token_embd_bf16_gb
        + one_layer_bf16_gb
        + res_hc_val_gb
        + hessian_ws_gb
        + router_and_cuda_overhead_gb,
        2,
    )
    peak_layer_stream_gb = round(
        one_layer_bf16_gb
        + token_embd_bf16_gb
        + res_hc_cal_gb
        + res_hc_val_gb
        + hessian_ws_gb
        + router_and_cuda_overhead_gb,
        2,
    )
    # C2 CPU RAM model: unsloth_patches (9.0 GiB) + core_patches (9.0 GiB) +
    # packed uint8 rc_patches (~3.5 GiB) + pre-gathered all_ple (1.31 GiB) + base (3.0 GiB) ~= 25.81 GiB < 64 GiB
    unsloth_patches_cpu_gib = 9.0
    core_patches_cpu_gib = 9.0
    rc_patches_packed_uint8_cpu_gib = 3.5
    all_ple_cpu_gib = 1.31
    base_cpu_gib = 3.0
    peak_cpu_ram_gib = round(
        unsloth_patches_cpu_gib
        + core_patches_cpu_gib
        + rc_patches_packed_uint8_cpu_gib
        + all_ple_cpu_gib
        + base_cpu_gib,
        2,
    )
    return {
        "n_canary_layers": int(n_canary_layers),
        "trunk_40l_bf16_gb": trunk_40l_bf16_gb,
        "token_embd_bf16_gb": token_embd_bf16_gb,
        "one_layer_bf16_gb": one_layer_bf16_gb,
        "res_hc_cal_bf16_gb": res_hc_cal_gb,
        "res_hc_val_bf16_gb": res_hc_val_gb,
        "moe_hessian_fp32_gb": hessian_ws_gb,
        "router_and_cuda_overhead_gb": router_and_cuda_overhead_gb,
        "peak_full_resident_vram_gb": peak_full_resident_gb,
        "peak_layer_streaming_vram_gb": peak_layer_stream_gb,
        "h200_capacity_gb": 141.0,
        "fits_h200_cleanly": peak_full_resident_gb < 125.0,
        "ple_vram_gb": 0.0,
        "unsloth_patches_cpu_gib": unsloth_patches_cpu_gib,
        "core_patches_cpu_gib": core_patches_cpu_gib,
        "rc_patches_packed_uint8_cpu_gib": rc_patches_packed_uint8_cpu_gib,
        "all_ple_cpu_gib": all_ple_cpu_gib,
        "base_cpu_gib": base_cpu_gib,
        "peak_cpu_ram_gib": peak_cpu_ram_gib,
        "container_cpu_ram_gib": C12_BOUNDS["memory_gib"],
        "fits_cpu_ram_cleanly": peak_cpu_ram_gib < float(C12_BOUNDS["memory_gib"]),
    }


def _dry_run_report(
    *,
    mode: str = "c12-canary",
    job: str = "e26_canary_dryrun",
    cache_dir: str = CACHE_DIR_DEFAULT,
    canary_layers: str = "3,4,12,20,31,38",
    seed: int = 202626,
) -> Dict[str, Any]:
    _validate_mode_and_job(mode, job)
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from nagi_quant import qwen4_cal_builder as cal_mod

    assert cal_mod.MODEL_ID == HF_MODEL_ID_DEFAULT
    assert cal_mod.EXPECTED_EOS_TOKEN_ID == 248044
    assert list(cal_mod.DOMAINS) == ["fineweb", "code", "math", "agentic", "ifeval"]
    assert list(cal_mod.C0_REQUIRED_FILES) == C0_REQUIRED_FILES

    missing_items = [rel for rel in BUNDLE_ITEMS if not (REPO_ROOT / rel).exists()]
    bundle_gz_bytes: Optional[int] = None
    if not missing_items:
        bundle_gz_bytes = len(_build_bundle(REPO_ROOT))

    canary_layer_list = [int(x) for x in canary_layers.split(",") if x.strip()]
    bounds = dict(C0_BOUNDS if mode == "c0-cache" else C12_BOUNDS)
    bounds["replay_guard_path"] = f"/results/{job}"
    vram_proj = _project_qwen4_vram_and_ram(
        n_cal=cal_mod.DEFAULT_N_CAL,
        n_val=cal_mod.DEFAULT_N_VAL,
        seq_len=cal_mod.DEFAULT_SEQ_LEN,
        n_canary_layers=max(1, len(canary_layer_list)),
    )

    return {
        "status": "dry_run_ok" if not missing_items else "dry_run_missing_bundle_items",
        "modal_app": APP_NAME,
        "modal_volume": VOLUME_NAME,
        "mode": mode,
        "job": job,
        "bundle_files": list(BUNDLE_ITEMS),
        "bundle_valid": len(missing_items) == 0,
        "missing_bundle_items": missing_items,
        "bundle_gz_bytes": bundle_gz_bytes,
        "config": {
            "model_id": HF_MODEL_ID_DEFAULT,
            "hf_gguf_repo": HF_GGUF_REPO_DEFAULT,
            "cache_dir": cache_dir,
            "c0_required_files": list(C0_REQUIRED_FILES),
            "cal_pt": f"{cache_dir}/e26_cal_v1.pt",
            "cal_schema": {
                "n_cal": cal_mod.DEFAULT_N_CAL,
                "n_val": cal_mod.DEFAULT_N_VAL,
                "seq_len": cal_mod.DEFAULT_SEQ_LEN,
                "domains": list(cal_mod.DOMAINS),
                "eos_token_id": cal_mod.EXPECTED_EOS_TOKEN_ID,
                "ngram_zero_leak": cal_mod.DEFAULT_NGRAM_N,
            },
            "canary_layers": [int(x) for x in canary_layers.split(",") if x.strip()],
            "seed": int(seed),
            "output_summary": (
                f"/results/{job}/c0_cache_summary.json"
                if mode == "c0-cache"
                else f"/results/{job}/e26_canary_summary.json"
            ),
        },
        "server_bounds": {
            "active_mode": mode,
            "active": bounds,
            "c0_cache": dict(C0_BOUNDS),
            "c12_canary": dict(C12_BOUNDS),
        },
        "vram_projection": vram_proj,
    }


try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # Exact byte-for-byte match to modal_sbdwr.py spin_image -> 0s rebuild!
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

    def _exec_bounded(job: str, bundle_b64: str, cmd: str, work_s: int, hw_label: str) -> Dict[str, Any]:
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
        gpu=None,
        cpu=8.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=840,
        startup_timeout=240,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_c0_cache(
        job: str,
        bundle_b64: str,
        cache_dir: str = CACHE_DIR_DEFAULT,
        hf_repo: str = HF_GGUF_REPO_DEFAULT,
        model_id: str = HF_MODEL_ID_DEFAULT,
        cache_root: str = "/results/cache",
        bench_dir: str = "/results/cache/benchmarks",
        seed: int = 202626,
    ) -> Dict[str, Any]:
        _validate_mode_and_job("c0-cache", job)
        cmd = (
            "python3 -m nagi_quant.qwen4_cal_builder --c0-cache "
            f"--cache-dir {cache_dir!r} "
            f"--hf-repo {hf_repo!r} "
            f"--model-id {model_id!r} "
            f"--cache-root {cache_root!r} "
            f"--bench-dir {bench_dir!r} "
            f"--seed {int(seed)} "
            "--out-summary $OUT/c0_cache_summary.json"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=720, hw_label="CPU-8c-32G-e26-c0-cache")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=1170,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_c12_canary(
        job: str,
        bundle_b64: str,
        cache_dir: str = CACHE_DIR_DEFAULT,
        canary_layers: str = "3,4,12,20,31,38",
        seed: int = 202626,
    ) -> Dict[str, Any]:
        _validate_mode_and_job("c12-canary", job)
        bf16_s1 = f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        bf16_s2 = f"{cache_dir}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
        ple_q8 = f"{cache_dir}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
        unsloth_iq2 = f"{cache_dir}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
        imatrix_p = f"{cache_dir}/imatrix_unsloth.gguf_file"
        cal_pt = f"{cache_dir}/e26_cal_v1.pt"
        deadline_ts = int(time.time()) + 1010
        cmd = (
            "python3 -m nagi_quant.qwen4_moe_canary "
            f"--bf16-shard1 {bf16_s1!r} "
            f"--bf16-shard2 {bf16_s2!r} "
            f"--ple-q8-gguf {ple_q8!r} "
            f"--unsloth-iq2-gguf {unsloth_iq2!r} "
            f"--imatrix-path {imatrix_p!r} "
            f"--cal-pt {cal_pt!r} "
            f"--canary-layers {canary_layers!r} "
            f"--seed {int(seed)} "
            f"--deadline-ts {deadline_ts} "
            "--out-json $OUT/e26_canary_summary.json"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=1050, hw_label="H200-4c-64G-e26-c12-canary")

    @app.local_entrypoint()
    def modal_main(
        mode: str = "c0-cache",
        job: str = "e26_qwen4_c0_v1",
        dry_run: bool = False,
        cache_dir: str = CACHE_DIR_DEFAULT,
        hf_repo: str = HF_GGUF_REPO_DEFAULT,
        model_id: str = HF_MODEL_ID_DEFAULT,
        cache_root: str = "/results/cache",
        bench_dir: str = "/results/cache/benchmarks",
        canary_layers: str = "3,4,12,20,31,38",
        seed: int = 202626,
    ) -> None:
        _validate_mode_and_job(mode, job)
        if dry_run:
            report = _dry_run_report(
                mode=mode,
                job=job,
                cache_dir=cache_dir,
                canary_layers=canary_layers,
                seed=seed,
            )
            print(json.dumps(report, indent=2), flush=True)
            if not report["bundle_valid"]:
                raise SystemExit(
                    f"Dry-run bundle check FAILED — missing: {report['missing_bundle_items']}"
                )
            return
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        if mode == "c0-cache":
            res = run_c0_cache.remote(
                job=job,
                bundle_b64=b64,
                cache_dir=cache_dir,
                hf_repo=hf_repo,
                model_id=model_id,
                cache_root=cache_root,
                bench_dir=bench_dir,
                seed=seed,
            )
        elif mode == "c12-canary":
            res = run_c12_canary.remote(
                job=job,
                bundle_b64=b64,
                cache_dir=cache_dir,
                canary_layers=canary_layers,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown mode: {mode!r} (expected c0-cache|c12-canary)")
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="E26 Qwen4-35B-A3B Phase-1 Canary Modal Launcher (supports local --dry-run)"
    )
    p.add_argument("--mode", choices=VALID_MODES, default="c12-canary")
    p.add_argument("--job", type=str, default="e26_qwen4_canary_dryrun")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cache-dir", type=str, default=CACHE_DIR_DEFAULT)
    p.add_argument("--canary-layers", type=str, default="3,4,12,20,31,38")
    p.add_argument("--seed", type=int, default=202626)
    args = p.parse_args(argv)
    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_e26_qwen4_canary.py "
            "--mode <c0-cache|c12-canary> --job <job_id>` (pass `--dry-run` for local $0.00 validation)."
        )
    report = _dry_run_report(
        mode=args.mode,
        job=args.job,
        cache_dir=args.cache_dir,
        canary_layers=args.canary_layers,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["bundle_valid"]:
        raise SystemExit(
            f"Dry-run bundle check FAILED — missing: {report['missing_bundle_items']}"
        )


if __name__ == "__main__":
    cli_main()
