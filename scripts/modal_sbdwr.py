"""Detached, Server-Bounded Modal Orchestrator for `Nagi-SBDWR` (`E24`) Datamining on `Muse-Glimmer-1.5-30B`.

- Reuses the exact cached `spin_image` from `modal_nagi_v3_omega.py` (`0s` rebuild!).
- Reads `/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf` and
  `/results/omega_prep_v4_v4/prep_v4.pt` directly from Modal Volume `unilut3-results`.
- Enforces server-side `timeout=720`, `work_s=540`, `retries=0`, `max_containers=1`,
  `single_use_containers=True`, replay guard, and atomic `status.json` + `compute.json` + `vol.commit()`.
- Supports local `--dry-run` (`$0.00` cloud spend, no Modal auth required).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "nagi-sbdwr-e24"
VOLUME_NAME = "unilut3-results"

BUNDLE_ITEMS = [
    "src/predictive_bridge.py",
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/nagi_v3_omega.py",
    "src/nagi_quant/sbdwr_datamine.py",
    "src/nagi_quant/sbdwr_universal.py",
]


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            p = repo_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing bundle item: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def _dry_run_report(
    *,
    fit_per_domain: int = 32,
    val_per_domain: int = 24,
    max_seq_len: int = 1024,
    cdq_passes: int = 1,
) -> Dict[str, Any]:
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from nagi_quant.sbdwr_datamine import SBDWRDatamineConfig

    cfg = SBDWRDatamineConfig(
        fit_per_domain=fit_per_domain,
        val_per_domain=val_per_domain,
        max_seq_len=max_seq_len,
        cdq_passes=cdq_passes,
    )
    cfg.validate()
    bundle_bytes = _build_bundle(REPO_ROOT)
    # Peak H200 VRAM projection: X_fit + X_val + mid_val_all (probe) + Sigma_ff (19968^2 FP32) + 1 layer BF16
    fit_tok = 5 * fit_per_domain * max_seq_len
    val_tok = 5 * val_per_domain * max_seq_len
    x_fit_gb = (fit_tok * 6656 * 2) / 1e9
    x_val_gb = (val_tok * 6656 * 2) / 1e9
    mid_val_gb = (val_tok * 19968 * 2) / 1e9
    sigma_ff_gb = (19968 * 19968 * 4) / 1e9
    layer_w_gb = 1.2
    peak_vram_gb = round(x_fit_gb + x_val_gb + mid_val_gb + sigma_ff_gb + layer_w_gb + 3.0, 2)
    return {
        "status": "dry_run_ok",
        "modal_app": APP_NAME,
        "modal_volume": VOLUME_NAME,
        "bundle_files": list(BUNDLE_ITEMS),
        "bundle_gz_bytes": len(bundle_bytes),
        "config": {
            "fit_per_domain": fit_per_domain,
            "val_per_domain": val_per_domain,
            "max_seq_len": max_seq_len,
            "cdq_passes": cdq_passes,
            "max_fit_tokens": fit_tok,
            "max_val_tokens": val_tok,
        },
        "vram_projection_gb": {
            "x_fit_bf16": round(x_fit_gb, 2),
            "x_val_bf16": round(x_val_gb, 2),
            "mid_val_probe_bf16": round(mid_val_gb, 2),
            "sigma_ff_fp32": round(sigma_ff_gb, 2),
            "peak_total_gb": peak_vram_gb,
            "h200_capacity_gb": 141.0,
            "fits_h200_cleanly": peak_vram_gb < 40.0,
        },
        "server_bounds": {
            "gpu": "H200",
            "cpu": 4.0,
            "memory_gib": 64,
            "work_s": 660,
            "timeout_s": 780,
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
    }


try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # Exact byte-for-byte match to modal_nagi_v3_omega.py spin_image -> 0s rebuild!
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
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""),
            "PYTHONPATH": str(root / "src"),
            "HF_HUB_CACHE": "/results/cache/hf_hub",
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
        timeout=780,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def sbdwr_datamine_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        prep_v4_pt: str,
        fit_per_domain: int = 32,
        val_per_domain: int = 24,
        max_seq_len: int = 1024,
        cdq_passes: int = 1,
        seed: int = 202629,
    ) -> Dict[str, Any]:
        cmd = (
            "python3 -m nagi_quant.sbdwr_datamine "
            f"--bf16-gguf {bf16_gguf!r} "
            f"--prep-v4-pt {prep_v4_pt!r} "
            "--out-json $OUT/sbdwr_glimmer30b_datamine.json "
            f"--fit-per-domain {int(fit_per_domain)} "
            f"--val-per-domain {int(val_per_domain)} "
            f"--max-seq-len {int(max_seq_len)} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--seed {int(seed)}"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=660, hw_label="H200-4c-64G-sbdwr-e24")

    @app.function(
        image=spin_image,
        gpu="L4",
        cpu=4.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=900,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def sbdwr_universal_l4(
        job: str,
        bundle_b64: str,
        models: str,
        fit_per_domain: int = 16,
        val_per_domain: int = 10,
        seq_len: int = 512,
        n_probes: int = 6,
        cdq_passes: int = 1,
        seed: int = 202629,
    ) -> Dict[str, Any]:
        cmd = (
            "python3 -m nagi_quant.sbdwr_universal "
            "--out-dir $OUT "
            f"--models {models!r} "
            f"--fit-per-domain {int(fit_per_domain)} "
            f"--val-per-domain {int(val_per_domain)} "
            f"--seq-len {int(seq_len)} "
            f"--n-probes {int(n_probes)} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--seed {int(seed)}"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=720, hw_label="L4-4c-32G-sbdwr-universal")

    @app.function(
        image=spin_image,
        gpu="A100-40GB",
        cpu=4.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=540,
        startup_timeout=120,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def sbdwr_universal_a100(
        job: str,
        bundle_b64: str,
        models: str,
        fit_per_domain: int = 16,
        val_per_domain: int = 10,
        seq_len: int = 512,
        n_probes: int = 4,
        cdq_passes: int = 1,
        seed: int = 202629,
        skip_qproj_quant: bool = False,
    ) -> Dict[str, Any]:
        cmd = (
            "python3 -m nagi_quant.sbdwr_universal "
            "--out-dir $OUT "
            f"--models {models!r} "
            f"--fit-per-domain {int(fit_per_domain)} "
            f"--val-per-domain {int(val_per_domain)} "
            f"--seq-len {int(seq_len)} "
            f"--n-probes {int(n_probes)} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--seed {int(seed)}"
            + (" --skip-qproj-quant" if skip_qproj_quant else "")
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=420, hw_label="A100-40GB-4c-32G-sbdwr-universal")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=32768,
        volumes={"/results": vol},
        timeout=420,
        startup_timeout=120,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def sbdwr_universal_h200(
        job: str,
        bundle_b64: str,
        models: str,
        fit_per_domain: int = 16,
        val_per_domain: int = 10,
        seq_len: int = 512,
        n_probes: int = 4,
        cdq_passes: int = 1,
        seed: int = 202629,
    ) -> Dict[str, Any]:
        cmd = (
            "python3 -m nagi_quant.sbdwr_universal "
            "--out-dir $OUT "
            f"--models {models!r} "
            f"--fit-per-domain {int(fit_per_domain)} "
            f"--val-per-domain {int(val_per_domain)} "
            f"--seq-len {int(seq_len)} "
            f"--n-probes {int(n_probes)} "
            f"--cdq-passes {int(cdq_passes)} "
            f"--seed {int(seed)}"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=300, hw_label="H200-4c-32G-sbdwr-universal")

    @app.local_entrypoint()
    def modal_main(
        job: str = "sbdwr_e24_glimmer30b_v1",
        mode: str = "glimmer30b",
        dry_run: bool = False,
        bf16_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf",
        prep_v4_pt: str = "/results/omega_prep_v4_v4/prep_v4.pt",
        models: str = "Qwen/Qwen3-1.7B,allenai/OLMo-2-0425-1B,Qwen/Qwen2.5-1.5B,HuggingFaceTB/SmolLM2-1.7B,facebook/opt-1.3b,Qwen/Qwen3-4B,Qwen/Qwen3-8B",
        fit_per_domain: int = 32,
        val_per_domain: int = 24,
        max_seq_len: int = 1024,
        seq_len: int = 512,
        n_probes: int = 6,
        cdq_passes: int = 1,
        seed: int = 202629,
        skip_qproj_quant: bool = False,
    ) -> None:
        if dry_run:
            print(
                json.dumps(
                    _dry_run_report(
                        fit_per_domain=fit_per_domain,
                        val_per_domain=val_per_domain,
                        max_seq_len=max_seq_len,
                        cdq_passes=cdq_passes,
                    ),
                    indent=2,
                ),
                flush=True,
            )
            return
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        if mode == "universal":
            res = sbdwr_universal_l4.remote(
                job=job,
                bundle_b64=b64,
                models=models,
                fit_per_domain=fit_per_domain,
                val_per_domain=val_per_domain,
                seq_len=seq_len,
                n_probes=n_probes,
                cdq_passes=cdq_passes,
                seed=seed,
            )
        elif mode == "universal-a100":
            res = sbdwr_universal_a100.remote(
                job=job,
                bundle_b64=b64,
                models=models,
                fit_per_domain=fit_per_domain,
                val_per_domain=val_per_domain,
                seq_len=seq_len,
                n_probes=n_probes,
                cdq_passes=cdq_passes,
                seed=seed,
                skip_qproj_quant=skip_qproj_quant,
            )
        elif mode == "universal-h200":
            res = sbdwr_universal_h200.remote(
                job=job,
                bundle_b64=b64,
                models=models,
                fit_per_domain=fit_per_domain,
                val_per_domain=val_per_domain,
                seq_len=seq_len,
                n_probes=n_probes,
                cdq_passes=cdq_passes,
                seed=seed,
            )
        elif mode == "glimmer30b":
            res = sbdwr_datamine_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                prep_v4_pt=prep_v4_pt,
                fit_per_domain=fit_per_domain,
                val_per_domain=val_per_domain,
                max_seq_len=max_seq_len,
                cdq_passes=cdq_passes,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown mode: {mode!r} (expected glimmer30b|universal)")
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Nagi-SBDWR E24 Modal Launcher (supports local --dry-run)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fit-per-domain", type=int, default=32)
    p.add_argument("--val-per-domain", type=int, default=24)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--cdq-passes", type=int, default=1)
    args = p.parse_args(argv)
    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_sbdwr.py ...` "
            "(pass `--dry-run` for local $0.00 validation)."
        )
    print(
        json.dumps(
            _dry_run_report(
                fit_per_domain=args.fit_per_domain,
                val_per_domain=args.val_per_domain,
                max_seq_len=args.max_seq_len,
                cdq_passes=args.cdq_passes,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli_main()
