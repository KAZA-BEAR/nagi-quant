"""Detached, Server-Bounded Modal Orchestrator for `Nagi-v3-Omega` Dual-Harvest Compilation.

- Reuses the exact cached `spin_image` (`ghcr.io/ggml-org/llama.cpp:full-cuda` + `torch==2.6.0` -> 0s rebuild!).
- Strict server-side timeout, `retries=0`, `max_containers=1`, `single_use_containers=True`, replay guard,
  and atomic `status.json` + `compute.json` + `vol.commit()`.
- Built-in `--dry-run` validator (`$0.00` GPU spend, runs locally without Modal auth) verifying config,
  exact `731`-tensor byte budgets for BOTH `3.0945 bpw` (`10,774,552,352 B`) & `4.50 bpw` (`<= 15.69 GB`),
  H200 VRAM bounds, and USD cost estimate!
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
from typing import Any, Dict, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "nagi-v3-omega"
VOLUME_NAME = "unilut3-results"

BUNDLE_ITEMS = [
    "src/predictive_bridge.py",
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/nagi_v3_omega.py",
    "src/nagi_quant/sbdwr_q2_upgrade.py",
    "src/nagi_quant/crown5_eval.py",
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


def _validate_omega_flags_inline(
    *,
    cdq_passes: int = 2,
    lmhead_row_chunk: int = 202_048,
    enable_p_res: bool = False,
    ack_breaks_mmproj_dflash: bool = False,
    target_tier: str = "3p095",
    dual_harvest: bool = True,
) -> None:
    """Zero-import server-side flag guard (safe BEFORE `bundle_b64` unpacks `nagi_quant`!)."""
    if target_tier not in ("3p095", "2p38"):
        raise ValueError(f"target_tier must be '3p095' or '2p38', got {target_tier!r}")
    if target_tier == "2p38" and dual_harvest:
        raise ValueError("target_tier='2p38' requires dual_harvest=False (--no-dual-harvest)")
    if enable_p_res and not ack_breaks_mmproj_dflash:
        raise ValueError(
            "--enable-p-res breaks stock --mmproj vision, DFlash-2 drafting, LoRAs, and --embedding! "
            "Pass --ack-breaks-mmproj-dflash explicitly to acknowledge ecosystem breakage."
        )
    if int(cdq_passes) < 0:
        raise ValueError(f"cdq_passes must be >= 0, got {cdq_passes}")
    if int(lmhead_row_chunk) <= 0:
        raise ValueError(f"lmhead_row_chunk must be > 0, got {lmhead_row_chunk}")


def _resolve_modal_q2_flags(
    mode: str,
    sbdwr_q2: Optional[bool],
    uniform_token_weights: Optional[bool],
) -> Tuple[bool, bool]:
    """Resolve `modal_main` tri-state Q2 flags: `compile-q2` defaults True unless explicitly overridden."""
    eff_sbdwr = (mode == "compile-q2") if sbdwr_q2 is None else bool(sbdwr_q2)
    eff_uniform = (mode == "compile-q2") if uniform_token_weights is None else bool(uniform_token_weights)
    return eff_sbdwr, eff_uniform


def _dry_run_report(
    *,
    dual_harvest: bool = True,
    enable_p_res: bool = False,
    ack_breaks_mmproj_dflash: bool = False,
    cdq_passes: int = 2,
    lmhead_row_chunk: int = 202_048,
    sbdwr_q2: bool = False,
    uniform_token_weights: bool = False,
    target_tier: str = "3p095",
) -> Dict[str, Any]:
    _validate_omega_flags_inline(
        cdq_passes=cdq_passes,
        lmhead_row_chunk=lmhead_row_chunk,
        enable_p_res=enable_p_res,
        ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
        target_tier=target_tier,
        dual_harvest=dual_harvest,
    )
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from nagi_quant.nagi_v3_omega import OmegaConfig, run_dry_run_audit

    cfg = OmegaConfig(
        cdq_passes=cdq_passes,
        lmhead_row_chunk=lmhead_row_chunk,
        dual_harvest=dual_harvest,
        enable_p_res=enable_p_res,
        ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
        sbdwr_q2=sbdwr_q2,
        uniform_token_weights=uniform_token_weights,
        target_tier=target_tier,
    )
    audit = run_dry_run_audit(cfg)
    missing_items = [rel for rel in BUNDLE_ITEMS if not (REPO_ROOT / rel).exists()]
    assert not missing_items, f"Missing required bundle files: {missing_items}"
    audit["modal_app"] = APP_NAME
    audit["modal_volume"] = VOLUME_NAME
    audit["bundle_files"] = list(BUNDLE_ITEMS)
    is_compile_q2 = (not dual_harvest) or (target_tier == "2p38")
    audit["server_bounds"] = {
        "gpu": "H200",
        "timeout_s": 4500 if is_compile_q2 else 5400,
        "work_s": 4200 if is_compile_q2 else 5100,
        "retries": 0,
        "max_containers": 1,
        "single_use_containers": True,
    }
    return audit


# Guard Modal definitions so local `--dry-run` works cleanly even without modal installed or authenticated!
try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # Exact match to modal_apex.py / modal_crown5.py cached spin_image -> 0s rebuild!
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
                proc.wait(timeout=60)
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
        cpu=4.0,
        memory=16384,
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
    def omega_prep_v4_cpu(
        job: str,
        bundle_b64: str,
        domain_pools_dir: str,
        eval_dir: str,
        tokenizer_path: str = "",
        guard_per_domain: int = 32,
        seed: int = 202628,
    ) -> Dict[str, Any]:
        flags = [
            f"--domain-pools-dir {domain_pools_dir!r}",
            f"--eval-dir {eval_dir!r}",
            "--out $OUT/prep_v4.pt",
            f"--guard-per-domain {int(guard_per_domain)}",
            f"--seed {int(seed)}",
        ]
        if tokenizer_path:
            flags.append(f"--tokenizer-path {tokenizer_path!r}")
        cmd = "python3 -m nagi_quant.nagi_v3_omega prep-v4 " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=1560, hw_label="CPU-4c-16G-omega-prep-v4")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=8.0,
        memory=98304,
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
    def omega_prep_v4_h200(
        job: str,
        bundle_b64: str,
        domain_pools_dir: str,
        eval_dir: str,
        bf16_gguf: str,
        tokenizer_path: str = "",
        guard_per_domain: int = 32,
        seed: int = 202628,
    ) -> Dict[str, Any]:
        flags = [
            f"--domain-pools-dir {domain_pools_dir!r}",
            f"--eval-dir {eval_dir!r}",
            f"--bf16-gguf {bf16_gguf!r}",
            "--out $OUT/prep_v4.pt",
            f"--guard-per-domain {int(guard_per_domain)}",
            f"--seed {int(seed)}",
            "--compute-margin-weights",
        ]
        if tokenizer_path:
            flags.append(f"--tokenizer-path {tokenizer_path!r}")
        cmd = "python3 -m nagi_quant.nagi_v3_omega prep-v4 " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=1560, hw_label="H200-8c-96G-omega-prep-v4")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=8.0,
        memory=98304,
        volumes={"/results": vol},
        timeout=5400,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def omega_compile_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        base_gguf: str,
        prep_v4_pt: str,
        cdq_passes: int = 2,
        lmhead_row_chunk: int = 202_048,
        dual_harvest: bool = True,
        enable_p_res: bool = False,
        ack_breaks_mmproj_dflash: bool = False,
        sbdwr_q2: bool = False,
        uniform_token_weights: bool = False,
        target_tier: str = "3p095",
    ) -> Dict[str, Any]:
        # Validate flags inline BEFORE unpacking bundle_b64 (zero premature `nagi_quant` import!).
        _validate_omega_flags_inline(
            cdq_passes=cdq_passes,
            lmhead_row_chunk=lmhead_row_chunk,
            enable_p_res=enable_p_res,
            ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
            target_tier=target_tier,
            dual_harvest=dual_harvest,
        )
        flags = [
            f"--bf16-gguf {bf16_gguf!r}",
            f"--base-gguf {base_gguf!r}",
            f"--prep-v4-pt {prep_v4_pt!r}",
            "--out $OUT",
            f"--cdq-passes {int(cdq_passes)}",
            f"--lmhead-row-chunk {int(lmhead_row_chunk)}",
            f"--target-tier {target_tier!r}",
        ]
        if not dual_harvest:
            flags.append("--no-dual-harvest")
        if enable_p_res:
            flags.append("--enable-p-res")
        if ack_breaks_mmproj_dflash:
            flags.append("--ack-breaks-mmproj-dflash")
        if sbdwr_q2:
            flags.append("--sbdwr-q2")
        if uniform_token_weights:
            flags.append("--uniform-token-weights")
        cmd = "python3 -m nagi_quant.nagi_v3_omega compile " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=5100, hw_label="H200-8c-96G-omega-compile")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=8.0,
        memory=98304,
        volumes={"/results": vol},
        timeout=4500,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def omega_compile_q2_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        base_gguf: str,
        prep_v4_pt: str,
        cdq_passes: int = 2,
        lmhead_row_chunk: int = 202_048,
        sbdwr_q2: bool = True,
        uniform_token_weights: bool = True,
        target_tier: str = "3p095",
    ) -> Dict[str, Any]:
        """Server-bounded (timeout=4500s, work_s=4200s) single-harvest Q2-only H200 compiler for E25 (`3p095` & `2p38`)."""
        _validate_omega_flags_inline(
            cdq_passes=cdq_passes,
            lmhead_row_chunk=lmhead_row_chunk,
            enable_p_res=False,
            ack_breaks_mmproj_dflash=False,
            target_tier=target_tier,
            dual_harvest=False,
        )
        flags = [
            f"--bf16-gguf {bf16_gguf!r}",
            f"--base-gguf {base_gguf!r}",
            f"--prep-v4-pt {prep_v4_pt!r}",
            "--out $OUT",
            f"--cdq-passes {int(cdq_passes)}",
            f"--lmhead-row-chunk {int(lmhead_row_chunk)}",
            f"--target-tier {target_tier!r}",
            "--no-dual-harvest",
        ]
        if sbdwr_q2:
            flags.append("--sbdwr-q2")
        if uniform_token_weights:
            flags.append("--uniform-token-weights")
        cmd = "python3 -m nagi_quant.nagi_v3_omega compile " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=4200, hw_label="H200-8c-96G-e25-compile-q2")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=49152,
        volumes={"/results": vol},
        timeout=2880,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def omega_compile_ctrl2p38_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        base_gguf: str,
        prep_v4_pt: str,
        cdq_passes: int = 1,
        lmhead_row_chunk: int = 202_048,
        uniform_token_weights: bool = True,
    ) -> Dict[str, Any]:
        """Lean H200 (4c-48G, timeout=2880s, work_s=2640s) exact byte-matched Control-2.38 compiler (sbdwr_q2=False)."""
        _validate_omega_flags_inline(
            cdq_passes=cdq_passes,
            lmhead_row_chunk=lmhead_row_chunk,
            enable_p_res=False,
            ack_breaks_mmproj_dflash=False,
            target_tier="2p38",
            dual_harvest=False,
        )
        flags = [
            f"--bf16-gguf {bf16_gguf!r}",
            f"--base-gguf {base_gguf!r}",
            f"--prep-v4-pt {prep_v4_pt!r}",
            "--out $OUT",
            f"--cdq-passes {int(cdq_passes)}",
            f"--lmhead-row-chunk {int(lmhead_row_chunk)}",
            "--target-tier '2p38'",
            "--no-dual-harvest",
        ]
        if uniform_token_weights:
            flags.append("--uniform-token-weights")
        cmd = "python3 -m nagi_quant.nagi_v3_omega compile " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=2640, hw_label="H200-4c-48G-e25-ctrl-2p38")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=49152,
        volumes={"/results": vol},
        timeout=780,
        startup_timeout=120,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def omega_tier012_single_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        omega_3p095_gguf: str = "",
        primary_tag: str = "ctrl_2p38",
        kld_chunks: int = 64,
        hf_repo: str = "",
        hf_file: str = "",
    ) -> Dict[str, Any]:
        """Lean single-model H200 (4c-48G, timeout=780s, work_s=660s) Tier-0/1/2 gate (optional HF download)."""
        pre = ""
        target_gguf = omega_3p095_gguf
        if hf_repo and hf_file:
            import shlex

            cache_dir = "/results/cache/glimmer_ggufs"
            target_gguf = f"{cache_dir}/{hf_file}"
            dl_code = (
                f"from pathlib import Path; from huggingface_hub import hf_hub_download; "
                f"Path({cache_dir!r}).mkdir(parents=True, exist_ok=True); "
                f"p = hf_hub_download(repo_id={hf_repo!r}, filename={hf_file!r}, local_dir={cache_dir!r}); "
                f"print('[hf_download] ready:', p, Path(p).stat().st_size, flush=True)"
            )
            pre = "python3 -c " + shlex.quote(dl_code) + " && "
        if not target_gguf:
            raise ValueError("Provide either omega_3p095_gguf or both hf_repo and hf_file")
        flags = [
            f"--bf16-gguf {bf16_gguf!r}",
            f"--omega-3p095-gguf {target_gguf!r}",
            f"--primary-tag {primary_tag!r}",
            "--out $OUT",
            f"--kld-chunks {int(kld_chunks)}",
        ]
        cmd = pre + "python3 -m nagi_quant.nagi_v3_omega tier012-gate " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=660, hw_label="H200-4c-48G-tier012-single")

    @app.function(
        image=spin_image,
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
    def omega_prep_v4_vol_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        parallel: int = 32,
        guard_per_domain: int = 32,
        seed: int = 202628,
    ) -> Dict[str, Any]:
        cmd = (
            "python3 -m nagi_quant.nagi_v3_omega prep-v4-vol "
            f"--bf16-gguf {bf16_gguf!r} --out $OUT/prep_v4.pt "
            f"--parallel {int(parallel)} --guard-per-domain {int(guard_per_domain)} --seed {int(seed)}"
        )
        return _exec_bounded(job, bundle_b64, cmd, work_s=900, hw_label="H200-4c-64G-omega-prep-v4-vol")

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=16.0,
        memory=65536,
        volumes={"/results": vol},
        timeout=2100,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def omega_tier012_gate_h200(
        job: str,
        bundle_b64: str,
        bf16_gguf: str,
        omega_3p095_gguf: str,
        omega_4p50_gguf: str = "",
        unsloth_q4_gguf: str = "",
        unsloth_iq2_gguf: str = "",
        ctrl_gguf: str = "",
        ctrl_tag: str = "ctrl_2p38",
        primary_tag: str = "omega_3p095",
        stock_iq2_imatrix: str = "",
        kld_chunks: int = 64,
    ) -> Dict[str, Any]:
        flags = [
            f"--bf16-gguf {bf16_gguf!r}",
            f"--omega-3p095-gguf {omega_3p095_gguf!r}",
            f"--primary-tag {primary_tag!r}",
            "--out $OUT",
            f"--kld-chunks {int(kld_chunks)}",
        ]
        if ctrl_gguf:
            flags.append(f"--ctrl-gguf {ctrl_gguf!r}")
            flags.append(f"--ctrl-tag {ctrl_tag!r}")
        if omega_4p50_gguf:
            flags.append(f"--omega-4p50-gguf {omega_4p50_gguf!r}")
        if unsloth_q4_gguf:
            flags.append(f"--unsloth-q4-gguf {unsloth_q4_gguf!r}")
        if unsloth_iq2_gguf:
            flags.append(f"--unsloth-iq2-gguf {unsloth_iq2_gguf!r}")
        if stock_iq2_imatrix:
            flags.append(f"--stock-iq2-imatrix {stock_iq2_imatrix!r}")
        cmd = "LLAMA_QUANT_THREADS=16 python3 -m nagi_quant.nagi_v3_omega tier012-gate " + " ".join(flags)
        return _exec_bounded(job, bundle_b64, cmd, work_s=1800, hw_label="H200-16c-64G-omega-tier012-gate")

    @app.local_entrypoint()
    def modal_main(
        job: str = "nagi_v3_omega_dryrun",
        mode: str = "compile",
        dry_run: bool = False,
        bf16_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf",
        base_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
        prep_v4_pt: str = "/results/omega_prep_v4_v4/prep_v4.pt",
        domain_pools_dir: str = "/results/omega_domain_pools",
        eval_dir: str = "/results/crown5_prep_v1",
        tokenizer_path: str = "",
        guard_per_domain: int = 32,
        seed: int = 202628,
        parallel: int = 64,
        cdq_passes: int = 2,
        lmhead_row_chunk: int = 202_048,
        dual_harvest: bool = True,
        enable_p_res: bool = False,
        ack_breaks_mmproj_dflash: bool = False,
        sbdwr_q2: Optional[bool] = None,
        uniform_token_weights: Optional[bool] = None,
        target_tier: str = "3p095",
        omega_3p095_gguf: str = "",
        primary_tag: str = "omega_3p095",
        ctrl_gguf: str = "",
        ctrl_tag: str = "ctrl_2p38",
        omega_4p50_gguf: str = "",
        unsloth_q4_gguf: str = "",
        unsloth_iq2_gguf: str = "",
        stock_iq2_imatrix: str = "",
        kld_chunks: int = 64,
        hf_repo: str = "",
        hf_file: str = "",
    ) -> None:
        eff_sbdwr, eff_uniform = _resolve_modal_q2_flags(mode, sbdwr_q2, uniform_token_weights)
        eff_dual_harvest = False if mode == "compile-q2" else bool(dual_harvest)
        _validate_omega_flags_inline(
            cdq_passes=cdq_passes,
            lmhead_row_chunk=lmhead_row_chunk,
            enable_p_res=enable_p_res,
            ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
            target_tier=target_tier,
            dual_harvest=eff_dual_harvest,
        )
        if dry_run or mode == "dry-run":
            audit = _dry_run_report(
                dual_harvest=eff_dual_harvest,
                enable_p_res=enable_p_res,
                ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
                cdq_passes=cdq_passes,
                lmhead_row_chunk=lmhead_row_chunk,
                sbdwr_q2=eff_sbdwr,
                uniform_token_weights=eff_uniform,
                target_tier=target_tier,
            )
            print(json.dumps(audit, indent=2), flush=True)
            return
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        if mode == "prep-v4-vol":
            res = omega_prep_v4_vol_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                parallel=parallel,
                guard_per_domain=guard_per_domain,
                seed=seed,
            )
        elif mode == "tier012-gate":
            res = omega_tier012_gate_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                omega_3p095_gguf=omega_3p095_gguf,
                primary_tag=primary_tag,
                ctrl_gguf=ctrl_gguf,
                ctrl_tag=ctrl_tag,
                omega_4p50_gguf=omega_4p50_gguf,
                unsloth_q4_gguf=unsloth_q4_gguf,
                unsloth_iq2_gguf=unsloth_iq2_gguf,
                stock_iq2_imatrix=stock_iq2_imatrix,
                kld_chunks=kld_chunks,
            )
        elif mode == "prep-v4":
            res = omega_prep_v4_h200.remote(
                job=job,
                bundle_b64=b64,
                domain_pools_dir=domain_pools_dir,
                eval_dir=eval_dir,
                bf16_gguf=bf16_gguf,
                tokenizer_path=tokenizer_path,
                guard_per_domain=guard_per_domain,
                seed=seed,
            )
        elif mode == "prep-v4-cpu":
            res = omega_prep_v4_cpu.remote(
                job=job,
                bundle_b64=b64,
                domain_pools_dir=domain_pools_dir,
                eval_dir=eval_dir,
                tokenizer_path=tokenizer_path,
                guard_per_domain=guard_per_domain,
                seed=seed,
            )
        elif mode == "compile":
            res = omega_compile_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                base_gguf=base_gguf,
                prep_v4_pt=prep_v4_pt,
                cdq_passes=cdq_passes,
                lmhead_row_chunk=lmhead_row_chunk,
                dual_harvest=eff_dual_harvest,
                enable_p_res=enable_p_res,
                ack_breaks_mmproj_dflash=ack_breaks_mmproj_dflash,
                sbdwr_q2=eff_sbdwr,
                uniform_token_weights=eff_uniform,
                target_tier=target_tier,
            )
        elif mode == "compile-q2":
            res = omega_compile_q2_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                base_gguf=base_gguf,
                prep_v4_pt=prep_v4_pt,
                cdq_passes=cdq_passes,
                lmhead_row_chunk=lmhead_row_chunk,
                sbdwr_q2=eff_sbdwr,
                uniform_token_weights=eff_uniform,
                target_tier=target_tier,
            )
        elif mode == "compile-ctrl-2p38":
            res = omega_compile_ctrl2p38_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                base_gguf=base_gguf,
                prep_v4_pt=prep_v4_pt,
                cdq_passes=cdq_passes,
                lmhead_row_chunk=lmhead_row_chunk,
                uniform_token_weights=(True if uniform_token_weights is None else bool(uniform_token_weights)),
            )
        elif mode == "tier012-single":
            res = omega_tier012_single_h200.remote(
                job=job,
                bundle_b64=b64,
                bf16_gguf=bf16_gguf,
                omega_3p095_gguf=omega_3p095_gguf,
                primary_tag=primary_tag,
                kld_chunks=kld_chunks,
                hf_repo=hf_repo,
                hf_file=hf_file,
            )
        else:
            raise ValueError(f"Unknown mode: {mode!r} (expected dry-run|prep-v4-vol|prep-v4|prep-v4-cpu|compile|compile-q2|compile-ctrl-2p38|tier012-gate|tier012-single)")
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    """Standalone local CLI for zero-GPU-spend `--dry-run` validation."""
    p = argparse.ArgumentParser(description="Nagi-v3-Omega Modal Launcher (supports local --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="Validate config, byte budgets, VRAM, and USD estimate ($0)")
    p.add_argument("--no-dual-harvest", action="store_true")
    p.add_argument("--enable-p-res", action="store_true")
    p.add_argument("--ack-breaks-mmproj-dflash", action="store_true")
    p.add_argument("--sbdwr-q2", action="store_true")
    p.add_argument("--uniform-token-weights", action="store_true")
    p.add_argument("--target-tier", choices=("3p095", "2p38"), default="3p095")
    p.add_argument("--cdq-passes", type=int, default=2)
    p.add_argument("--lmhead-row-chunk", type=int, default=202_048)
    args = p.parse_args(argv)
    if not args.dry_run:
        raise SystemExit(
            "Direct cloud launch requires `modal run --detach scripts/modal_nagi_v3_omega.py ...` "
            "(pass `--dry-run` for local $0.00 validation)."
        )
    report = _dry_run_report(
        dual_harvest=not bool(args.no_dual_harvest),
        enable_p_res=bool(args.enable_p_res),
        ack_breaks_mmproj_dflash=bool(args.ack_breaks_mmproj_dflash),
        cdq_passes=int(args.cdq_passes),
        lmhead_row_chunk=int(args.lmhead_row_chunk),
        sbdwr_q2=bool(args.sbdwr_q2),
        uniform_token_weights=bool(args.uniform_token_weights),
        target_tier=str(args.target_tier),
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli_main()
