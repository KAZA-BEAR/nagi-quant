"""Lean, Cost-Optimized Modal Runner for Nagi Crown 5-Suite Paired Evaluation.

- GPU containers reuse the EXACT cached `spin_image` from `modal_sprint.py` (0s rebuild!).
- CPU prep & official grading run on cheap CPU-only containers (`cpu_image`, 0 GPU spend!).
- Strict server-side timeout, retries=0, max_containers=1, explicit resume flag, and atomic Volume commits.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict

import modal

APP_NAME = "nagi-crown5-eval"
VOLUME_NAME = "unilut3-results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# EXACT match to modal_sprint.py `spin_image` -> 0s rebuild on GPU containers!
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

# Cheap CPU-only image extending cached gpu_image with official EvalPlus + Google IFEval graders + numba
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


def _bundle_crown5(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in ("src/nagi_quant/__init__.py", "src/nagi_quant/crown5_eval.py"):
            p = repo_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing bundle file: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def _run_bounded(
    job: str,
    bundle_b64: str,
    cmd: str,
    work_s: int,
    hw_label: str,
    allow_resume: bool = False,
    omp_threads: int = 2,
) -> Dict[str, object]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists() and not allow_resume:
        return {"status": "refused", "why": f"/results/{job} exists (pass --resume to continue)"}
    out.mkdir(parents=True, exist_ok=True)

    root = Path("/root/proj")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(root)

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "XDG_CACHE_HOME": "/results/cache/xdg",
        "OMP_NUM_THREADS": str(omp_threads),
        "OPENBLAS_NUM_THREADS": str(omp_threads),
        "MKL_NUM_THREADS": str(omp_threads),
        "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": str(root / "src"),
        "OUT": str(out),
    }
    print(f"[{hw_label}] + {cmd}", flush=True)
    proc = subprocess.Popen(["bash", "-lc", cmd], env=env, start_new_session=True)
    rc: int
    status: str
    try:
        rc = proc.wait(timeout=work_s)
        status = "ok" if rc == 0 else "failed"
    except subprocess.TimeoutExpired:
        print(f"[{hw_label}] Soft deadline ({work_s}s) hit — sending SIGTERM to process group...", flush=True)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            rc = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait(timeout=15)
        status = "deadline"
    finally:
        dt = round(time.time() - t0, 2)
        st_payload = {"job": job, "hw": hw_label, "status": status if "status" in locals() else "error", "rc": rc if "rc" in locals() else -1, "elapsed_s": dt, "cmd": cmd}
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps(st_payload, indent=2), encoding="utf-8")
        os.replace(tmp, out / "status.json")
        vol.commit()
    return st_payload


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=900,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_prep_cpu(job: str, bundle_b64: str, ruler_samples: int = 32, ruler_lengths: str = "4096,8192,16384,32768") -> Dict[str, object]:
    cmd = (
        f"python3 -m nagi_quant.crown5_eval prep --out $OUT "
        f"--ruler-samples {int(ruler_samples)} --ruler-lengths {ruler_lengths!r}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=780, hw_label="CPU-4c16G", omp_threads=4)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=1500,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_kld_h200(job: str, bundle_b64: str, prep_dir: str, chunks: int = 64, canary: bool = False) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval kld --prep-dir /results/{prep_dir} --out $OUT "
        f"--chunks {int(chunks)} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=(360 if canary else 1320), hw_label="H200-2c24G", omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=600,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_canary_h200(job: str, bundle_b64: str, prep_dir: str) -> Dict[str, object]:
    """Run paired 10-item Canary across ALL 4 gen suites (EvalPlus, IFEval, LCB, RULER 4K-32K) for BOTH models."""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT/nagi_v2 "
        f"--gguf '/results/e22_s2_sota_v1/Muse-Glimmer-1.5-30B-Nagi-v2-SOTA-S2.gguf' --model-tag nagi_v2 "
        f"--suites 'evalplus,ifeval,livecodebench,ruler' --parallel 16 --work-s 240 --canary && "
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT/unsloth "
        f"--gguf '/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf' --model-tag unsloth "
        f"--suites 'evalplus,ifeval,livecodebench,ruler' --parallel 16 --work-s 240 --canary"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=510, hw_label="H200-2c24G-Canary", allow_resume=False, omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=750,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_gen_780_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    gguf: str,
    model_tag: str,
    suites: str,
    parallel: int = 64,
    work_s: int = 710,
    canary: bool = False,
    resume_from: str = "",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    eff_work = min(int(work_s), 710)
    gpath = gguf if gguf.startswith("/") else f"/results/{gguf}"
    rf = ",".join(d if d.startswith("/") else f"/results/{d}" for d in resume_from.split(",") if d.strip())
    rflag = f"--resume-from {rf!r}" if rf else ""
    lflag = f"--ruler-limit-per-task {int(ruler_limit)}" if ruler_limit > 0 else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT "
        f"--gguf {gpath!r} --model-tag {model_tag} --suites {suites!r} "
        f"--parallel {int(parallel)} --work-s {eff_work - 45} --ifeval-n-samples {int(ifeval_n)} --lcb-n {int(lcb_n)} "
        f"{rflag} {lflag} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=eff_work, hw_label="H200-2c24G-780", allow_resume=False, omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=900,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_gen_900_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    gguf: str,
    model_tag: str,
    suites: str,
    parallel: int = 64,
    work_s: int = 750,
    canary: bool = False,
    resume_from: str = "",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    eff_work = min(int(work_s), 780)
    gpath = gguf if gguf.startswith("/") else f"/results/{gguf}"
    rf = ",".join(d if d.startswith("/") else f"/results/{d}" for d in resume_from.split(",") if d.strip())
    rflag = f"--resume-from {rf!r}" if rf else ""
    lflag = f"--ruler-limit-per-task {int(ruler_limit)}" if ruler_limit > 0 else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT "
        f"--gguf {gpath!r} --model-tag {model_tag} --suites {suites!r} "
        f"--parallel {int(parallel)} --work-s {eff_work - 60} --ifeval-n-samples {int(ifeval_n)} --lcb-n {int(lcb_n)} "
        f"{rflag} {lflag} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=eff_work, hw_label="H200-2c24G-900", allow_resume=False, omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_gen_1200_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    gguf: str,
    model_tag: str,
    suites: str,
    parallel: int = 64,
    work_s: int = 1050,
    canary: bool = False,
    resume_from: str = "",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    eff_work = min(int(work_s), 1080)
    gpath = gguf if gguf.startswith("/") else f"/results/{gguf}"
    rf = ",".join(d if d.startswith("/") else f"/results/{d}" for d in resume_from.split(",") if d.strip())
    rflag = f"--resume-from {rf!r}" if rf else ""
    lflag = f"--ruler-limit-per-task {int(ruler_limit)}" if ruler_limit > 0 else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT "
        f"--gguf {gpath!r} --model-tag {model_tag} --suites {suites!r} "
        f"--parallel {int(parallel)} --work-s {eff_work - 70} --ifeval-n-samples {int(ifeval_n)} --lcb-n {int(lcb_n)} "
        f"{rflag} {lflag} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=eff_work, hw_label="H200-2c24G-1200", allow_resume=False, omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_gen_1800_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    gguf: str,
    model_tag: str,
    suites: str,
    parallel: int = 64,
    work_s: int = 1620,
    canary: bool = False,
    resume_from: str = "",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    eff_work = min(int(work_s), 1650)
    gpath = gguf if gguf.startswith("/") else f"/results/{gguf}"
    rf = ",".join(d if d.startswith("/") else f"/results/{d}" for d in resume_from.split(",") if d.strip())
    rflag = f"--resume-from {rf!r}" if rf else ""
    lflag = f"--ruler-limit-per-task {int(ruler_limit)}" if ruler_limit > 0 else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT "
        f"--gguf {gpath!r} --model-tag {model_tag} --suites {suites!r} "
        f"--parallel {int(parallel)} --work-s {eff_work - 90} --ifeval-n-samples {int(ifeval_n)} --lcb-n {int(lcb_n)} "
        f"{rflag} {lflag} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=eff_work, hw_label="H200-2c24G-1800", allow_resume=False, omp_threads=2)


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    timeout=2700,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_gen_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    gguf: str,
    model_tag: str,
    suites: str,
    parallel: int = 64,
    work_s: int = 2400,
    canary: bool = False,
    resume_from: str = "",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
) -> Dict[str, object]:
    cflag = "--canary" if canary else ""
    eff_work = min(int(work_s), 2520)
    gpath = gguf if gguf.startswith("/") else f"/results/{gguf}"
    rf = ",".join(d if d.startswith("/") else f"/results/{d}" for d in resume_from.split(",") if d.strip())
    rflag = f"--resume-from {rf!r}" if rf else ""
    lflag = f"--ruler-limit-per-task {int(ruler_limit)}" if ruler_limit > 0 else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval gen --prep-dir /results/{prep_dir} --out $OUT "
        f"--gguf {gpath!r} --model-tag {model_tag} --suites {suites!r} "
        f"--parallel {int(parallel)} --work-s {eff_work - 90} --ifeval-n-samples {int(ifeval_n)} --lcb-n {int(lcb_n)} "
        f"{rflag} {lflag} {cflag}"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=eff_work, hw_label="H200-2c24G", allow_resume=False, omp_threads=2)


@app.function(
    image=cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=1500,
    retries=0,
    max_containers=1,
    volumes={"/results": vol},
)
def crown5_grade_cpu(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    nagi_dirs: str,
    unsloth_dirs: str,
    kld_json: str = "",
) -> Dict[str, object]:
    nd = ",".join(d if d.startswith("/") else f"/results/{d}" for d in nagi_dirs.split(",") if d.strip())
    ud = ",".join(d if d.startswith("/") else f"/results/{d}" for d in unsloth_dirs.split(",") if d.strip())
    kj = (kld_json if kld_json.startswith("/") else f"/results/{kld_json}") if kld_json.strip() else ""
    kflag = f"--kld-json {kj!r}" if kj else ""
    cmd = (
        f"python3 -m nagi_quant.crown5_eval grade --prep-dir /results/{prep_dir} --out $OUT "
        f"--nagi-dirs {nd!r} --unsloth-dirs {ud!r} {kflag} --workers 8"
    )
    return _run_bounded(job, bundle_b64, cmd, work_s=1320, hw_label="CPU-8c16G", omp_threads=2)


@app.local_entrypoint()
def main(
    action: str,
    job: str,
    prep_dir: str = "crown5_prep_v1",
    gguf: str = "",
    model_tag: str = "nagi_v2",
    suites: str = "evalplus,ifeval",
    parallel: int = 64,
    work_s: int = 2400,
    chunks: int = 64,
    ruler_samples: int = 32,
    ruler_lengths: str = "4096,8192,16384,32768",
    ruler_limit: int = 0,
    ifeval_n: int = 1,
    lcb_n: int = 1,
    nagi_dirs: str = "",
    unsloth_dirs: str = "",
    kld_json: str = "",
    resume_from: str = "",
    canary: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    b64 = base64.b64encode(_bundle_crown5(repo_root)).decode("ascii")
    if action == "prep_cpu":
        res = crown5_prep_cpu.remote(job=job, bundle_b64=b64, ruler_samples=ruler_samples, ruler_lengths=ruler_lengths)
    elif action == "canary_h200":
        res = crown5_canary_h200.remote(job=job, bundle_b64=b64, prep_dir=prep_dir)
    elif action == "kld_h200":
        res = crown5_kld_h200.remote(job=job, bundle_b64=b64, prep_dir=prep_dir, chunks=chunks, canary=canary)
    elif action in ("gen_h200", "gen_1800_h200", "gen_1200_h200", "gen_900_h200", "gen_780_h200"):
        if not gguf:
            gguf = (
                "/results/e22_s2_sota_v1/Muse-Glimmer-1.5-30B-Nagi-v2-SOTA-S2.gguf"
                if model_tag == "nagi_v2"
                else "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
            )
        if action == "gen_780_h200":
            res = crown5_gen_780_h200.remote(
                job=job, bundle_b64=b64, prep_dir=prep_dir, gguf=gguf,
                model_tag=model_tag, suites=suites, parallel=parallel,
                work_s=work_s, canary=canary, resume_from=resume_from,
                ruler_limit=ruler_limit, ifeval_n=ifeval_n, lcb_n=lcb_n,
            )
        elif action == "gen_900_h200":
            res = crown5_gen_900_h200.remote(
                job=job, bundle_b64=b64, prep_dir=prep_dir, gguf=gguf,
                model_tag=model_tag, suites=suites, parallel=parallel,
                work_s=work_s, canary=canary, resume_from=resume_from,
                ruler_limit=ruler_limit, ifeval_n=ifeval_n, lcb_n=lcb_n,
            )
        elif action == "gen_1200_h200":
            res = crown5_gen_1200_h200.remote(
                job=job, bundle_b64=b64, prep_dir=prep_dir, gguf=gguf,
                model_tag=model_tag, suites=suites, parallel=parallel,
                work_s=work_s, canary=canary, resume_from=resume_from,
                ruler_limit=ruler_limit, ifeval_n=ifeval_n, lcb_n=lcb_n,
            )
        else:
            fn = crown5_gen_1800_h200 if action == "gen_1800_h200" else crown5_gen_h200
            res = fn.remote(
                job=job, bundle_b64=b64, prep_dir=prep_dir, gguf=gguf,
                model_tag=model_tag, suites=suites, parallel=parallel,
                work_s=work_s, canary=canary, resume_from=resume_from, ruler_limit=ruler_limit,
                ifeval_n=ifeval_n, lcb_n=lcb_n,
            )
    elif action == "grade_cpu":
        res = crown5_grade_cpu.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir,
            nagi_dirs=nagi_dirs, unsloth_dirs=unsloth_dirs, kld_json=kld_json,
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2), flush=True)
