"""Detached, Server-Bounded Modal Orchestrator for Qwen4-35B-A3B Boundary Law #36 Graft, PPL & HF v2 Release.

- Reuses the EXACT byte-for-byte `spin_image` from `scripts/modal_e27_qwen4.py:1077-1099` (`0s` cached image!).
- Enforces ALL `modal` skill guardrails:
    * `retries=0`, `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`,
      `single_use_containers=True`, `max_containers=1`, `startup_timeout=300`.
    * Explicit `timeout` (`1140s` for `work_s=960` on `graft_and_ppl`; `1500s` for `work_s=1200` on `hf_upload_v2`).
    * In-container `WORK_S` deadline + child process-group `SIGTERM -> SIGKILL` + parent self-exit backstop.
    * Replay guard refusing if `/results/<job>/status.json` (or `/results/<job>`) already exists.
    * `PYTHONUNBUFFERED=1`, atomic `law36_v2_report.json` / `hf_upload_v2_summary.json` + `compute.json`,
      and `status.json` written LAST followed immediately by `vol.commit()`.
- Implements 2 bounded stages (`--stage {graft_and_ppl,hf_upload_v2}`):
    1. `graft_and_ppl` (`1x H200`, `cpu=4.0`, `memory=65536`, `work_s=960`, `timeout=1140`):
       Assembles `G2` (`mode="g2_ud4bit"`, `411` UD 3.5 tensors via `UD-Q2_K_XL` + `UD-Q4_K_XL` HTTP-Range)
       and `G1` (`mode="g1_cache_only"`, `291` cached `UD-Q2_K_XL` tensors) for A/B comparison (or automatic
       fallback if HTTP-Range is unavailable), runs full 672-chunk stock `/app/llama-perplexity` WikiText-2
       PPL (`-c 512 -ngl 99 -fa on -b 512`, plus optional C4 PPL if `> 240s` remaining), verifies strict PPL
       gates (`< 7.5509` and `< 7.6934`), persists ONLY the winning `20,514,971,744 B` Shard-1 to
       `/results/<job>/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf`, cleans `/tmp`, and commits.
    2. `hf_upload_v2` (`cpu=4.0`, `memory=16384`, `work_s=1200`, `timeout=1500`, `HF_TOKEN` secret):
       Streams `/results/<graft_job>/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf` directly to
       `nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF` at
       `Nagi-E27-IQ4_XS/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf` (`0 B` local Mac disk!), plus
       updated `README.md`, `assets/*.png`, and updated `SHA256SUMS` (replacing only `IQ4_XS` Shard-1 while
       preserving all other 7 lines verbatim) in ONE atomic `HfApi.create_commit`!
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

APP_NAME = "nagi-qwen4-v2-law36"
VOLUME_NAME = "unilut3-results"

CACHE_DIR_DEFAULT = "/results/cache/qwen4_35b"
DEFAULT_BASE_NAGI_IQ4 = (
    "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf"
)
DEFAULT_UD_Q2_K_XL = (
    f"{CACHE_DIR_DEFAULT}/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
)
DEFAULT_SHARED_Q4_PLE_SHARD2 = (
    f"{CACHE_DIR_DEFAULT}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
)
DEFAULT_WT2_CORPUS = f"{CACHE_DIR_DEFAULT}/eval_corpora/wikitext2_test.txt"
DEFAULT_C4_CORPUS = f"{CACHE_DIR_DEFAULT}/eval_corpora/c4_val.txt"
DEFAULT_UD_Q4_REPO_ID = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_UD_Q4_FILENAME = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

TARGET_HF_REPO_ID = "nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF"
TARGET_SHARD1_FILENAME = "Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf"
TARGET_HF_PATH_IN_REPO = f"Nagi-E27-IQ4_XS/{TARGET_SHARD1_FILENAME}"
LEGACY_V1_IQ4_SHA256 = "d4137bc0b870b804bd8479a938cbae8efaaf675964ce9a1e24901c3c4b4e9ff6"

EXPECTED_NAGI_IQ4_XS_BYTES = 20_514_971_744
GATE_PPL_NAGI_Q2_K_XL = 7.5509
GATE_PPL_UNSLOTH_UD_IQ4_XS = 7.6934
BASELINE_PPL_NAGI_IQ4_XS_V1 = 7.7014

VALID_STAGES = ("graft_and_ppl", "hf_upload_v2")
VALID_CANDIDATE_POLICIES = ("ab_both", "g2_then_g1_fallback", "g2_only", "g1_only")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

BUNDLE_ITEMS: List[str] = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/qwen4_law36_graft.py",
]

STAGE_BOUNDS: Dict[str, Dict[str, Any]] = {
    "graft_and_ppl": {
        "gpu": "H200",
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 65536,
        "memory_gib": 64,
        "work_s": 960,
        "timeout_s": 1140,
        "startup_timeout_s": 300,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
    "hf_upload_v2": {
        "gpu": None,
        "cpu": 4.0,
        "cpu_burst": 4.0,
        "memory_mb": 16384,
        "memory_gib": 16,
        "work_s": 1200,
        "timeout_s": 1500,
        "startup_timeout_s": 300,
        "retries": 0,
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "scaledown_window_s": 2,
        "single_use_containers": True,
    },
}

FALLBACK_MODAL_RATES: Dict[str, float] = {
    "cpu_hour_cost": 0.04730,
    "mem_gib_hour_cost": 0.00800,
    "gpu_hour_cost_h200": 4.99000,
}


# ---------------------------------------------------------------------------
# Ledger Quoting, Fail-Closed Budget Guard & Helpers
# ---------------------------------------------------------------------------

def _validate_job_id(val: str, flag_name: str = "--job") -> None:
    if not _JOB_ID_RE.match(val):
        raise ValueError(f"Invalid {flag_name} {val!r}: must match {_JOB_ID_RE.pattern}")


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
    """Exact `ledger.py` additive Modal cost quote (`GPU + CPU + RAM`)."""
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
    total_hr = (
        gpu_hr
        + eff_cpu * FALLBACK_MODAL_RATES["cpu_hour_cost"]
        + eff_mem * FALLBACK_MODAL_RATES["mem_gib_hour_cost"]
    )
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
        f"--ledger {ledger_path or 'runs/ledger_qwen4_law36.json'} --job {job} "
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
            raise ValueError("Live cloud dispatch REFUSED at $0.00: explicit --budget-cap <usd> is mandatory")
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


def _extract_bundle(bundle_b64: str, dst_root: Path = Path("/root/proj")) -> Path:
    dst_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(dst_root)
    src_dir = str(dst_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return dst_root


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_llama_perplexity_output(text: str) -> Dict[str, Any]:
    """Parse stock `/app/llama-perplexity` final PPL ± SE output."""
    res: Dict[str, Any] = {}
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)", text)
    if m_ppl:
        res["ppl"] = float(m_ppl.group(1))
        res["ppl_se"] = float(m_ppl.group(2))
    m_chunks = re.search(r"perplexity:\s*tokenizing.*?\((\d+)\s*chunks", text, flags=re.IGNORECASE)
    if m_chunks:
        res["n_chunks"] = int(m_chunks.group(1))
    return res


def _stage_split_shard_symlinks(label: str, shard1_path: Path, shard2_ple_path: Path) -> Tuple[Path, Path]:
    if not shard1_path.exists():
        raise FileNotFoundError(f"Shard-1 GGUF not found for {label}: {shard1_path}")
    if not shard2_ple_path.exists():
        raise FileNotFoundError(f"Shard-2 PLE GGUF not found for {label}: {shard2_ple_path}")
    sdir = Path(tempfile.mkdtemp(prefix=f"law36_ppl_shards_{label}_"))
    m = re.match(r"^(.*)-00001-of-00002\.gguf$", shard1_path.name)
    stem = m.group(1) if m else "Qwen4-35B-A3B-Nagi-E27-IQ4_XS"
    st1 = sdir / f"{stem}-00001-of-00002.gguf"
    st2 = sdir / f"{stem}-00002-of-00002.gguf"
    os.symlink(os.path.abspath(str(shard1_path)), str(st1))
    os.symlink(os.path.abspath(str(shard2_ple_path)), str(st2))
    return sdir, st1


def _run_bounded_perplexity(
    ppl_bin: str,
    staged_shard1: Path,
    corpus_path: Path,
    log_path: Path,
    rem_s: float,
    *,
    canary: bool = False,
) -> Dict[str, Any]:
    if rem_s <= 35.0:
        raise TimeoutError(f"Insufficient remaining WORK_S budget ({rem_s:.1f}s) to start llama-perplexity")
    cmd = [
        ppl_bin,
        "-m",
        str(staged_shard1),
        "-f",
        str(corpus_path),
        "-c",
        "512",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-b",
        "512",
    ]
    if canary:
        cmd += ["--chunks", "4"]
    print(f"[law36_ppl] + {' '.join(cmd)} (rem_s={rem_s:.1f}s)", flush=True)
    t_start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        full_out, _ = proc.communicate(timeout=max(30.0, rem_s))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        raise TimeoutError(f"llama-perplexity exceeded WORK_S deadline ({rem_s:.1f}s): {' '.join(cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(full_out or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed (rc={proc.returncode}): {(full_out or '')[-2000:]}")
    parsed = _parse_llama_perplexity_output(full_out or "")
    if "ppl" not in parsed:
        raise RuntimeError(f"Could not parse PPL from llama-perplexity output: {(full_out or '')[-1000:]}")
    parsed["wall_s"] = round(time.time() - t_start, 2)
    parsed["corpus"] = str(corpus_path)
    return parsed


# ---------------------------------------------------------------------------
# In-Container Stage 1 & Stage 2 Implementations
# ---------------------------------------------------------------------------

def _impl_graft_and_ppl(
    *,
    out_dir: Path,
    base_nagi_iq4_path: str,
    ud_q2_k_xl_path: str,
    shard2_ple_path: str,
    wt2_corpus_path: str,
    c4_corpus_path: str,
    ud_q4_repo_id: str,
    ud_q4_filename: str,
    ud_q4_slice_cache_dir: str,
    candidate_policy: str,
    run_c4_if_time: bool,
    enforce_ppl_gates: bool,
    canary: bool,
    deadline_ts: float,
) -> Dict[str, Any]:
    from nagi_quant.qwen4_law36_graft import (
        DONOR2_UD_Q4_150_SET,
        fetch_hf_gguf_tensors_via_http_range,
        parse_gguf_header_file,
        stream_graft_qwen4_shard1,
    )

    if candidate_policy not in VALID_CANDIDATE_POLICIES:
        raise ValueError(f"Unknown --candidate-policy {candidate_policy!r}")

    ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
    if not Path(ppl_bin).exists():
        raise FileNotFoundError(f"llama-perplexity binary not found at {ppl_bin}")

    base_p = Path(base_nagi_iq4_path)
    d1_p = Path(ud_q2_k_xl_path)
    ple_p = Path(shard2_ple_path)
    wt2_p = Path(wt2_corpus_path)
    c4_p = Path(c4_corpus_path)
    for req_label, req_p in (
        ("base_nagi_iq4", base_p),
        ("ud_q2_k_xl", d1_p),
        ("shard2_ple", ple_p),
        ("wikitext2_corpus", wt2_p),
    ):
        if not req_p.exists():
            raise FileNotFoundError(f"Required input {req_label} missing on Modal Volume: {req_p}")

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tmp_work = Path(tempfile.mkdtemp(prefix="qwen4_law36_graft_"))

    candidates_evaluated: Dict[str, Dict[str, Any]] = {}
    candidate_files: Dict[str, Path] = {}
    g2_http_range_error: Optional[str] = None

    try:
        modes_to_run: List[str] = []
        if candidate_policy in ("ab_both", "g2_then_g1_fallback", "g2_only"):
            modes_to_run.append("g2_ud4bit")
        if candidate_policy in ("ab_both", "g1_only"):
            modes_to_run.append("g1_cache_only")

        base_hdr = parse_gguf_header_file(base_p)
        expected_q4_specs = {
            nm: (base_hdr.tensors[nm].qtype_id, base_hdr.tensors[nm].n_bytes)
            for nm in sorted(DONOR2_UD_Q4_150_SET)
        }

        idx = 0
        while idx < len(modes_to_run):
            mode = modes_to_run[idx]
            idx += 1
            rem_before = deadline_ts - time.time()
            if rem_before <= 210.0 and candidates_evaluated:
                print(
                    f"[law36] Skipping secondary candidate {mode} ({rem_before:.1f}s remaining <= 210s)",
                    flush=True,
                )
                break

            cand_dir = tmp_work / mode
            # Unconditionally stash any earlier 20.5 GB candidate out of /tmp via 64 MiB slabs
            if candidate_files:
                for prev_m, prev_p in list(candidate_files.items()):
                    if prev_p.exists() and str(prev_p).startswith(str(tmp_work)):
                        stash_p = out_dir / "ggufs" / f".stash_{prev_m}.gguf.part"
                        stash_p.parent.mkdir(parents=True, exist_ok=True)
                        with prev_p.open("rb") as f_in, stash_p.open("wb") as f_out:
                            while True:
                                slab = f_in.read(64 * 1024 * 1024)
                                if not slab:
                                    break
                                f_out.write(slab)
                            f_out.flush()
                            os.fsync(f_out.fileno())
                        os.unlink(prev_p)
                        candidate_files[prev_m] = stash_p

            cand_gguf = cand_dir / TARGET_SHARD1_FILENAME
            t_g0 = time.time()
            if mode == "g2_ud4bit":
                try:
                    q4_slices = fetch_hf_gguf_tensors_via_http_range(
                        repo_id=ud_q4_repo_id,
                        filename=ud_q4_filename,
                        tensor_names=tuple(sorted(DONOR2_UD_Q4_150_SET)),
                        cache_dir=ud_q4_slice_cache_dir,
                        expected_specs=expected_q4_specs,
                    )
                    graft_res = stream_graft_qwen4_shard1(
                        base_p,
                        d1_p,
                        cand_gguf,
                        mode="g2_ud4bit",
                        ud_q4_range_dict=q4_slices,
                        strict_production=True,
                        verify=True,
                    )
                except Exception as exc:
                    g2_http_range_error = f"{type(exc).__name__}: {exc}"
                    print(f"[law36] G2 HTTP-Range/graft failed: {g2_http_range_error}", flush=True)
                    if candidate_policy == "g2_only":
                        raise
                    if "g1_cache_only" not in modes_to_run:
                        modes_to_run.append("g1_cache_only")
                    continue
            else:
                graft_res = stream_graft_qwen4_shard1(
                    base_p,
                    d1_p,
                    cand_gguf,
                    mode="g1_cache_only",
                    strict_production=True,
                    verify=True,
                )

            graft_wall_s = round(time.time() - t_g0, 2)
            sdir, staged_s1 = _stage_split_shard_symlinks(mode, cand_gguf, ple_p)
            try:
                wt2_res = _run_bounded_perplexity(
                    ppl_bin,
                    staged_s1,
                    wt2_p,
                    logs_dir / f"ppl_wt2_{mode}.log",
                    deadline_ts - time.time(),
                    canary=canary,
                )
            finally:
                shutil.rmtree(sdir, ignore_errors=True)

            candidates_evaluated[mode] = {
                "mode": mode,
                "graft_wall_s": graft_wall_s,
                "wt2": wt2_res,
                "sha256": graft_res["sha256"],
                "header_sha256": graft_res["header_sha256"],
                "bytes": graft_res["bytes"],
                "counts_by_source": graft_res["counts_by_source"],
                "bytes_by_source": graft_res["bytes_by_source"],
                "counts_by_family": graft_res["counts_by_family"],
                "bytes_by_family": graft_res["bytes_by_family"],
                "verification": graft_res["verification"],
            }
            candidate_files[mode] = cand_gguf
            print(
                f"[law36] Candidate {mode}: WT2 PPL = {wt2_res['ppl']:.4f} ± {wt2_res.get('ppl_se', 0.0):.4f} "
                f"(sha256={graft_res['sha256'][:16]}..., graft={graft_wall_s}s, ppl={wt2_res['wall_s']}s)",
                flush=True,
            )

            # Immediately drop any already-dominated candidate file to keep disk footprint minimal
            if len(candidate_files) > 1:
                best_so_far = min(
                    candidates_evaluated.keys(),
                    key=lambda k: float(candidates_evaluated[k]["wt2"]["ppl"]),
                )
                for m_k, p_k in list(candidate_files.items()):
                    if m_k != best_so_far and p_k.exists():
                        os.unlink(p_k)
                        del candidate_files[m_k]

        if not candidates_evaluated:
            raise RuntimeError(f"No Law-36 candidate succeeded (g2_error={g2_http_range_error})")

        winner_mode = min(
            candidates_evaluated.keys(),
            key=lambda k: float(candidates_evaluated[k]["wt2"]["ppl"]),
        )
        winner = candidates_evaluated[winner_mode]
        winner_src_path = candidate_files[winner_mode]

        # Persist ONLY the winning Shard-1 FIRST (before optional C4) via atomic rename or 64 MiB slabs
        final_gguf = out_dir / "ggufs" / TARGET_SHARD1_FILENAME
        final_gguf.parent.mkdir(parents=True, exist_ok=True)
        if winner_src_path.parent == final_gguf.parent:
            os.replace(winner_src_path, final_gguf)
        else:
            tmp_final = final_gguf.with_suffix(".gguf.part")
            with winner_src_path.open("rb") as f_in, tmp_final.open("wb") as f_out:
                while True:
                    slab = f_in.read(64 * 1024 * 1024)
                    if not slab:
                        break
                    f_out.write(slab)
                f_out.flush()
                os.fsync(f_out.fileno())
            os.unlink(winner_src_path)
            os.replace(tmp_final, final_gguf)
        persisted_bytes = int(final_gguf.stat().st_size)
        if persisted_bytes != EXPECTED_NAGI_IQ4_XS_BYTES:
            raise RuntimeError(
                f"Persisted Shard-1 byte size {persisted_bytes} != {EXPECTED_NAGI_IQ4_XS_BYTES}"
            )

        # Clean any remaining non-winning stash files right away
        for m_k, p_k in list(candidate_files.items()):
            if m_k != winner_mode and p_k.exists():
                try:
                    os.unlink(p_k)
                except OSError:
                    pass

        # Optional C4 PPL on the already-persisted winning Shard-1 (non-fatal if short on time)
        c4_res: Optional[Dict[str, Any]] = None
        rem_for_c4 = deadline_ts - time.time()
        if run_c4_if_time and c4_p.exists() and rem_for_c4 > 270.0:
            sdir, staged_s1 = _stage_split_shard_symlinks(f"{winner_mode}_c4", final_gguf, ple_p)
            try:
                c4_res = _run_bounded_perplexity(
                    ppl_bin,
                    staged_s1,
                    c4_p,
                    logs_dir / f"ppl_c4_{winner_mode}.log",
                    rem_for_c4 - 90.0,
                    canary=canary,
                )
                winner["c4"] = c4_res
            except Exception as exc:
                print(f"[law36] Optional C4 PPL skipped/non-fatal after persisting winner: {exc}", flush=True)
            finally:
                shutil.rmtree(sdir, ignore_errors=True)

        wt2_ppl = float(winner["wt2"]["ppl"])
        wt2_se = float(winner["wt2"].get("ppl_se", 0.0))
        beats_q2 = wt2_ppl < GATE_PPL_NAGI_Q2_K_XL
        beats_ud_iq4 = wt2_ppl < GATE_PPL_UNSLOTH_UD_IQ4_XS
        beats_v1 = wt2_ppl < BASELINE_PPL_NAGI_IQ4_XS_V1
        gates_passed = bool(canary or (beats_q2 and beats_ud_iq4))

        report: Dict[str, Any] = {
            "status": "ok" if gates_passed else "ppl_gate_failed",
            "boundary_law": "Boundary Law #36 (Zero-Delta Dec-28 UD 3.5 Non-MoE Compensation Graft)",
            "canary": bool(canary),
            "winner_mode": winner_mode,
            "persisted_gguf_path": str(final_gguf),
            "exact_bytes": persisted_bytes,
            "byte_delta_vs_v1": persisted_bytes - EXPECTED_NAGI_IQ4_XS_BYTES,
            "byte_delta_vs_unsloth_ud_iq4_xs": persisted_bytes - 20_516_282_464,
            "sha256": winner["sha256"],
            "header_sha256": winner["header_sha256"],
            "wt2_ppl": wt2_ppl,
            "wt2_ppl_se": wt2_se,
            "c4_ppl": c4_res["ppl"] if c4_res else None,
            "c4_ppl_se": c4_res.get("ppl_se") if c4_res else None,
            "deltas": {
                "vs_nagi_iq4_xs_v1_7p7014": round(wt2_ppl - BASELINE_PPL_NAGI_IQ4_XS_V1, 4),
                "vs_unsloth_ud_iq4_xs_7p6934": round(wt2_ppl - GATE_PPL_UNSLOTH_UD_IQ4_XS, 4),
                "vs_nagi_q2_k_xl_7p5509": round(wt2_ppl - GATE_PPL_NAGI_Q2_K_XL, 4),
            },
            "ppl_gates": {
                "strict_below_nagi_q2_k_xl_7p5509": beats_q2,
                "strict_below_unsloth_ud_iq4_xs_7p6934": beats_ud_iq4,
                "strict_below_nagi_iq4_xs_v1_7p7014": beats_v1,
                "all_required_gates_passed": beats_q2 and beats_ud_iq4,
            },
            "provenance_summary": {
                "counts_by_source": winner["counts_by_source"],
                "bytes_by_source": winner["bytes_by_source"],
                "counts_by_family": winner["counts_by_family"],
                "bytes_by_family": winner["bytes_by_family"],
            },
            "candidates": candidates_evaluated,
            "g2_http_range_error": g2_http_range_error,
        }
        _write_json_atomic(out_dir / "law36_v2_report.json", report)

        if enforce_ppl_gates and not gates_passed:
            raise RuntimeError(
                f"Winning candidate {winner_mode} WT2 PPL {wt2_ppl:.4f} failed strict PPL gates "
                f"(< {GATE_PPL_NAGI_Q2_K_XL} and < {GATE_PPL_UNSLOTH_UD_IQ4_XS})"
            )

        return {
            "status": "ok",
            "winner_mode": winner_mode,
            "wt2_ppl": wt2_ppl,
            "wt2_ppl_se": wt2_se,
            "sha256": winner["sha256"],
            "bytes": persisted_bytes,
            "persisted_gguf_path": str(final_gguf),
            "report_path": str(out_dir / "law36_v2_report.json"),
        }
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def _impl_hf_upload_v2(
    *,
    out_dir: Path,
    graft_job: str,
    repo_id: str,
    readme_text: str,
    assets_map: Mapping[str, bytes],
    sha256sums_override_text: str,
    commit_message: str,
    allow_unverified_graft: bool,
) -> Dict[str, Any]:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from nagi_quant.qwen4_law36_graft import update_sha256sums_text

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN is missing in container environment for --stage hf_upload_v2")

    graft_dir = Path("/results") / graft_job
    graft_status_p = graft_dir / "status.json"
    graft_report_p = graft_dir / "law36_v2_report.json"
    src_gguf = graft_dir / "ggufs" / TARGET_SHARD1_FILENAME

    if not src_gguf.is_file():
        raise FileNotFoundError(f"Winning Law-36 Shard-1 GGUF not found on Volume: {src_gguf}")
    actual_bytes = int(src_gguf.stat().st_size)
    if actual_bytes != EXPECTED_NAGI_IQ4_XS_BYTES:
        raise ValueError(
            f"Refusing upload: {src_gguf} size {actual_bytes} != expected {EXPECTED_NAGI_IQ4_XS_BYTES}"
        )

    if not allow_unverified_graft:
        if not graft_status_p.is_file():
            raise RuntimeError(f"Missing graft status receipt: {graft_status_p}")
        gstatus = json.loads(graft_status_p.read_text(encoding="utf-8"))
        if gstatus.get("status") != "ok":
            raise RuntimeError(f"Refusing upload from non-ok graft job {graft_job!r}: {gstatus}")

    t0 = time.time()
    digest = _sha256_file(src_gguf)
    if graft_report_p.is_file():
        grep = json.loads(graft_report_p.read_text(encoding="utf-8"))
        rep_sha = str(grep.get("sha256", "")).strip().lower()
        if rep_sha and rep_sha != digest:
            raise ValueError(
                f"SHA256 mismatch between {src_gguf} ({digest}) and law36_v2_report.json ({rep_sha})"
            )

    api = HfApi(token=tok)

    # Fetch existing 8-line SHA256SUMS from HF repo (unless caller supplied an explicit override)
    if sha256sums_override_text.strip():
        base_sha256sums = sha256sums_override_text
    else:
        dl_sha = hf_hub_download(
            repo_id=repo_id,
            filename="SHA256SUMS",
            repo_type="model",
            token=tok,
            cache_dir="/tmp/hf_sha256sums_cache",
        )
        base_sha256sums = Path(dl_sha).read_text(encoding="utf-8")

    updated_sha256sums = update_sha256sums_text(
        base_sha256sums,
        target_relpath=TARGET_HF_PATH_IN_REPO,
        new_sha256=digest,
        expected_other_entries=7,
    )

    ops: List[Any] = [
        CommitOperationAdd(path_in_repo=TARGET_HF_PATH_IN_REPO, path_or_fileobj=str(src_gguf)),
        CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=updated_sha256sums.encode("utf-8")),
    ]

    uploaded_assets: List[str] = []
    for rel_path, blob in sorted(assets_map.items()):
        ops.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=blob))
        uploaded_assets.append(rel_path)

    final_readme = readme_text
    if final_readme:
        final_readme = final_readme.replace(f"{{{{SHA256:{TARGET_HF_PATH_IN_REPO}}}}}", digest)
        final_readme = final_readme.replace(LEGACY_V1_IQ4_SHA256, digest)
        unresolved = re.findall(r"\{\{SHA256:[^}]+\}\}", final_readme)
        if unresolved:
            raise ValueError(f"Unresolved SHA256 placeholders in README.md: {unresolved}")
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=final_readme.encode("utf-8")))

    msg = commit_message.strip() or (
        f"Update Nagi-E27-IQ4_XS Shard-1 (Boundary Law #36 UD 3.5 graft, +0 B, sha256={digest[:12]})"
    )
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=msg,
    )
    summary = {
        "status": "ok",
        "repo_id": repo_id,
        "graft_job": graft_job,
        "commit_url": getattr(commit_info, "commit_url", ""),
        "commit_oid": getattr(commit_info, "oid", ""),
        "commit_message": msg,
        "uploaded_shard1": {
            "vol_path": str(src_gguf),
            "path_in_repo": TARGET_HF_PATH_IN_REPO,
            "bytes": actual_bytes,
            "gib": round(actual_bytes / (1024.0**3), 6),
            "sha256": digest,
        },
        "sha256sums_updated": True,
        "sha256sums_lines": len([ln for ln in updated_sha256sums.splitlines() if ln.strip()]),
        "uploaded_readme": bool(final_readme),
        "uploaded_assets": uploaded_assets,
        "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "hf_upload_v2_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Local `$0.00` Dry-Run Planner
# ---------------------------------------------------------------------------

def _dry_run_report(
    *,
    stage: str,
    job: str,
    budget_cap: Optional[float] = None,
    ledger_path: Optional[str] = None,
    graft_job: str = "e27_law36_graft_v1",
    repo_id: str = TARGET_HF_REPO_ID,
    base_nagi_iq4: str = DEFAULT_BASE_NAGI_IQ4,
    ud_q2_k_xl: str = DEFAULT_UD_Q2_K_XL,
    shard2_ple: str = DEFAULT_SHARED_Q4_PLE_SHARD2,
    ud_q4_repo_id: str = DEFAULT_UD_Q4_REPO_ID,
    ud_q4_filename: str = DEFAULT_UD_Q4_FILENAME,
    candidate_policy: str = "ab_both",
    readme_file: str = "",
    figures_dir: str = "",
    canary: bool = False,
) -> Dict[str, Any]:
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid --stage {stage!r}; expected one of {VALID_STAGES}")
    _validate_job_id(job, "--job")
    if candidate_policy not in VALID_CANDIDATE_POLICIES:
        raise ValueError(f"Invalid --candidate-policy {candidate_policy!r}")

    budget_info = validate_budget_and_ledger(
        stage=stage, job=job, budget_cap=budget_cap, ledger_path=ledger_path, dry_run=True
    )
    missing_items = [rel for rel in BUNDLE_ITEMS if not (REPO_ROOT / rel).exists()]
    bundle_bytes = len(_build_bundle(REPO_ROOT)) if not missing_items else None
    bounds = dict(STAGE_BOUNDS[stage])
    bounds["replay_guard_status_path"] = f"/results/{job}/status.json"

    if stage == "graft_and_ppl":
        stage_plan: Dict[str, Any] = {
            "base_nagi_iq4": base_nagi_iq4,
            "ud_q2_k_xl": ud_q2_k_xl,
            "shard2_ple": shard2_ple,
            "ud_q4_http_range_source": f"{ud_q4_repo_id}:{ud_q4_filename}",
            "candidate_policy": candidate_policy,
            "canary": bool(canary),
            "ppl_gates": {
                "strict_below_nagi_q2_k_xl": GATE_PPL_NAGI_Q2_K_XL,
                "strict_below_unsloth_ud_iq4_xs": GATE_PPL_UNSLOTH_UD_IQ4_XS,
            },
            "persisted_winner_path": f"/results/{job}/ggufs/{TARGET_SHARD1_FILENAME}",
            "report_path": f"/results/{job}/law36_v2_report.json",
        }
    else:
        _validate_job_id(graft_job, "--graft-job")
        figures: List[str] = []
        if figures_dir and Path(figures_dir).is_dir():
            for ext in ("*.png", "*.svg", "*.webp", "*.jpg"):
                for p in sorted(Path(figures_dir).glob(ext)):
                    figures.append(f"assets/{p.name}")
        stage_plan = {
            "repo_id": repo_id,
            "graft_job": graft_job,
            "source_gguf_on_volume": f"/results/{graft_job}/ggufs/{TARGET_SHARD1_FILENAME}",
            "target_path_in_repo": TARGET_HF_PATH_IN_REPO,
            "local_mac_disk_bytes": 0,
            "atomic_single_commit": True,
            "updates_sha256sums_preserving_other_7": True,
            "readme_file": readme_file or None,
            "readme_exists_locally": bool(readme_file and Path(readme_file).is_file()),
            "figures_dir": figures_dir or None,
            "figure_assets": figures,
        }

    return {
        "status": "dry_run_ok" if not missing_items else "dry_run_missing_bundle_items",
        "modal_app": APP_NAME,
        "modal_volume": VOLUME_NAME,
        "stage": stage,
        "job": job,
        "image_cache_match": "exact_modal_e27_qwen4_spin_image_0s_rebuild",
        "bundle_valid": len(missing_items) == 0,
        "bundle_bytes": bundle_bytes,
        "missing_bundle_items": missing_items,
        "server_bounds": bounds,
        "budget": budget_info,
        "stage_plan": stage_plan,
    }


# ---------------------------------------------------------------------------
# Modal App, Exact Cached `spin_image` (`0s` Rebuild) & Bounded Stage Functions
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    # Exact byte-for-byte match to modal_e27_qwen4.py:1077-1099 `spin_image` -> 0s image rebuild!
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

    _OPTIONAL_HF_SECRETS = (
        [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []
    )

    def _arm_hard_self_exit_watchdog(hard_exit_delay_s: float) -> threading.Timer:
        """Independent layer-2 container self-exit backstop ~30s after WORK_S + cleanup margin."""

        def _force_exit() -> None:
            print("[watchdog] Hard self-exit backstop fired; forcing os._exit(124)", flush=True)
            os._exit(124)

        timer = threading.Timer(max(60.0, float(hard_exit_delay_s)), _force_exit)
        timer.daemon = True
        timer.start()
        return timer

    def _finalize_status_last(
        out_dir: Path,
        t0: float,
        hw_label: str,
        work_s: int,
        status_payload: Dict[str, Any],
    ) -> None:
        dt = round(time.time() - t0, 2)
        _write_json_atomic(
            out_dir / "compute.json",
            {"wall_s": dt, "hardware": hw_label, "work_s": int(work_s)},
        )
        # Invariant: status.json is ALWAYS written LAST right before vol.commit()
        _write_json_atomic(out_dir / "status.json", status_payload)
        vol.commit()

    @app.function(
        image=spin_image,
        gpu="H200",
        cpu=4.0,
        memory=65536,
        volumes={"/results": vol},
        secrets=_OPTIONAL_HF_SECRETS,
        timeout=1140,
        startup_timeout=300,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_graft_and_ppl(
        job: str,
        bundle_b64: str,
        base_nagi_iq4: str = DEFAULT_BASE_NAGI_IQ4,
        ud_q2_k_xl: str = DEFAULT_UD_Q2_K_XL,
        shard2_ple: str = DEFAULT_SHARED_Q4_PLE_SHARD2,
        wt2_corpus: str = DEFAULT_WT2_CORPUS,
        c4_corpus: str = DEFAULT_C4_CORPUS,
        ud_q4_repo_id: str = DEFAULT_UD_Q4_REPO_ID,
        ud_q4_filename: str = DEFAULT_UD_Q4_FILENAME,
        ud_q4_slice_cache_dir: str = f"{CACHE_DIR_DEFAULT}/ud_q4_k_xl_law36_slices",
        candidate_policy: str = "ab_both",
        run_c4_if_time: bool = True,
        enforce_ppl_gates: bool = True,
        canary: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_HUB_CACHE"] = "/tmp/hf_hub_cache"

        _validate_job_id(job, "--job")
        out = Path("/results") / job
        if (out / "status.json").exists() or out.exists():
            return {"status": "refused", "why": f"/results/{job} (or status.json) already exists (replay guard)"}
        out.mkdir(parents=True)

        work_s = int(STAGE_BOUNDS["graft_and_ppl"]["work_s"])
        deadline_ts = t0 + float(work_s)
        wd_timer = _arm_hard_self_exit_watchdog(work_s + 90.0)

        status: Dict[str, Any] = {"status": "ok"}
        try:
            _extract_bundle(bundle_b64)
            status = _impl_graft_and_ppl(
                out_dir=out,
                base_nagi_iq4_path=base_nagi_iq4,
                ud_q2_k_xl_path=ud_q2_k_xl,
                shard2_ple_path=shard2_ple,
                wt2_corpus_path=wt2_corpus,
                c4_corpus_path=c4_corpus,
                ud_q4_repo_id=ud_q4_repo_id,
                ud_q4_filename=ud_q4_filename,
                ud_q4_slice_cache_dir=ud_q4_slice_cache_dir,
                candidate_policy=candidate_policy,
                run_c4_if_time=run_c4_if_time,
                enforce_ppl_gates=enforce_ppl_gates,
                canary=canary,
                deadline_ts=deadline_ts,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            try:
                _finalize_status_last(out, t0, "H200-4c-64G-qwen4-law36-graft-ppl", work_s, status)
            finally:
                wd_timer.cancel()
        return status

    @app.function(
        image=spin_image,
        gpu=None,
        cpu=4.0,
        memory=16384,
        volumes={"/results": vol},
        secrets=_OPTIONAL_HF_SECRETS,
        timeout=1500,
        startup_timeout=300,
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_stage_hf_upload_v2(
        job: str,
        bundle_b64: str,
        graft_job: str,
        repo_id: str = TARGET_HF_REPO_ID,
        readme_text: str = "",
        assets_map: Optional[Dict[str, bytes]] = None,
        sha256sums_override_text: str = "",
        commit_message: str = "",
        allow_unverified_graft: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        _validate_job_id(job, "--job")
        _validate_job_id(graft_job, "--graft-job")

        out = Path("/results") / job
        if (out / "status.json").exists() or out.exists():
            return {"status": "refused", "why": f"/results/{job} (or status.json) already exists (replay guard)"}
        out.mkdir(parents=True)

        work_s = int(STAGE_BOUNDS["hf_upload_v2"]["work_s"])
        wd_timer = _arm_hard_self_exit_watchdog(work_s + 180.0)

        status: Dict[str, Any] = {"status": "ok"}
        try:
            _extract_bundle(bundle_b64)
            status = _impl_hf_upload_v2(
                out_dir=out,
                graft_job=graft_job,
                repo_id=repo_id,
                readme_text=readme_text,
                assets_map=assets_map or {},
                sha256sums_override_text=sha256sums_override_text,
                commit_message=commit_message,
                allow_unverified_graft=allow_unverified_graft,
            )
        except Exception as exc:
            status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            try:
                _finalize_status_last(out, t0, "CPU-4c-16G-qwen4-law36-hf-upload-v2", work_s, status)
            finally:
                wd_timer.cancel()
        return status

    @app.local_entrypoint()
    def modal_main(
        stage: str = "graft_and_ppl",
        job: str = "qwen4_law36_dryrun",
        dry_run: bool = False,
        budget_cap: float = 0.0,
        ledger: str = "",
        base_nagi_iq4: str = DEFAULT_BASE_NAGI_IQ4,
        ud_q2_k_xl: str = DEFAULT_UD_Q2_K_XL,
        shard2_ple: str = DEFAULT_SHARED_Q4_PLE_SHARD2,
        wt2_corpus: str = DEFAULT_WT2_CORPUS,
        c4_corpus: str = DEFAULT_C4_CORPUS,
        ud_q4_repo_id: str = DEFAULT_UD_Q4_REPO_ID,
        ud_q4_filename: str = DEFAULT_UD_Q4_FILENAME,
        ud_q4_slice_cache_dir: str = f"{CACHE_DIR_DEFAULT}/ud_q4_k_xl_law36_slices",
        candidate_policy: str = "ab_both",
        run_c4_if_time: bool = True,
        enforce_ppl_gates: bool = True,
        canary: bool = False,
        graft_job: str = "",
        repo_id: str = TARGET_HF_REPO_ID,
        readme_file: str = "",
        figures_dir: str = "",
        sha256sums_file: str = "",
        commit_message: str = "",
        allow_unverified_graft: bool = False,
    ) -> None:
        eff_cap = float(budget_cap) if float(budget_cap) > 0.0 else None
        if dry_run:
            rep = _dry_run_report(
                stage=stage,
                job=job,
                budget_cap=eff_cap,
                ledger_path=ledger or None,
                graft_job=graft_job or "e27_law36_graft_v1",
                repo_id=repo_id,
                base_nagi_iq4=base_nagi_iq4,
                ud_q2_k_xl=ud_q2_k_xl,
                shard2_ple=shard2_ple,
                ud_q4_repo_id=ud_q4_repo_id,
                ud_q4_filename=ud_q4_filename,
                candidate_policy=candidate_policy,
                readme_file=readme_file,
                figures_dir=figures_dir,
                canary=canary,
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
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")

        if stage == "graft_and_ppl":
            res = run_stage_graft_and_ppl.remote(
                job=job,
                bundle_b64=b64,
                base_nagi_iq4=base_nagi_iq4,
                ud_q2_k_xl=ud_q2_k_xl,
                shard2_ple=shard2_ple,
                wt2_corpus=wt2_corpus,
                c4_corpus=c4_corpus,
                ud_q4_repo_id=ud_q4_repo_id,
                ud_q4_filename=ud_q4_filename,
                ud_q4_slice_cache_dir=ud_q4_slice_cache_dir,
                candidate_policy=candidate_policy,
                run_c4_if_time=run_c4_if_time,
                enforce_ppl_gates=enforce_ppl_gates,
                canary=canary,
            )
        else:
            if not graft_job.strip():
                raise ValueError("--graft-job is required for --stage hf_upload_v2")
            if not os.environ.get("HF_TOKEN", "").strip():
                raise ValueError("Live --stage hf_upload_v2 REFUSED at $0.00: export HF_TOKEN locally first")
            readme_text = Path(readme_file).read_text(encoding="utf-8") if readme_file else ""
            sha_override = Path(sha256sums_file).read_text(encoding="utf-8") if sha256sums_file else ""
            assets_map: Dict[str, bytes] = {}
            if figures_dir:
                fdir = Path(figures_dir)
                if not fdir.is_dir():
                    raise FileNotFoundError(f"Missing --figures-dir: {fdir}")
                for ext in ("*.png", "*.svg", "*.webp", "*.jpg"):
                    for p in sorted(fdir.glob(ext)):
                        assets_map[f"assets/{p.name}"] = p.read_bytes()
            res = run_stage_hf_upload_v2.remote(
                job=job,
                bundle_b64=b64,
                graft_job=graft_job,
                repo_id=repo_id,
                readme_text=readme_text,
                assets_map=assets_map or None,
                sha256sums_override_text=sha_override,
                commit_message=commit_message,
                allow_unverified_graft=allow_unverified_graft,
            )
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Qwen4-35B-A3B Boundary Law #36 Graft + PPL + HF v2 Upload Orchestrator (supports --dry-run)"
    )
    p.add_argument("--stage", choices=VALID_STAGES, default="graft_and_ppl")
    p.add_argument("--job", type=str, default="qwen4_law36_dryrun")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--budget-cap", type=float, default=None)
    p.add_argument("--ledger", type=str, default=None)
    p.add_argument("--base-nagi-iq4", type=str, default=DEFAULT_BASE_NAGI_IQ4)
    p.add_argument("--ud-q2-k-xl", type=str, default=DEFAULT_UD_Q2_K_XL)
    p.add_argument("--shard2-ple", type=str, default=DEFAULT_SHARED_Q4_PLE_SHARD2)
    p.add_argument("--wt2-corpus", type=str, default=DEFAULT_WT2_CORPUS)
    p.add_argument("--c4-corpus", type=str, default=DEFAULT_C4_CORPUS)
    p.add_argument("--ud-q4-repo-id", type=str, default=DEFAULT_UD_Q4_REPO_ID)
    p.add_argument("--ud-q4-filename", type=str, default=DEFAULT_UD_Q4_FILENAME)
    p.add_argument("--candidate-policy", choices=VALID_CANDIDATE_POLICIES, default="ab_both")
    p.add_argument("--graft-job", type=str, default="e27_law36_graft_v1")
    p.add_argument("--repo-id", type=str, default=TARGET_HF_REPO_ID)
    p.add_argument("--readme-file", type=str, default="")
    p.add_argument("--figures-dir", type=str, default="")
    p.add_argument("--canary", action="store_true")

    args = p.parse_args(argv)
    if not args.dry_run:
        raise SystemExit(
            "Direct Python CLI supports --dry-run only ($0.00). For live cloud launch use `modal run --detach`."
        )
    rep = _dry_run_report(
        stage=args.stage,
        job=args.job,
        budget_cap=args.budget_cap,
        ledger_path=args.ledger,
        graft_job=args.graft_job,
        repo_id=args.repo_id,
        base_nagi_iq4=args.base_nagi_iq4,
        ud_q2_k_xl=args.ud_q2_k_xl,
        shard2_ple=args.shard2_ple,
        ud_q4_repo_id=args.ud_q4_repo_id,
        ud_q4_filename=args.ud_q4_filename,
        candidate_policy=args.candidate_policy,
        readme_file=args.readme_file,
        figures_dir=args.figures_dir,
        canary=args.canary,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep["bundle_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
