"""Detached, Server-Bounded 5-Stage Modal Pipeline for Glimmer-30B V4 (`Nagi-VCQ-2p38bpw`).

Stages (`--stage`): `canary6` | `compile52` | `gate_ppl_kl` | `dual_eval` | `grade_cpu` | `hf_upload`.
Reuses exact cached `spin_image`, `cpu_image`, and `upload_image` (0s rebuild) on Volume `unilut3-results`.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gc
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "nagi-glimmer-v4"
VOLUME_NAME = "unilut3-results"

BF16_GGUF = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf"
E25_GGUF = "/results/e25_sbdwr_2p38_v1/Muse-Glimmer-1.5-30B-Nagi-SBDWR-2p38bpw.gguf"
E25_EXACT_BYTES_DEFAULT = 8_288_722_720
TEMPLATE_UD_GGUF = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
PREP_V4_PT = "/results/omega_prep_v4_v4/prep_v4.pt"
VAL128_PT = "/results/e19_prep_v3_gpu/teacher_val_128.pt"
VALLONG_PT = "/results/e21_longcot_v3/val_long_2048.pt"
OOD_SUITE_JSON = "/results/e21_ood_suite_v1/suite.json"
CROWN5_DIR = "/results/crown5_prep_v1"

V4_GGUF_NAME = "Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf"
HF_REPO_DEFAULT = "nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF"
CANARY_LAYERS_DEFAULT: Tuple[int, ...] = (0, 1, 3, 11, 27, 45)
VALID_STAGES: Tuple[str, ...] = ("canary6", "compile52", "gate_ppl_kl", "dual_eval", "grade_cpu", "hf_upload")

STAGE_BOUNDS: Dict[str, Dict[str, Any]] = {
    "canary6": {"gpu": "H200", "cpu": 4.0, "memory_mib": 65536, "work_s": 1140, "timeout_s": 1260, "image": "spin_image"},
    "compile52": {"gpu": "H200", "cpu": 8.0, "memory_mib": 98304, "work_s": 5700, "timeout_s": 6000, "image": "spin_image"},
    "gate_ppl_kl": {"gpu": "H200", "cpu": 4.0, "memory_mib": 65536, "work_s": 1500, "timeout_s": 1680, "image": "spin_image"},
    "dual_eval": {"gpu": "H200", "cpu": 8.0, "memory_mib": 65536, "work_s": 1800, "timeout_s": 1980, "image": "spin_image"},
    "grade_cpu": {"gpu": None, "cpu": 8.0, "memory_mib": 16384, "work_s": 600, "timeout_s": 720, "image": "cpu_image"},
    "hf_upload": {"gpu": None, "cpu": 4.0, "memory_mib": 16384, "work_s": 1200, "timeout_s": 1500, "image": "upload_image"},
}

CORE_BUNDLE_ITEMS: Tuple[str, ...] = (
    "src/predictive_bridge.py", "src/nagi_quant/__init__.py", "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/gguf_codecs.py", "src/nagi_quant/apex_ldlq.py", "src/nagi_quant/nagi_v3_omega.py",
    "src/nagi_quant/sbdwr_q2_upgrade.py", "src/nagi_quant/crown5_eval.py", "scripts/modal_glimmer_v4.py",
)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path, max_bytes: Optional[int] = None) -> str:
    h, seen = hashlib.sha256(), 0
    with path.open("rb") as fh:
        while max_bytes is None or seen < max_bytes:
            step = 8 * 1024 * 1024 if max_bytes is None else min(8 * 1024 * 1024, max_bytes - seen)
            chunk = fh.read(step)
            if not chunk:
                break
            h.update(chunk)
            seen += len(chunk)
    return h.hexdigest()


def _collect_bundle_paths(repo_root: Path, *, require_glimmer_v4: bool) -> List[str]:
    rels = set(CORE_BUNDLE_ITEMS)
    for sub in ("src/nagi_quant", "src/nagi_sim"):
        d = repo_root / sub
        if d.is_dir():
            rels.update(str(p.relative_to(repo_root)) for p in sorted(d.glob("*.py")))
    if require_glimmer_v4:
        rels.add("src/nagi_quant/glimmer_v4.py")
    missing = [r for r in sorted(rels) if not (repo_root / r).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required bundle files: {missing}")
    return sorted(rels)


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in _collect_bundle_paths(repo_root, require_glimmer_v4=True):
            tf.add(repo_root / rel, arcname=rel)
    return buf.getvalue()


def _parse_layers_subset(spec: str) -> Optional[Tuple[int, ...]]:
    s = (spec or "").strip()
    if not s or s.lower() in ("none", "all", "52"):
        return None
    layers = tuple(int(x.strip()) for x in s.split(",") if x.strip())
    if any(i < 0 or i >= 52 for i in layers):
        raise ValueError(f"Layer index out of [0, 51] range: {layers}")
    return layers


def _resolve_target_gguf(gguf: str, compile_job: str) -> str:
    if gguf.strip():
        return gguf.strip() if gguf.strip().startswith("/") else f"/results/{gguf.strip()}"
    if compile_job.strip():
        return f"/results/{compile_job.strip().strip('/')}/{V4_GGUF_NAME}"
    raise ValueError("Provide either --gguf or --compile-job so the V4 GGUF path on /results is unambiguous.")


def _verify_v4_gguf_identity(gguf_path: Path, model_tag: str = "glimmer_v4_2p38", cap_bytes: int = E25_EXACT_BYTES_DEFAULT) -> Dict[str, Any]:
    """Verify GGUF exists and fits `<= cap_bytes` (never fails when V4 is slightly `< 8,288,722,720 B`!)."""
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")
    sz = int(gguf_path.stat().st_size)
    if sz <= 0 or (cap_bytes > 0 and sz > cap_bytes):
        raise ValueError(f"GGUF {gguf_path} size {sz:,} B violates cap {cap_bytes:,} B")
    return {
        "model_tag": model_tag, "path": str(gguf_path), "name": gguf_path.name, "size_bytes": sz,
        "gib": round(sz / (1024 ** 3), 5), "delta_vs_e25_bytes": sz - E25_EXACT_BYTES_DEFAULT,
        "head64m_sha256": _sha256_file(gguf_path, max_bytes=64 * 1024 * 1024),
    }


def _invoke_glimmer_v4_compile(
    *, bf16_gguf: str, base_gguf: str, prep_pt: str, out_gguf: str,
    layers_subset: Optional[Tuple[int, ...]] = None, enable_p19: bool = False,
    sketch_npz_out: Optional[str] = None, cal_limit_per_domain: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    from nagi_quant import glimmer_v4 as gv4  # type: ignore
    cap_bytes = int(getattr(gv4, "E25_EXACT_CAP_BYTES", E25_EXACT_BYTES_DEFAULT))
    sig = inspect.signature(gv4.run_glimmer_v4_compile)
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    raw_kw: Dict[str, Any] = {
        "bf16_gguf": bf16_gguf, "base_gguf": base_gguf, "prep_pt": prep_pt, "out_gguf": out_gguf,
        "layers_subset": layers_subset, "enable_p19": bool(enable_p19),
        "sketch_npz_out": sketch_npz_out, "cal_limit_per_domain": cal_limit_per_domain,
    }
    summary = gv4.run_glimmer_v4_compile(**(raw_kw if has_varkw else {k: v for k, v in raw_kw.items() if k in sig.parameters}))
    return cap_bytes, (dict(summary) if isinstance(summary, dict) else {"result": summary})


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _eval_streaming_kl(gguf_path: Path, val_pt: Path) -> Dict[str, Any]:
    from nagi_quant.nagi_v3_omega import evaluate_gguf_teacher_targets_streaming
    if not val_pt.exists():
        raise FileNotFoundError(f"Missing validation targets: {val_pt}")
    res = dict(evaluate_gguf_teacher_targets_streaming(gguf_path, val_pt))
    res["mean_kl"] = float(res["overall_kl"])
    chans = res.get("channels") or {}
    betas = [float(v["beta_top10"]) for v in chans.values() if isinstance(v, dict) and v.get("beta_top10") is not None]
    res["beta_top10"] = round(min(betas), 6) if betas else None
    res["mean_beta_top10"] = round(sum(betas) / len(betas), 6) if betas else None
    code_max = max((float(v["max"]) for k, v in chans.items() if "code" in str(k).lower() and isinstance(v, dict) and v.get("max") is not None), default=None)
    res["code_max_kl"] = code_max if code_max is not None else float(res["max_kl"])
    _free_cuda()
    return res


def _extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i, depth, out = idx + 7, 1, []
    while i < len(text) and depth > 0:
        ch = text[i]
        depth += (ch == "{") - (ch == "}")
        if depth > 0:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else ""


def _norm_math_ans(ans: str) -> str:
    return re.sub(r"\s+", "", (ans or "").strip().strip("$")).replace("\\,", "").replace(",", "")


def _check_ood_code_exec(code: str, setup_code: str, test_code: str) -> Tuple[bool, bool]:
    if not code.strip():
        return False, False
    try:
        ast.parse(code)
    except SyntaxError:
        return False, False
    if not (test_code or "").strip():
        return True, True
    try:
        r = subprocess.run([sys.executable, "-I", "-c", f"{setup_code or ''}\n\n{code}\n\n{test_code}\n"], capture_output=True, text=True, timeout=6.0)
        return True, (r.returncode == 0)
    except Exception:
        return True, False


def _select_ood_prompts(suite_json: Path, *, math_n: int, code_n: int, probe_n: int) -> List[Dict[str, Any]]:
    if not suite_json.exists():
        raise FileNotFoundError(f"Missing OOD suite JSON: {suite_json}")
    suite = json.loads(suite_json.read_text(encoding="utf-8"))
    b1, b2, b3 = list(suite.get("bucket1_math") or []), list(suite.get("bucket2_code") or []), list(suite.get("bucket3_probes") or [])
    b1_pri = [x for x in b1 if any(t in str(x.get("source", "")).lower() for t in ("aime", "olympiad", "amc"))]
    sel_math = (b1_pri + [x for x in b1 if x not in b1_pri])[:math_n]
    return (
        [{"kind": "math", "id": str(it.get("id", f"math_{i:02d}")), **it} for i, it in enumerate(sel_math)]
        + [{"kind": "code", "id": str(it.get("id", f"code_{i:02d}")), **it} for i, it in enumerate(b2[:code_n])]
        + [{"kind": "probe", "id": str(it.get("id", f"probe_{i:02d}")), **it} for i, it in enumerate(b3[:probe_n])]
    )


def _run_ood_rollout(
    *, gguf_path: Path, suite_json: Path, out_jsonl: Path, port: int,
    math_n: int, code_n: int, probe_n: int, deadline_ts: float, parallel: int = 32, total_ctx: int = 196_608,
) -> Dict[str, Any]:
    import urllib.request
    from nagi_quant.crown5_eval import _chat_one, _stop_llama_server, extract_python_code
    _free_cuda()
    prompts = _select_ood_prompts(suite_json, math_n=math_n, code_n=code_n, probe_n=probe_n)
    srv_bin = shutil.which("llama-server") or "/app/llama-server"
    if not Path(srv_bin).exists():
        raise FileNotFoundError(f"llama-server missing at {srv_bin}")
    log_path = out_jsonl.with_suffix(".server.log")
    cmd = [
        str(srv_bin), "-m", str(gguf_path), "-ngl", "99", "-fa", "on", "--jinja",
        "--chat-template-kwargs", '{"reasoning_effort":"low"}', "-np", str(int(parallel)),
        "-c", str(int(total_ctx)), "--host", "127.0.0.1", "--port", str(int(port)),
        "--threads-http", "16", "-b", "4096", "-ub", "2048",
    ]
    print(f"[ood_rollout:{port}] + {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_file = log_f  # type: ignore[attr-defined]
    t0, max_toks = time.time(), min(4096, max(1024, (int(total_ctx) // max(1, int(parallel))) - 1024))
    try:
        ready = False
        while time.time() - t0 < min(240.0, max(30.0, deadline_ts - time.time())):
            if proc.poll() is not None:
                log_f.flush()
                raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{log_path.read_text(errors='replace')[-2500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    if int(r.status) == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"llama-server on :{port} failed health check before deadline")

        def _one(item: Dict[str, Any]) -> Dict[str, Any]:
            rem = deadline_ts - time.time()
            if rem <= 5.0:
                return {"id": item["id"], "kind": item["kind"], "error": "deadline", "loop": False, "loop_kind": "", "harmony_leak": False}
            t_req = time.time()
            try:
                res = _chat_one(port=port, prompt=str(item["prompt"]), max_tokens=max_toks, temperature=0.0, top_p=1.0, top_k=1, seed=42, req_timeout=min(240.0, max(30.0, rem)))
                rec: Dict[str, Any] = {"id": item["id"], "kind": item["kind"], "elapsed_s": round(time.time() - t_req, 2), "error": None, **res}
            except Exception as exc:
                return {"id": item["id"], "kind": item["kind"], "elapsed_s": round(time.time() - t_req, 2), "error": str(exc), "content": "", "loop": False, "loop_kind": "", "harmony_leak": False, "completion_tokens": 0}
            if item["kind"] == "math":
                boxed, exp = _extract_last_boxed(rec["content"]), str(item.get("answer") or "")
                rec.update({"boxed": boxed, "has_boxed": bool(boxed), "math_exact": bool(boxed and exp and _norm_math_ans(boxed) == _norm_math_ans(exp))})
            elif item["kind"] == "code":
                syn_ok, pass_ok = _check_ood_code_exec(extract_python_code(rec["content"]), str(item.get("setup_code") or ""), str(item.get("test_code") or ""))
                rec.update({"code_syntax_ok": syn_ok, "code_test_ok": pass_ok})
            return rec

        with ThreadPoolExecutor(max_workers=min(int(parallel), max(1, len(prompts)))) as pool:
            rows = list(pool.map(_one, prompts))
    finally:
        _stop_llama_server(proc)
        log_f.close()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    m_rows, c_rows, p_rows = [r for r in rows if r["kind"] == "math"], [r for r in rows if r["kind"] == "code"], [r for r in rows if r["kind"] == "probe"]
    loops, leaks, errs = [r["id"] for r in rows if r.get("loop")], [r["id"] for r in rows if r.get("harmony_leak")], [r["id"] for r in rows if r.get("error") is not None]
    return {
        "n_prompts": len(rows), "counts": {"math": len(m_rows), "code": len(c_rows), "probes": len(p_rows)},
        "errors": len(errs), "error_ids": errs, "loops": len(loops), "loop_ids": loops,
        "probe_loops": sum(1 for r in p_rows if r.get("loop")), "protocol_leaks": len(leaks), "leak_ids": leaks,
        "math_boxed": sum(1 for r in m_rows if r.get("has_boxed")), "math_exact": sum(1 for r in m_rows if r.get("math_exact")),
        "math_acc": round(sum(1 for r in m_rows if r.get("math_exact")) / max(1, len(m_rows)), 4),
        "code_syntax_ok": sum(1 for r in c_rows if r.get("code_syntax_ok")), "code_test_ok": sum(1 for r in c_rows if r.get("code_test_ok")),
        "code_pass_rate": round(sum(1 for r in c_rows if r.get("code_test_ok")) / max(1, len(c_rows)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _evaluate_canary_kill_gate(arm: Dict[str, Any], e25: Dict[str, Any], *, require_rollout: bool = True) -> Dict[str, Any]:
    a128, along, e128, elong = arm["val_128"], arm["val_long_2048"], e25["val_128"], e25["val_long_2048"]
    ood = arm.get("ood_rollout") or {}
    checks = {
        "val_128_mean_kl_lt_e25": float(a128["mean_kl"]) < float(e128["mean_kl"]),
        "val_long_mean_kl_lt_e25": float(along["mean_kl"]) < float(elong["mean_kl"]),
        "code_max_kl_le_1p05_e25": float(a128["code_max_kl"]) <= 1.05 * float(e128["code_max_kl"]),
        "beta_top10_ge_0p91": (
            float(a128.get("mean_beta_top10") or 0.0) >= 0.91
            and float(a128.get("beta_top10") or 0.0) >= float(e128.get("beta_top10") or 0.905) - 0.002
        ),
        "zero_repetition_loops": (ood.get("loops", 1) == 0) if require_rollout else True,
        "zero_rollout_errors_or_leaks": (
            (ood.get("errors", 1) == 0) and (ood.get("protocol_leaks", 1) == 0)
        ) if require_rollout else True,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "deltas_vs_e25": {
            "val_128_mean_kl_delta": round(float(a128["mean_kl"]) - float(e128["mean_kl"]), 6),
            "val_long_mean_kl_delta": round(float(along["mean_kl"]) - float(elong["mean_kl"]), 6),
            "code_max_kl_ratio": round(float(a128["code_max_kl"]) / max(1e-9, float(e128["code_max_kl"])), 5),
        },
    }


def _worker_canary6(cfg: Dict[str, Any]) -> Dict[str, Any]:
    t0, out_dir = time.time(), Path(cfg["out_dir"])
    deadline_ts = t0 + float(cfg["work_s"])
    layers, cal_lim = tuple(int(x) for x in cfg["layers_subset"]), int(cfg["cal_limit_per_domain"])
    arm_a_tmp, arm_b_tmp = Path("/tmp/canary_arm_a.gguf"), Path("/tmp/canary_arm_b.gguf")
    signal.signal(signal.SIGTERM, lambda _s, _f: (arm_a_tmp.unlink(missing_ok=True), arm_b_tmp.unlink(missing_ok=True), sys.exit(143)))

    print("[canary6] 1/4 Evaluating baseline E25 on val_128 + val_long_2048...", flush=True)
    e25_res = {"gguf": cfg["e25_gguf"], "val_128": _eval_streaming_kl(Path(cfg["e25_gguf"]), Path(cfg["val128_pt"])), "val_long_2048": _eval_streaming_kl(Path(cfg["e25_gguf"]), Path(cfg["vallong_pt"]))}
    sketch_out = str(out_dir / "glimmer30b_v4_tier1_sketch.npz")
    arm_a_res: Dict[str, Any] = {"name": "v4_purerate", "enable_p19": False, "layers_subset": list(layers)}
    try:
        print("[canary6] 2/4 Compiling Arm A (v4_purerate) -> /tmp/canary_arm_a.gguf...", flush=True)
        cap_b, comp_a = _invoke_glimmer_v4_compile(bf16_gguf=cfg["bf16_gguf"], base_gguf=cfg["e25_gguf"], prep_pt=cfg["prep_pt"], out_gguf=str(arm_a_tmp), layers_subset=layers, enable_p19=False, sketch_npz_out=sketch_out, cal_limit_per_domain=cal_lim)
        arm_a_res.update({"compile": comp_a, "bytes": int(arm_a_tmp.stat().st_size), "cap_bytes": cap_b, "sketch_npz": sketch_out if Path(sketch_out).exists() else None})
        arm_a_res["val_128"] = _eval_streaming_kl(arm_a_tmp, Path(cfg["val128_pt"]))
        arm_a_res["val_long_2048"] = _eval_streaming_kl(arm_a_tmp, Path(cfg["vallong_pt"]))
        arm_a_res["ood_rollout"] = _run_ood_rollout(gguf_path=arm_a_tmp, suite_json=Path(cfg["ood_suite_json"]), out_jsonl=out_dir / "canary_arm_a_ood64.jsonl", port=18081, math_n=24, code_n=24, probe_n=16, deadline_ts=deadline_ts - 20.0)
    finally:
        arm_a_tmp.unlink(missing_ok=True)
    gate_a = _evaluate_canary_kill_gate(arm_a_res, e25_res)
    arm_a_res["kill_gate"] = gate_a

    arm_b_res: Optional[Dict[str, Any]] = None
    rem_s = deadline_ts - time.time()
    if rem_s > 260.0 and not bool(cfg.get("skip_arm_b", False)):
        print(f"[canary6] 3/4 Remaining {rem_s:.1f}s > 260s -> Compiling Arm B (v4_p19_prune2048)...", flush=True)
        arm_b_res = {"name": "v4_p19_prune2048", "enable_p19": True, "layers_subset": list(layers)}
        try:
            _, comp_b = _invoke_glimmer_v4_compile(bf16_gguf=cfg["bf16_gguf"], base_gguf=cfg["e25_gguf"], prep_pt=cfg["prep_pt"], out_gguf=str(arm_b_tmp), layers_subset=layers, enable_p19=True, sketch_npz_out=None, cal_limit_per_domain=cal_lim)
            arm_b_res.update({"compile": comp_b, "bytes": int(arm_b_tmp.stat().st_size), "val_128": _eval_streaming_kl(arm_b_tmp, Path(cfg["val128_pt"])), "val_long_2048": _eval_streaming_kl(arm_b_tmp, Path(cfg["vallong_pt"]))})
            # Stock llama.cpp muse-glimmer.cpp requires uniform scalar n_ff across all 52L; subset P19 is Python-KL evaluated only
            arm_b_res["llama_server_note"] = "subset_non_uniform_n_ff_python_kl_only_full52_uses_uniform_scalar_17920"
            arm_b_res["kill_gate"] = _evaluate_canary_kill_gate(arm_b_res, e25_res, require_rollout=False)
        except Exception as exc:
            arm_b_res["error"] = str(exc)
        finally:
            arm_b_tmp.unlink(missing_ok=True)

    b_ok = bool(arm_b_res and arm_b_res.get("kill_gate", {}).get("passed"))
    b_beats_a = bool(b_ok and arm_b_res and float(arm_b_res["val_128"]["mean_kl"]) <= float(arm_a_res["val_128"]["mean_kl"]) and float(arm_b_res["val_long_2048"]["mean_kl"]) <= float(arm_a_res["val_long_2048"]["mean_kl"]))
    selected = "v4_p19_prune2048" if b_beats_a else ("v4_purerate" if gate_a["passed"] else "hold_failed_gate")
    report = {
        "stage": "canary6", "layers_subset": list(layers), "cal_limit_per_domain": cal_lim,
        "e25_baseline": e25_res, "arm_a": arm_a_res, "arm_b": arm_b_res,
        "kill_gate_passed": bool(gate_a["passed"] or b_ok), "arm_a_kill_gate_passed": bool(gate_a["passed"]),
        "recommended_arm": selected, "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "canary6_report.json", report)
    return {"report_file": "canary6_report.json", "kill_gate_passed": report["kill_gate_passed"], "recommended_arm": selected}


def _worker_compile52(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from nagi_quant.post_rco_codecs import TYPE_NAMES, read_gguf_index
    t0, out_dir = time.time(), Path(cfg["out_dir"])
    out_gguf = out_dir / V4_GGUF_NAME
    cap_bytes, comp_summary = _invoke_glimmer_v4_compile(
        bf16_gguf=cfg["bf16_gguf"], base_gguf=cfg["base_gguf"], prep_pt=cfg["prep_pt"], out_gguf=str(out_gguf),
        layers_subset=None, enable_p19=bool(cfg["enable_p19"]),
        sketch_npz_out=str(out_dir / "glimmer30b_v4_full52_sketch.npz"), cal_limit_per_domain=cfg.get("cal_limit_per_domain"),
    )
    if not out_gguf.exists():
        raise FileNotFoundError(f"compile52 failed to produce {out_gguf}")
    sz = int(out_gguf.stat().st_size)
    if sz > cap_bytes:
        raise RuntimeError(f"Byte budget violated: {sz:,} B > E25_EXACT_CAP_BYTES ({cap_bytes:,} B)")
    digest = _sha256_file(out_gguf)
    kv, tidx = read_gguf_index(out_gguf)
    qcounts: Dict[str, int] = {}
    for ti in tidx.values():
        qnm = TYPE_NAMES.get(int(ti.qtype_id), str(ti.qtype_id))
        qcounts[qnm] = qcounts.get(qnm, 0) + 1
    report = {
        "stage": "compile52", "out_gguf": str(out_gguf), "bytes": sz, "gib": round(sz / (1024 ** 3), 5),
        "cap_bytes": cap_bytes, "delta_vs_e25_cap_bytes": sz - cap_bytes, "cap_respected": sz <= cap_bytes,
        "sha256": digest, "enable_p19": bool(cfg["enable_p19"]), "file_type": int(kv.get("general.file_type", -1)),
        "n_tensors": len(tidx), "qtype_counts": qcounts, "compile_summary": comp_summary, "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "compile52_report.json", report)
    (out_dir / "SHA256SUMS").write_text(f"{digest}  {V4_GGUF_NAME}\n", encoding="utf-8")
    return {"report_file": "compile52_report.json", "out_gguf": str(out_gguf), "bytes": sz, "sha256": digest}


def _worker_gate_ppl_kl(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from nagi_quant.crown5_eval import parse_llama_perplexity_output
    t0, out_dir, gguf_path = time.time(), Path(cfg["out_dir"]), Path(cfg["gguf"])
    deadline_ts = t0 + float(cfg["work_s"])
    ident = _verify_v4_gguf_identity(gguf_path, "glimmer_v4_2p38")
    wt2_txt = Path(cfg["crown5_dir"]) / "wikitext2_test.txt"
    if not wt2_txt.exists():
        raise FileNotFoundError(f"Missing WikiText-2 test corpus: {wt2_txt}")
    ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
    ppl_cmd = [str(ppl_bin), "-m", str(gguf_path), "-f", str(wt2_txt), "-c", "512", "-ngl", "99", "-fa", "on", "-b", "512"]
    print(f"[gate_ppl_kl] + {' '.join(ppl_cmd)}", flush=True)
    p_res = subprocess.run(ppl_cmd, capture_output=True, text=True, check=True, timeout=max(60.0, deadline_ts - time.time() - 300.0))
    ppl_out = (p_res.stdout or "") + "\n" + (p_res.stderr or "")
    (out_dir / "llama_perplexity_wikitext2.log").write_text(ppl_out, encoding="utf-8")
    wt2_ppl = parse_llama_perplexity_output(ppl_out)

    v4_val128, v4_vallong = _eval_streaming_kl(gguf_path, Path(cfg["val128_pt"])), _eval_streaming_kl(gguf_path, Path(cfg["vallong_pt"]))
    e25_p = Path(cfg["e25_gguf"])
    e25_cmp = {"val_128": _eval_streaming_kl(e25_p, Path(cfg["val128_pt"])), "val_long_2048": _eval_streaming_kl(e25_p, Path(cfg["vallong_pt"]))} if (bool(cfg.get("compare_e25", True)) and e25_p.exists() and (deadline_ts - time.time() > 540.0)) else None
    ood80 = _run_ood_rollout(gguf_path=gguf_path, suite_json=Path(cfg["ood_suite_json"]), out_jsonl=out_dir / "ood80_rollout.jsonl", port=18083, math_n=32, code_n=32, probe_n=16, deadline_ts=deadline_ts - 15.0)
    gate_ok = (ood80["loops"] == 0) and (ood80["errors"] == 0) and (ood80["protocol_leaks"] == 0) and float(v4_val128.get("mean_beta_top10") or 0.0) >= 0.91
    if e25_cmp is not None:
        gate_ok = gate_ok and (float(v4_val128["mean_kl"]) < float(e25_cmp["val_128"]["mean_kl"])) and (float(v4_vallong["mean_kl"]) < float(e25_cmp["val_long_2048"]["mean_kl"]))
    report = {"stage": "gate_ppl_kl", "identity": ident, "wikitext2_672chunk_ppl": wt2_ppl, "val_128": v4_val128, "val_long_2048": v4_vallong, "e25_reference": e25_cmp, "ood80_rollout": ood80, "gate_passed": bool(gate_ok), "wall_s": round(time.time() - t0, 2)}
    _write_json_atomic(out_dir / "gate_ppl_kl_report.json", report)
    return {"report_file": "gate_ppl_kl_report.json", "ppl": wt2_ppl.get("ppl"), "gate_passed": bool(gate_ok)}


def _worker_dual_eval(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    from nagi_quant.crown5_eval import _iter_jsonl, _run_suite_pool, _start_llama_server, _stop_llama_server
    t0, out_dir, prep_dir, gguf_path = time.time(), Path(cfg["out_dir"]), Path(cfg["crown5_dir"]), Path(cfg["gguf"])
    deadline_ts = t0 + float(cfg["work_s"])
    ident = _verify_v4_gguf_identity(gguf_path, str(cfg.get("model_tag") or "glimmer_v4_2p38"))
    ep_items, if_items = list(_iter_jsonl(prep_dir / "evalplus.jsonl")), list(_iter_jsonl(prep_dir / "ifeval.jsonl"))
    resume_dirs = [Path(d if d.startswith("/") else f"/results/{d}") for d in str(cfg.get("resume_from") or "").split(",") if d.strip()]
    ep_par, if_par = int(cfg.get("ep_parallel", 48)), int(cfg.get("if_parallel", 24))
    stop_flag = threading.Event()
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.set())

    srv_ep, log_ep = _start_llama_server(gguf_path, port=8081, slot_ctx=12288, parallel=ep_par, reasoning_effort="low")
    srv_if, log_if = None, None
    try:
        srv_if, log_if = _start_llama_server(gguf_path, port=8082, slot_ctx=12288, parallel=if_par, reasoning_effort="low")
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_ep = ex.submit(_run_suite_pool, suite="evalplus", items=ep_items, out_jsonl=out_dir / "evalplus_gens.jsonl", prior_jsonls=[d / "evalplus_gens.jsonl" for d in resume_dirs], port=8081, parallel=ep_par, n_samples=3, temperature=0.6, top_p=0.95, top_k=40, max_tokens=8192, seed_base=42, deadline_ts=deadline_ts - 20.0, stop_flag=stop_flag)
            fut_if = ex.submit(_run_suite_pool, suite="ifeval", items=if_items, out_jsonl=out_dir / "ifeval_gens.jsonl", prior_jsonls=[d / "ifeval_gens.jsonl" for d in resume_dirs], port=8082, parallel=if_par, n_samples=1, temperature=0.6, top_p=0.95, top_k=40, max_tokens=8192, seed_base=42, deadline_ts=deadline_ts - 20.0, stop_flag=stop_flag)
            st_ep, st_if = fut_ep.result(), fut_if.result()
    finally:
        _stop_llama_server(srv_ep)
        if srv_if is not None:
            _stop_llama_server(srv_if)
        for lp, dst in ((log_ep, "llama_server_8081_evalplus.log"), (log_if, "llama_server_8082_ifeval.log")):
            if lp is not None and lp.exists():
                shutil.copyfile(lp, out_dir / dst)

    report = {"stage": "dual_eval", "identity": ident, "servers": {"evalplus_port": 8081, "ifeval_port": 8082, "ep_parallel": ep_par, "if_parallel": if_par}, "suites": {"evalplus": st_ep, "ifeval": st_if}, "all_complete": (st_ep.get("status") == "complete" and st_if.get("status") == "complete"), "wall_s": round(time.time() - t0, 2)}
    _write_json_atomic(out_dir / "dual_eval_report.json", report)
    return {"report_file": "dual_eval_report.json", "all_complete": report["all_complete"]}


def _worker_grade_cpu(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from nagi_quant.crown5_eval import _collect_suite_gens, _grade_evalplus_suite, _grade_ifeval_suite
    t0, out_dir, prep_dir = time.time(), Path(cfg["out_dir"]), Path(cfg["crown5_dir"])
    v4_dirs = [Path(d if d.startswith("/") else f"/results/{d}") for d in str(cfg["v4_dirs"]).split(",") if d.strip()]
    ref_dirs = [Path(d if d.startswith("/") else f"/results/{d}") for d in str(cfg.get("ref_dirs") or "").split(",") if d.strip()]
    if not v4_dirs:
        raise ValueError("grade_cpu requires --v4-dirs pointing to at least one dual_eval job dir")
    ep_v4, if_v4 = _collect_suite_gens(v4_dirs, "evalplus"), _collect_suite_gens(v4_dirs, "ifeval")
    ep_ref, if_ref = (_collect_suite_gens(ref_dirs, "evalplus") if ref_dirs else ep_v4), (_collect_suite_gens(ref_dirs, "ifeval") if ref_dirs else if_v4)
    res_ep = _grade_evalplus_suite(prep_dir, ep_v4, ep_ref, int(cfg.get("workers", 8)), out_dir) if ep_v4 else None
    res_if = _grade_ifeval_suite(prep_dir, if_v4, if_ref, out_dir) if if_v4 else None
    report = {
        "stage": "grade_cpu", "paired_mode": bool(ref_dirs), "v4_dirs": [str(d) for d in v4_dirs], "ref_dirs": [str(d) for d in ref_dirs],
        "sample_counts": {"evalplus_v4": len(ep_v4), "ifeval_v4": len(if_v4)},
        "v4_headline_pct": {
            "evalplus_overall_plus_avg3": round(100.0 * res_ep["overall_plus"]["avg_k"]["mean_a"], 2) if res_ep else None,
            "humaneval_plus_avg3": round(100.0 * res_ep["humaneval_plus"]["avg_k"]["mean_a"], 2) if (res_ep and res_ep.get("humaneval_plus")) else None,
            "mbpp_plus_avg3": round(100.0 * res_ep["mbpp_plus"]["avg_k"]["mean_a"], 2) if (res_ep and res_ep.get("mbpp_plus")) else None,
            "ifeval_prompt_strict": round(100.0 * res_if["prompt_strict"]["mean_a"], 2) if res_if else None,
            "ifeval_inst_strict": round(100.0 * res_if["inst_strict"]["mean_a"], 2) if res_if else None,
        },
        "evalplus": res_ep, "ifeval": res_if, "wall_s": round(time.time() - t0, 2),
    }
    _write_json_atomic(out_dir / "grade_cpu_report.json", report)
    return {"report_file": "grade_cpu_report.json", "v4_headline_pct": report["v4_headline_pct"]}


def _dry_run_report(stage: str, gguf: str, compile_job: str, enable_p19: bool) -> Dict[str, Any]:
    if stage not in STAGE_BOUNDS:
        raise ValueError(f"Unknown --stage {stage!r}; expected one of {VALID_STAGES}")
    core_present = _collect_bundle_paths(REPO_ROOT, require_glimmer_v4=False)
    gv4_path = REPO_ROOT / "src/nagi_quant/glimmer_v4.py"
    gv4_info: Dict[str, Any] = {"path": "src/nagi_quant/glimmer_v4.py", "exists": gv4_path.exists(), "cap_bytes": E25_EXACT_BYTES_DEFAULT}
    if gv4_path.exists():
        if str(REPO_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "src"))
        from nagi_quant import glimmer_v4 as gv4  # type: ignore
        gv4_info["cap_bytes"] = int(getattr(gv4, "E25_EXACT_CAP_BYTES", E25_EXACT_BYTES_DEFAULT))
        gv4_info["compile_signature"] = str(inspect.signature(gv4.run_glimmer_v4_compile))
    sb = STAGE_BOUNDS[stage]
    gpu_flag = f"--gpu {sb['gpu']} " if sb["gpu"] else ""
    return {
        "status": "dry_run_ok", "modal_app": APP_NAME, "modal_volume": VOLUME_NAME, "selected_stage": stage,
        "selected_bounds": {**sb, "startup_timeout_s": 300, "retries": 0, "max_containers": 1, "min_containers": 0, "buffer_containers": 0, "scaledown_window": 2, "single_use_containers": True},
        "ledger_quote_cmd": f"python3 scripts/ledger.py quote {gpu_flag}--cpu {int(sb['cpu'])} --memory-gib {int(sb['memory_mib']) // 1024} --work-s {sb['work_s']} --timeout-s {sb['timeout_s']}",
        "all_stages": STAGE_BOUNDS,
        "volume_paths": {
            "BF16_GGUF": BF16_GGUF, "E25_GGUF": E25_GGUF, "TEMPLATE_UD_GGUF": TEMPLATE_UD_GGUF, "PREP_V4_PT": PREP_V4_PT,
            "VAL128_PT": VAL128_PT, "VALLONG_PT": VALLONG_PT, "OOD_SUITE_JSON": OOD_SUITE_JSON, "CROWN5_DIR": CROWN5_DIR,
            "resolved_v4_gguf": (gguf or (f"/results/{compile_job}/{V4_GGUF_NAME}" if compile_job else f"/results/<compile_job>/{V4_GGUF_NAME}")),
        },
        "enable_p19": bool(enable_p19), "glimmer_v4_contract": gv4_info, "bundle_file_count": len(core_present),
    }


try:
    import modal  # type: ignore

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
    _hf_secrets = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []
    _COMMON_BOUNDS: Dict[str, Any] = {
        "volumes": {"/results": vol}, "startup_timeout": 300, "retries": 0, "min_containers": 0,
        "buffer_containers": 0, "scaledown_window": 2, "single_use_containers": True, "max_containers": 1,
    }

    spin_image = (
        modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.11")
        .entrypoint([])
        .pip_install(
            "torch==2.6.0", "transformers>=4.51,<5.0", "huggingface_hub>=0.27.0", "hf_transfer>=0.1.9",
            "datasets>=3.0.0", "sentencepiece", "protobuf", "gguf", "jsonschema>=4.20", "numpy<2.5",
        )
        .env({"HF_XET_HIGH_PERFORMANCE": "1"})
        .run_commands(
            "mkdir -p /opt/llama_scripts && (test -f /app/convert_hf_to_gguf.py || "
            "curl -fsSL https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py "
            "-o /opt/llama_scripts/convert_hf_to_gguf.py)"
        )
    )

    cpu_image = (
        spin_image
        .pip_install("evalplus>=0.3.1", "nltk>=3.8", "langdetect>=1.0.9", "immutabledict>=4.2", "absl-py>=2.1", "scipy>=1.13", "numba>=0.60")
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

    upload_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("huggingface_hub>=0.27.0", "hf_transfer>=0.1.9")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "0"})
    )

    def _claim_job_dir(job: str) -> Tuple[Path, Optional[Dict[str, Any]]]:
        try:
            vol.reload()
        except Exception:
            pass
        out = Path("/results") / job
        if (out / "status.json").exists() or (out.exists() and any(out.iterdir())):
            return out, {"status": "refused", "why": f"/results/{job}/status.json or non-empty dir already exists (replay guard)"}
        out.mkdir(parents=True, exist_ok=True)
        return out, None

    def _finalize_job(out: Path, t0: float, hw_label: str, work_s: int, stage: str, status: Dict[str, Any]) -> Dict[str, Any]:
        dt = round(time.time() - t0, 2)
        _write_json_atomic(out / "compute.json", {"wall_s": dt, "hardware": hw_label, "work_s": work_s, "stage": stage})
        _write_json_atomic(out / "status.json", {**status, "wall_s": dt})
        vol.commit()
        return status

    def _exec_stage_bounded(job: str, bundle_b64: str, stage: str, cfg: Dict[str, Any], work_s: int, hw_label: str, omp_threads: int = 4) -> Dict[str, Any]:
        t0 = time.time()
        out, refused = _claim_job_dir(job)
        if refused is not None:
            return refused
        root = Path("/root/proj")
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
            tf.extractall(root)

        cfg_p, result_p = Path(f"/tmp/glimmer_v4_{job}_cfg.json"), Path(f"/tmp/glimmer_v4_{job}_res.json")
        _write_json_atomic(cfg_p, {**cfg, "stage": stage, "job": job, "out_dir": str(out), "work_s": int(work_s)})
        env = {
            **os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "OMP_NUM_THREADS": str(omp_threads), "OPENBLAS_NUM_THREADS": str(omp_threads),
            "MKL_NUM_THREADS": str(omp_threads), "NUMBA_CACHE_DIR": "/tmp/numba_cache",
            "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""), "PYTHONPATH": str(root / "src"),
        }
        cmd = [sys.executable, str(root / "scripts/modal_glimmer_v4.py"), "--worker-cfg", str(cfg_p), "--worker-out", str(result_p)]
        print(f"[{hw_label}] + {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True)
        status: Dict[str, Any] = {"status": "ok", "stage": stage, "job": job}
        try:
            rc = proc.wait(timeout=work_s)
            if rc != 0:
                status = {"status": "failed", "stage": stage, "job": job, "rc": rc}
            elif result_p.exists():
                status.update(json.loads(result_p.read_text(encoding="utf-8")))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            status = {"status": "deadline", "stage": stage, "job": job, "work_s": work_s}
        finally:
            cfg_p.unlink(missing_ok=True)
            result_p.unlink(missing_ok=True)
            _finalize_job(out, t0, hw_label, work_s, stage, status)
        return status

    @app.function(image=spin_image, gpu="H200", cpu=4.0, memory=65536, timeout=1260, **_COMMON_BOUNDS)
    def glimmer_v4_canary6_h200(job: str, bundle_b64: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return _exec_stage_bounded(job, bundle_b64, "canary6", cfg, work_s=1140, hw_label="H200-4c64G-canary6", omp_threads=4)

    @app.function(image=spin_image, gpu="H200", cpu=8.0, memory=98304, timeout=6000, **_COMMON_BOUNDS)
    def glimmer_v4_compile52_h200(job: str, bundle_b64: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return _exec_stage_bounded(job, bundle_b64, "compile52", cfg, work_s=5700, hw_label="H200-8c96G-compile52", omp_threads=8)

    @app.function(image=spin_image, gpu="H200", cpu=4.0, memory=65536, timeout=1680, **_COMMON_BOUNDS)
    def glimmer_v4_gate_ppl_kl_h200(job: str, bundle_b64: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return _exec_stage_bounded(job, bundle_b64, "gate_ppl_kl", cfg, work_s=1500, hw_label="H200-4c64G-gate-ppl-kl", omp_threads=4)

    @app.function(image=spin_image, gpu="H200", cpu=8.0, memory=65536, timeout=1980, **_COMMON_BOUNDS)
    def glimmer_v4_dual_eval_h200(job: str, bundle_b64: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return _exec_stage_bounded(job, bundle_b64, "dual_eval", cfg, work_s=1800, hw_label="H200-8c64G-dual-eval", omp_threads=4)

    @app.function(image=cpu_image, cpu=8.0, memory=16384, timeout=720, **_COMMON_BOUNDS)
    def glimmer_v4_grade_cpu(job: str, bundle_b64: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return _exec_stage_bounded(job, bundle_b64, "grade_cpu", cfg, work_s=600, hw_label="CPU-8c16G-grade", omp_threads=2)

    @app.function(image=upload_image, cpu=4.0, memory=16384, secrets=_hf_secrets, timeout=1500, **_COMMON_BOUNDS)
    def glimmer_v4_hf_upload_cpu(
        job: str, gguf_vol_path: str, repo_id: str, path_in_repo: str, readme_text: str,
        assets_map: Optional[Dict[str, bytes]] = None, base_sha256sums: str = "", commit_message: str = "",
    ) -> Dict[str, Any]:
        t0, work_s = time.time(), 1200
        deadline_ts = t0 + work_s
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
        out, refused = _claim_job_dir(job)
        if refused is not None:
            return refused

        status: Dict[str, Any] = {"status": "ok", "stage": "hf_upload", "job": job}
        try:
            from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
            tok = os.environ["HF_TOKEN"]
            api = HfApi(token=tok)
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            src_gguf = Path(gguf_vol_path)
            if not src_gguf.exists():
                raise FileNotFoundError(f"Missing GGUF on Volume: {src_gguf}")
            sz = int(src_gguf.stat().st_size)
            if sz > E25_EXACT_BYTES_DEFAULT:
                raise RuntimeError(f"Refusing upload: {sz:,} B > E25 cap {E25_EXACT_BYTES_DEFAULT:,} B")
            gguf_sha = _sha256_file(src_gguf)
            if time.time() >= deadline_ts:
                raise TimeoutError("work_s=1200 deadline exceeded after SHA256 calculation")

            sha_map: Dict[str, str] = {}
            for raw_ln in (base_sha256sums or "").splitlines():
                parts = raw_ln.strip().split(None, 1)
                if len(parts) == 2:
                    sha_map[parts[1].strip()] = parts[0].strip()
            try:
                remote_sha_p = Path(hf_hub_download(repo_id=repo_id, filename="SHA256SUMS", repo_type="model", token=tok))
                for raw_ln in remote_sha_p.read_text(encoding="utf-8").splitlines():
                    parts = raw_ln.strip().split(None, 1)
                    if len(parts) == 2:
                        sha_map[parts[1].strip()] = parts[0].strip()
            except Exception:
                pass

            ops: List[CommitOperationAdd] = [CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=str(src_gguf))]
            sha_map[path_in_repo] = gguf_sha
            uploaded_assets: List[str] = []
            if assets_map:
                for rel_p, blob in sorted(assets_map.items()):
                    ops.append(CommitOperationAdd(path_in_repo=rel_p, path_or_fileobj=blob))
                    sha_map[rel_p] = hashlib.sha256(blob).hexdigest()
                    uploaded_assets.append(rel_p)
            if readme_text:
                final_readme = readme_text.replace(f"{{{{SHA256:{path_in_repo}}}}}", gguf_sha)
                unresolved = re.findall(r"\{\{SHA256:[^}]+\}\}", final_readme)
                if unresolved:
                    raise ValueError(f"Unresolved SHA256 placeholders in README.md: {unresolved}")
                readme_bytes = final_readme.encode("utf-8")
                ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_bytes))
                sha_map["README.md"] = hashlib.sha256(readme_bytes).hexdigest()

            sha_text = "".join(f"{digest}  {fname}\n" for fname, digest in sorted(sha_map.items()))
            ops.append(CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=sha_text.encode("utf-8")))
            if time.time() >= deadline_ts:
                raise TimeoutError("work_s=1200 deadline exceeded before HF create_commit")
            msg = commit_message.strip() or f"Release {path_in_repo} (Nagi Glimmer V4 2.38 bpw) + SHA256SUMS & Model Card"
            cinfo = api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message=msg)
            report = {
                "stage": "hf_upload", "repo_id": repo_id, "path_in_repo": path_in_repo, "vol_path": gguf_vol_path,
                "bytes": sz, "gib": round(sz / (1024 ** 3), 4), "sha256": gguf_sha, "uploaded_assets": uploaded_assets,
                "updated_readme": bool(readme_text), "commit_oid": getattr(cinfo, "oid", ""),
                "commit_url": getattr(cinfo, "commit_url", ""), "wall_s": round(time.time() - t0, 2),
            }
            _write_json_atomic(out / "hf_upload_report.json", report)
            status.update({"commit_oid": report["commit_oid"], "commit_url": report["commit_url"], "sha256": gguf_sha})
        except TimeoutError as exc:
            status = {"status": "deadline", "stage": "hf_upload", "job": job, "why": str(exc)}
        except Exception as exc:
            status = {"status": "failed", "stage": "hf_upload", "job": job, "error": str(exc)}
        finally:
            _finalize_job(out, t0, "CPU-4c16G-hf-upload", work_s, "hf_upload", status)
        return status

    @app.local_entrypoint()
    def modal_main(
        stage: str = "canary6", job: str = "glimmer_v4_dryrun", dry_run: bool = False,
        bf16_gguf: str = BF16_GGUF, e25_gguf: str = E25_GGUF, base_gguf: str = E25_GGUF,
        prep_pt: str = PREP_V4_PT, val128_pt: str = VAL128_PT, vallong_pt: str = VALLONG_PT,
        ood_suite_json: str = OOD_SUITE_JSON, crown5_dir: str = CROWN5_DIR, gguf: str = "",
        compile_job: str = "", enable_p19: bool = False, skip_arm_b: bool = False,
        layers_subset: str = "0,1,3,11,27,45", cal_limit_per_domain: int = 0, compare_e25: bool = True,
        ep_parallel: int = 48, if_parallel: int = 24, resume_from: str = "", v4_dirs: str = "", ref_dirs: str = "",
        hf_repo: str = HF_REPO_DEFAULT, path_in_repo: str = V4_GGUF_NAME, readme_file: str = "",
        assets_dir: str = "", sha256sums_file: str = "", commit_message: str = "",
    ) -> None:
        if stage not in STAGE_BOUNDS:
            raise ValueError(f"Unknown --stage {stage!r}; choose from {VALID_STAGES}")
        if dry_run:
            print(json.dumps(_dry_run_report(stage, gguf, compile_job, enable_p19), indent=2), flush=True)
            return
        if stage == "hf_upload":
            if not os.environ.get("HF_TOKEN"):
                raise RuntimeError("HF_TOKEN must be exported in local environment for --stage hf_upload")
            vol_gguf = _resolve_target_gguf(gguf, compile_job)
            def_rm, def_ad, def_sh = REPO_ROOT / "docs/model-card/build/README.md", REPO_ROOT / "docs/model-card/build/assets", REPO_ROOT / "docs/model-card/reference.sha256"
            rm_p = Path(readme_file) if readme_file else (def_rm if def_rm.exists() else None)
            ad_p = Path(assets_dir) if assets_dir else (def_ad if def_ad.is_dir() else None)
            sh_p = Path(sha256sums_file) if sha256sums_file else (def_sh if def_sh.exists() else None)
            res = glimmer_v4_hf_upload_cpu.remote(
                job=job, gguf_vol_path=vol_gguf, repo_id=hf_repo, path_in_repo=path_in_repo,
                readme_text=(rm_p.read_text(encoding="utf-8") if (rm_p and rm_p.exists()) else ""),
                assets_map=({f"assets/{p.name}": p.read_bytes() for p in sorted(ad_p.glob("*.png"))} if (ad_p and ad_p.is_dir()) else None),
                base_sha256sums=(sh_p.read_text(encoding="utf-8") if (sh_p and sh_p.exists()) else ""),
                commit_message=commit_message,
            )
            print(json.dumps(res, indent=2), flush=True)
            return

        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        if stage == "canary6":
            parsed_layers = _parse_layers_subset(layers_subset) or CANARY_LAYERS_DEFAULT
            res = glimmer_v4_canary6_h200.remote(job=job, bundle_b64=b64, cfg={
                "bf16_gguf": bf16_gguf, "e25_gguf": e25_gguf, "prep_pt": prep_pt,
                "val128_pt": val128_pt, "vallong_pt": vallong_pt, "ood_suite_json": ood_suite_json,
                "layers_subset": list(parsed_layers), "cal_limit_per_domain": (int(cal_limit_per_domain) if cal_limit_per_domain > 0 else 32),
                "skip_arm_b": bool(skip_arm_b),
            })
        elif stage == "compile52":
            res = glimmer_v4_compile52_h200.remote(job=job, bundle_b64=b64, cfg={
                "bf16_gguf": bf16_gguf, "base_gguf": base_gguf, "prep_pt": prep_pt,
                "enable_p19": bool(enable_p19), "cal_limit_per_domain": (int(cal_limit_per_domain) if cal_limit_per_domain > 0 else None),
            })
        elif stage == "gate_ppl_kl":
            res = glimmer_v4_gate_ppl_kl_h200.remote(job=job, bundle_b64=b64, cfg={
                "gguf": _resolve_target_gguf(gguf, compile_job), "e25_gguf": e25_gguf, "crown5_dir": crown5_dir,
                "val128_pt": val128_pt, "vallong_pt": vallong_pt, "ood_suite_json": ood_suite_json, "compare_e25": bool(compare_e25),
            })
        elif stage == "dual_eval":
            res = glimmer_v4_dual_eval_h200.remote(job=job, bundle_b64=b64, cfg={
                "gguf": _resolve_target_gguf(gguf, compile_job), "crown5_dir": crown5_dir,
                "ep_parallel": int(ep_parallel), "if_parallel": int(if_parallel),
                "resume_from": resume_from, "model_tag": "glimmer_v4_2p38",
            })
        elif stage == "grade_cpu":
            res = glimmer_v4_grade_cpu.remote(job=job, bundle_b64=b64, cfg={
                "crown5_dir": crown5_dir, "v4_dirs": v4_dirs, "ref_dirs": ref_dirs, "workers": 8,
            })
        else:
            raise ValueError(f"Unhandled stage: {stage!r}")
        print(json.dumps(res, indent=2), flush=True)

except ImportError:
    modal = None  # type: ignore


def _dispatch_worker(cfg_path: Path, out_path: Optional[Path]) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dispatch = {"canary6": _worker_canary6, "compile52": _worker_compile52, "gate_ppl_kl": _worker_gate_ppl_kl, "dual_eval": _worker_dual_eval, "grade_cpu": _worker_grade_cpu}
    res = dispatch[str(cfg["stage"])](cfg)
    if out_path is not None:
        _write_json_atomic(out_path, res)


def cli_main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Glimmer-30B V4 (`Nagi-VCQ-2p38bpw`) 5-Stage Modal Orchestrator")
    p.add_argument("--stage", choices=VALID_STAGES, default="canary6", help="Pipeline stage to validate or run")
    p.add_argument("--job", default="glimmer_v4_dryrun", help="Unique Modal job ID (replay-guarded on /results/<job>)")
    p.add_argument("--dry-run", action="store_true", help="Run $0.00 local validation of stage bounds, paths & contract")
    p.add_argument("--gguf", default="", help="Volume path to compiled V4 GGUF (for gate_ppl_kl / dual_eval / hf_upload)")
    p.add_argument("--compile-job", default="", help="Resolve V4 GGUF from /results/<compile_job>/Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf")
    p.add_argument("--enable-p19", action="store_true", help="Enable P19 prune-2048 mode in compile52")
    p.add_argument("--worker-cfg", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-out", default="", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker_cfg:
        _dispatch_worker(Path(args.worker_cfg), Path(args.worker_out) if args.worker_out else None)
        return
    if not args.dry_run:
        raise SystemExit("Cloud launch must run via `nohup modal run --detach scripts/modal_glimmer_v4.py --stage <stage> --job <job> ...` (pass `--dry-run` for local $0.00 validation).")
    print(json.dumps(_dry_run_report(args.stage, args.gguf, args.compile_job, args.enable_p19), indent=2), flush=True)


if __name__ == "__main__":
    cli_main()
