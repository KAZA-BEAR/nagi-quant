"""Nagi-v2 (E22) Stage 0 Hazard Cache & Stage 3B GRPO-Scale RLVR (Pillar XVII T17c & T17d).

- `e22-hazard-cache`: Pure no-grad BF16 forward pass caching exact full-202,048-vocab
  `teacher_exit_prob` h_t* (float32, clamped [1e-7, 1-1e-7]) & `think_mask` before Top-K truncation.
- `e22-grpo-scale`: Scale-Space Advantage-Weighted RLVR (`0.62%` FP16 super-scales + `208` pre/post
  RMSNorms; frozen integer quants, QK-norms, output_norm, output.weight), with PyTorch `_ste_fp16`
  `log pi_old` parity (`max|r-1| < 1e-6`), per-token length-normalized PPO-clip, 3-ch loop/trunc
  reward zeroing, 1:1 5-domain Stage-3A KL + Hazard-Lock anchor, multiplicative trust box, and
  fail-closed G1..G8 kill gates.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.e20_core import (
    DOMAIN_NAME_TO_ID,
    DOMAIN_ORDER,
    MAX_GGUF_BYTES_V2,
    _extract_harmony_exit_token_ids,
    _resolve_beta_floors_tensor,
    _resolve_beta_targets_tensor,
    _resolve_longcot_pt,
    _resolve_onpolicy_pt,
    _resolve_val_long_pt,
    apply_decoupled_norm_prox_and_clamp,
    build_stratified_batch_order,
    check_e20_kill_gates,
    compute_beta_targets_by_domain,
    e20_loss_and_metrics,
    eval_val_long_2048,
    extract_beta_floors_from_val128,
    extract_think_mask_from_gguf_ids,
    load_and_merge_e20_datasets,
    partition_e20_params,
    sort_macro_batch_by_length,
)


def _find_channel_special_ids(gguf_path: Path) -> Dict[str, Any]:
    """Extract Harmony channel/exit token IDs directly from GGUF tokenizer metadata."""
    from nagi_quant.run_apex import _read_gguf_tokenizer_tokens

    toks = _read_gguf_tokenizer_tokens(gguf_path) or []
    exit_ids = _extract_harmony_exit_token_ids(gguf_path)
    channel_id: Optional[int] = None
    message_id: Optional[int] = None
    start_id: Optional[int] = None
    eom_id: Optional[int] = None
    eot_id: Optional[int] = None
    analysis_ids: List[int] = []
    final_ids: List[int] = []
    self_ids: List[int] = []
    for idx, s in enumerate(toks):
        if s == "<|channel|>":
            channel_id = idx
        elif s == "<|message|>":
            message_id = idx
        elif s == "<|start|>":
            start_id = idx
        elif s == "<|eom|>":
            eom_id = idx
        elif s == "<|eot|>":
            eot_id = idx
        elif s in ("analysis", " analysis", "Ġanalysis", "▁analysis"):
            analysis_ids.append(idx)
        elif s in ("final", " final", "Ġfinal", "▁final"):
            final_ids.append(idx)
        elif s in ("self", "=self", " self", "Ġself", "▁self") or s.endswith("=self"):
            self_ids.append(idx)
    return {
        "exit_ids": exit_ids,
        "eom_id": eom_id,
        "eot_id": eot_id,
        "channel_id": channel_id,
        "message_id": message_id,
        "start_id": start_id,
        "analysis_ids": analysis_ids,
        "final_ids": final_ids,
        "self_ids": self_ids,
    }


@torch.no_grad()
def _compute_full_vocab_exit_probs_for_ids(
    teacher: Any,
    input_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    exit_ids: Sequence[int],
    device: torch.device,
    bs: int = 2,
) -> torch.Tensor:
    """Compute exact pre-Top-K full-vocab `h_t* = sum_{v in V_exit} p_t*(v)` in float32 [N, T] (OOM-safe logsumexp)."""
    n_seq, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    t_len = seq_len - 1
    out = torch.full((n_seq, t_len), 1e-7, dtype=torch.float32)
    if not exit_ids:
        return out
    exit_t = torch.tensor(sorted({int(x) for x in exit_ids}), dtype=torch.long, device=device)
    for s in range(0, n_seq, bs):
        e = min(s + bs, n_seq)
        vm_b = valid_mask[s:e]
        any_v = vm_b.any(dim=0)
        last_t = int(torch.nonzero(any_v, as_tuple=False)[-1].item()) + 1 if bool(any_v.any().item()) else t_len
        x_b = input_ids[s:e, : last_t + 1].to(device, non_blocking=True)
        z = teacher(x_b)[:, :-1, :].float()
        # Exact logsumexp + 3-column gather avoids allocating a 3.31 GB full-vocab log_softmax copy on A100-80GB!
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        h_b = torch.exp(z.index_select(-1, exit_t) - lse).sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        out[s:e, :last_t] = h_b.cpu()
        del x_b, z, lse, h_b
    return out


def _extract_valid_mask_matching_e20(raw: Mapping[str, Any], n_seq: int, seq_len: int) -> torch.Tensor:
    t_len = seq_len - 1
    if "valid_mask" in raw and raw["valid_mask"] is not None:
        vm = raw["valid_mask"].to(dtype=torch.bool)
        if vm.shape[1] == seq_len:
            vm = vm[:, :-1] & vm[:, 1:]
        return vm[:, :t_len]
    if "attention_mask" in raw and raw["attention_mask"] is not None:
        am = raw["attention_mask"].to(dtype=torch.bool)
        return am[:, :-1] & am[:, 1:]
    for k_len in ("seq_lens", "valid_len", "valid_lens"):
        if k_len in raw and raw[k_len] is not None:
            sl = raw[k_len].to(dtype=torch.long).view(n_seq, 1)
            pos = torch.arange(t_len, dtype=torch.long).view(1, t_len)
            return pos < (sl - 1).clamp_min(0)
    return torch.ones((n_seq, t_len), dtype=torch.bool)


def cmd_e22_hazard_cache(args: argparse.Namespace) -> None:
    """Stage 0 Hazard Cache: pure no-grad BF16 pass caching exact pre-Top-K `teacher_exit_prob` & `think_mask`."""
    from nagi_quant.e20_pipeline import _resolve_bf16_gguf
    from nagi_quant.run_post_rco import MuseGlimmerGGUFModel

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(args.prep_dir)
    cache_dir = Path(getattr(args, "cache", "/results/cache"))
    bf16_path = _resolve_bf16_gguf(str(getattr(args, "bf16_dir", "/results/cache/glimmer_ggufs")), cache_dir)
    sp = _find_channel_special_ids(bf16_path)
    exit_ids = sp["exit_ids"]
    assert exit_ids, f"Failed to resolve Glimmer/Harmony exit token IDs from {bf16_path}: {sp}"
    has_glimmer_delims = sp["start_id"] is not None and sp["message_id"] is not None and bool(sp["self_ids"])
    has_harmony_delims = sp["channel_id"] is not None and bool(sp["analysis_ids"])
    assert has_glimmer_delims or has_harmony_delims, (
        f"Failed to resolve Glimmer (start/message/self) or Harmony (channel/analysis) delimiters from {bf16_path}: {sp}"
    )

    sources: List[Tuple[str, Path]] = [("prep_v3", prep_dir / "teacher_train_v3.pt")]
    op_dir = str(getattr(args, "onpolicy_dir", "") or "").strip()
    if op_dir:
        sources.append(("onpolicy", _resolve_onpolicy_pt(Path(op_dir))))
    lc_dir = str(getattr(args, "longcot_dir", "") or "").strip()
    if lc_dir:
        sources.append(("longcot", _resolve_longcot_pt(Path(lc_dir))))
    vl_dir = str(getattr(args, "val_long_dir", "") or "").strip()
    if vl_dir:
        sources.append(("val_long", _resolve_val_long_pt(Path(vl_dir))))

    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    cache_payload: Dict[str, Any] = {"special_ids": sp, "sources": {}}
    stats: Dict[str, Any] = {}
    try:
        for tag, pt_path in sources:
            raw_loaded = torch.load(pt_path, map_location="cpu", weights_only=True)
            raw = raw_loaded["val"] if (isinstance(raw_loaded, dict) and "val" in raw_loaded and isinstance(raw_loaded["val"], dict)) else raw_loaded
            ids = raw["input_ids"].to(dtype=torch.long)
            vm = _extract_valid_mask_matching_e20(raw, int(ids.shape[0]), int(ids.shape[1]))
            bs = 1 if ids.shape[1] >= 2048 else 2
            h_star = _compute_full_vocab_exit_probs_for_ids(teacher, ids, vm, exit_ids, device=device, bs=bs)
            think_mask = extract_think_mask_from_gguf_ids(
                ids,
                valid_mask=vm,
                channel_id=sp["channel_id"],
                analysis_ids=sp["analysis_ids"],
                final_ids=sp["final_ids"],
                start_id=sp["start_id"],
                message_id=sp["message_id"],
                self_ids=sp["self_ids"],
                exit_ids=exit_ids,
            )
            cache_payload["sources"][tag] = {
                "path": str(pt_path),
                "n_seqs": int(ids.shape[0]),
                "seq_len": int(ids.shape[1]),
                "teacher_exit_prob": h_star,
                "think_mask": think_mask,
            }
            tm_cnt = int(think_mask.sum().item())
            h_mean = float(h_star[think_mask].mean().item()) if tm_cnt > 0 else 0.0
            h_sum_seq = float((h_star * think_mask.float()).sum(dim=-1).mean().item())
            stats[tag] = {
                "n_seqs": int(ids.shape[0]),
                "seq_len": int(ids.shape[1]),
                "think_tokens": tm_cnt,
                "think_frac": round(tm_cnt / max(1, int(vm.sum().item())), 4),
                "h_star_think_mean": round(h_mean, 6),
                "h_star_cum_per_seq": round(h_sum_seq, 5),
            }
            print(f"[e22-hazard-cache] {tag}: {stats[tag]}", flush=True)
            del raw, ids, vm, h_star, think_mask
    finally:
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_pt = out_dir / "hazard_cache.pt"
    torch.save(cache_payload, out_pt)
    summary = {
        "stage": "e22_hazard_cache",
        "bf16_path": str(bf16_path),
        "out_pt": str(out_pt),
        "out_mb": round(out_pt.stat().st_size / (1024**2), 2),
        "special_ids": sp,
        "stats": stats,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "e22_hazard_cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[e22-hazard-cache] DONE in {summary['wall_s']}s | {summary['out_mb']} MB -> {out_pt}", flush=True)


def compute_grpo_token_ppo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    gen_mask: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float = 0.12,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Per-token length-normalized PPO-clip surrogate (`[P1-T3]`, Pillar XVII T17d).

    Args:
        logp_new: `[G, T]` differentiable log pi_theta(y_t | y_{<t})
        logp_old: `[G, T]` detached PyTorch `_ste_fp16` reference log pi_{theta_old}
        gen_mask: `[G, T]` bool mask for valid assistant generation tokens
        advantages: `[G]` RLOO / group-normalized verifiable advantages
    """
    m = gen_mask.to(dtype=torch.float32)
    lens = m.sum(dim=-1).clamp_min(1.0)
    log_ratio = (logp_new.float() - logp_old.detach().float()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.to(device=logp_new.device, dtype=torch.float32).view(-1, 1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - float(eps_clip), 1.0 + float(eps_clip)) * adv
    tok_obj = torch.minimum(unclipped, clipped) * m
    seq_obj = tok_obj.sum(dim=-1) / lens
    loss = -seq_obj.mean()
    with torch.no_grad():
        max_dev = ((ratio - 1.0).abs() * m).max() if bool((m > 0).any().item()) else torch.zeros((), device=logp_new.device)
        clip_frac = (((ratio - 1.0).abs() > float(eps_clip)).float() * m).sum() / m.sum().clamp_min(1.0)
    return loss, {
        "grpo_loss": loss.detach(),
        "max_ratio_dev": max_dev.detach(),
        "clip_frac": clip_frac.detach(),
    }


def compute_rloo_advantages(rewards: Sequence[float], eps: float = 1e-4) -> List[float]:
    """Unbiased leave-one-out group advantages normalized by group std."""
    g = len(rewards)
    if g <= 1:
        return [0.0] * g
    vals = [float(r) for r in rewards]
    tot = sum(vals)
    mean = tot / float(g)
    var = sum((r - mean) ** 2 for r in vals) / float(g)
    std = math.sqrt(var + float(eps))
    return [(r - (tot - r) / float(g - 1)) / std for r in vals]


def _extract_mbpp_train_spec(r: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """Extract verifiable MBPP train/val problem strictly OUTSIDE test split (`task_id > 510`)."""
    raw_tid = r.get("task_id")
    if raw_tid is not None:
        try:
            tid_num = int(str(raw_tid).rsplit("/", 1)[-1])
        except (TypeError, ValueError):
            return None
        if tid_num <= 510:
            return None
    desc = str(r.get("prompt") or r.get("text") or "").strip()
    ref_code = str(r.get("code") or "").strip()
    setup_parts: List[str] = []
    if r.get("test_setup_code"):
        setup_parts.append(str(r["test_setup_code"]))
    if isinstance(r.get("test_imports"), list):
        setup_parts.extend(str(x) for x in r["test_imports"] if x)
    setup_code = "\n".join(setup_parts).strip()
    test_list = r.get("test_list")
    if isinstance(test_list, list) and test_list:
        test_code = "\n".join(str(x) for x in test_list)
        ex_assert = str(test_list[0]).strip()
    elif r.get("test"):
        test_code = str(r["test"])
        ex_assert = ""
    else:
        return None
    if not desc or len(desc) < 40 or not test_code.strip():
        return None
    sig_block = ""
    target_src = ex_assert or test_code
    for m_d in re.finditer(r"^(def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:->[^:]+)?:)", ref_code, re.M):
        if re.search(rf"\b{re.escape(m_d.group(2))}\s*\(", target_src):
            sig_block = m_d.group(1)
            break
    if not sig_block:
        return None
    if ex_assert:
        sig_block = f"{sig_block}\n# Example: {ex_assert}".strip()
    prompt_str = (
        "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
        f"Problem:\n{desc}\n\nSignature:\n```python\n{sig_block}\n```"
    )
    return {
        "prompt": prompt_str,
        "desc": desc,
        "setup_code": setup_code,
        "test_code": test_code,
        "sig_block": sig_block,
    }


def _extract_harmony_final_channel(text: str) -> str:
    """Return final user-facing assistant text for Muse-Glimmer (`to=user<|message|>`) or Harmony (`<|channel|>final<|message|>`)."""
    for marker in ("<|start|>assistant to=user<|message|>", "to=user<|message|>", "<|channel|>final<|message|>"):
        idx = text.rfind(marker)
        if idx >= 0:
            body = text[idx + len(marker) :]
            for stop_tok in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|return|>", "<|end|>"):
                if stop_tok in body:
                    body = body.split(stop_tok, 1)[0]
            return body
    return text


def _source_verifiable_rlvr_prompts(
    cache_dir: Path,
    prep_dir: Path,
    val64_dir: Path,
    ood_suite_path: Optional[Path],
    n_math: int = 128,
    n_code: int = 64,
    seed: int = 202622,
) -> List[Dict[str, Any]]:
    """Source strictly Zero-Leak verifiable Math & Code prompts (exact answer / unit-test verifiable)."""
    from datasets import load_dataset
    from nagi_quant.e20_pipeline import (
        _load_e21_forbidden_bundle,
        _strip_prompt_boilerplate,
    )
    from nagi_quant.eval_harness import extract_math_boxed

    forbidden_idx, _, _, _ = _load_e21_forbidden_bundle(
        prep_dir=prep_dir,
        cache_dir=cache_dir,
        val64_dir=str(val64_dir),
        ood_suite_path=str(ood_suite_path) if (ood_suite_path is not None and ood_suite_path.exists()) else "",
    )
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    # 1. Verifiable Competition Math (Hendrycks MATH / NuminaMath-CoT train splits excluded from MATH-500 & OOD!)
    math_cands: List[Dict[str, Any]] = []
    for ds_name, split_name in (
        ("EleutherAI/hendrycks_math", "train"),
        ("AI-MO/NuminaMath-CoT", "train"),
    ):
        if len(math_cands) >= n_math * 4:
            break
        try:
            if ds_name == "EleutherAI/hendrycks_math":
                for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
                    ds = load_dataset(ds_name, sub, split=split_name)
                    for row in ds:
                        lvl = str(row.get("level", ""))
                        if lvl not in ("Level 4", "Level 5"):
                            continue
                        prob = str(row.get("problem", "")).strip()
                        sol = str(row.get("solution", "")).strip()
                        ans = extract_math_boxed(sol)
                        if not prob or not ans or len(prob) < 35 or len(prob) > 1200:
                            continue
                        if forbidden_idx.is_contaminated(_strip_prompt_boilerplate(prob)):
                            continue
                        math_cands.append({
                            "kind": "math",
                            "prompt": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{prob}",
                            "answer": ans,
                            "raw_text": prob,
                        })
            else:
                ds = load_dataset(ds_name, split=split_name, streaming=True)
                for row in ds:
                    if len(math_cands) >= n_math * 5:
                        break
                    prob = str(row.get("problem", "")).strip()
                    sol = str(row.get("solution", "")).strip()
                    ans = extract_math_boxed(sol)
                    if not prob or not ans or len(prob) < 40 or len(prob) > 1000:
                        continue
                    if forbidden_idx.is_contaminated(_strip_prompt_boilerplate(prob)):
                        continue
                    math_cands.append({
                        "kind": "math",
                        "prompt": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{prob}",
                        "answer": ans,
                        "raw_text": prob,
                    })
        except Exception as exc:
            print(f"[e22-grpo] warn sourcing {ds_name}: {exc}", flush=True)

    rng.shuffle(math_cands)
    seen_m: set[str] = set()
    for c in math_cands:
        key = c["raw_text"][:120].lower()
        if key in seen_m:
            continue
        seen_m.add(key)
        items.append(c)
        if sum(1 for x in items if x["kind"] == "math") >= n_math:
            break

    # 2. Verifiable Python Code (parquet-backed google-research-datasets/mbpp train/val strictly task_id > 510!)
    code_cands: List[Dict[str, Any]] = []
    for cfg, spl in (("sanitized", "train"), ("full", "train"), ("sanitized", "validation"), ("full", "validation")):
        if len(code_cands) >= n_code * 3:
            break
        try:
            ds = load_dataset("google-research-datasets/mbpp", cfg, split=spl)
            for row in ds:
                spec = _extract_mbpp_train_spec(row)
                if spec is None:
                    continue
                if forbidden_idx.is_contaminated(_strip_prompt_boilerplate(spec["desc"])):
                    continue
                code_cands.append({
                    "kind": "code",
                    "prompt": spec["prompt"],
                    "test_code": spec["test_code"],
                    "setup_code": spec.get("setup_code", ""),
                    "raw_text": spec["desc"],
                })
        except Exception as exc:
            print(f"[e22-grpo] warn sourcing google-research-datasets/mbpp/{cfg}/{spl}: {exc}", flush=True)

    rng.shuffle(code_cands)
    seen_c: set[str] = set()
    for c in code_cands:
        key = c["raw_text"][:120].lower()
        if key in seen_c:
            continue
        seen_c.add(key)
        items.append(c)
        if sum(1 for x in items if x["kind"] == "code") >= n_code:
            break

    rng.shuffle(items)
    print(
        f"[e22-grpo] Sourced {len(items)} zero-leak verifiable RLVR prompts "
        f"(math={sum(1 for x in items if x['kind']=='math')}, code={sum(1 for x in items if x['kind']=='code')})",
        flush=True,
    )
    return items


def cmd_e22_grpo_scale(args: argparse.Namespace) -> None:
    """Stage 3B Scale-Space Advantage-Weighted RLVR (`GRPO-Scale`, Pillar XVII T17d + [P1-T3])."""
    import urllib.request

    from nagi_quant.e20_pipeline import (
        _apply_template_server,
        _grade_ood_code_one,
        _start_llama_server_e20,
        _tokenize_special,
        run_e20_hard_smoke,
    )
    from nagi_quant.eval_harness import (
        analyze_generation_health,
        extract_math_boxed,
        math_answers_equiv_v2,
    )
    from nagi_quant.post_rco_codecs import (
        read_gguf_index,
        read_tensor_raw,
    )
    from nagi_quant.run_post_rco import (
        MuseGlimmerGGUFModel,
        _find_bin,
        _stop_llama_server,
        _verify_pytorch_vs_llamacpp,
    )
    from nagi_quant.run_sprint import (
        _build_ctrl_boundary_mask,
        _eval_val128,
        _get_bos_id,
        _patch_gguf_file_type_inplace,
        stream_export_patched_gguf,
    )

    t0 = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(args.prep_dir)
    src_gguf = Path(args.src_gguf)
    cache_dir = Path(getattr(args, "cache", "/results/cache"))
    val64_dir = Path(getattr(args, "val64_dir", "/results/sprint_jinja_prep_v2"))
    ood_suite_p = Path(args.ood_suite) if str(getattr(args, "ood_suite", "") or "").strip() else None
    work_s = int(getattr(args, "work_s", 2200))
    deadline_ts = t0 + float(work_s) - 90.0
    seed = int(getattr(args, "seed", 202622))
    g_size = int(getattr(args, "group_size", 6))
    max_rollout_tok = int(getattr(args, "max_rollout_tokens", 2048))
    max_gguf_bytes = int(getattr(args, "max_gguf_bytes", MAX_GGUF_BYTES_V2))
    beta_kl = float(getattr(args, "beta_kl", 0.35))
    eps_clip = float(getattr(args, "eps_clip", 0.12))
    lr_scale = float(getattr(args, "lr_scale", 5e-5))
    lr_norm = float(getattr(args, "lr_norm", 1.5e-5))
    scale_trust = float(getattr(args, "scale_trust", 0.08))
    norm_trust = float(getattr(args, "norm_trust", 0.015))
    total_steps = int(getattr(args, "steps", 24))

    # 1. Source zero-leak verifiable prompts
    prompts = _source_verifiable_rlvr_prompts(
        cache_dir=cache_dir,
        prep_dir=prep_dir,
        val64_dir=val64_dir,
        ood_suite_path=ood_suite_p,
        n_math=int(getattr(args, "n_math_prompts", 128)),
        n_code=int(getattr(args, "n_code_prompts", 64)),
        seed=seed,
    )
    assert len(prompts) >= 32, f"Too few zero-leak RLVR prompts: {len(prompts)}"

    # 2. Sample G rollouts per prompt via llama-server (token IDs only!) & grade with 3-ch loop zeroing
    port = int(getattr(args, "port", 18972))
    parallel = int(getattr(args, "parallel", 64))
    ctx_size = max(4096, max_rollout_tok + 1024)
    srv, log_p = _start_llama_server_e20(
        src_gguf,
        port=port,
        ctx_size=ctx_size,
        parallel=parallel,
        reasoning_effort="low",
    )
    active_groups: List[Dict[str, Any]] = []
    rollout_stats = {"total_prompts": len(prompts), "total_rollouts": 0, "loops_zeroed": 0, "truncs_zeroed": 0, "active_prompts": 0}
    try:
        bos_id = _get_bos_id(port)
        # Pre-render & pre-tokenize each unique prompt ONCE (instead of 1,152 redundant calls!)
        prompt_tok_cache: Dict[int, List[int]] = {}
        for pi, p_item in enumerate(prompts):
            rendered = _apply_template_server(port, p_item["prompt"], reasoning_effort="low")
            pids = _tokenize_special(port, rendered, add_special=False, parse_special=True)
            if bos_id is not None and (not pids or pids[0] != bos_id):
                pids = [bos_id] + pids
            prompt_tok_cache[pi] = pids

        def _run_one(p_idx: int, g_idx: int) -> Tuple[int, int, Dict[str, Any]]:
            prompt_ids = prompt_tok_cache[p_idx]
            payload = json.dumps({
                "prompt": prompt_ids,
                "n_predict": int(max_rollout_tok),
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "seed": int(seed + p_idx * 101 + g_idx),
                "return_tokens": True,
                "special": True,
                "cache_prompt": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_toks = data.get("tokens") or []
            gen_toks = [int(t["id"] if isinstance(t, dict) else t) for t in raw_toks]
            content = str(data.get("content") or "")
            if not gen_toks and content:
                gen_toks = _tokenize_special(port, content, add_special=False, parse_special=True)
            if data.get("stopped_eos") and data.get("stopping_word"):
                sw_toks = _tokenize_special(port, str(data["stopping_word"]), add_special=False, parse_special=True)
                if sw_toks and (not gen_toks or gen_toks[-len(sw_toks):] != sw_toks):
                    gen_toks.extend(sw_toks)
            return p_idx, g_idx, {"prompt_ids": prompt_ids, "tokens": gen_toks, "content": content}

        by_prompt: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(prompts))}
        jobs = [(pi, gi) for pi in range(len(prompts)) for gi in range(g_size)]
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            futs = [ex.submit(_run_one, pi, gi) for pi, gi in jobs]
            for fut in as_completed(futs):
                try:
                    pi, gi, comp = fut.result()
                    by_prompt[pi].append(comp)
                except Exception as exc:
                    print(f"[e22-grpo] rollout error: {exc}", flush=True)
    finally:
        _stop_llama_server(srv)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Grade all rollouts with exact v2 grader + 3-channel loop/truncation zeroing (`Law #16`)
    for pi, p_item in enumerate(prompts):
        comps = by_prompt.get(pi, [])
        if len(comps) < 2:
            continue
        scored: List[Dict[str, Any]] = []
        for c in comps:
            gen_ids = [int(x) for x in (c.get("tokens") or [])]
            prompt_ids = [int(x) for x in (c.get("prompt_ids") or [])]
            text = str(c.get("content") or "")
            if not gen_ids or not prompt_ids:
                continue
            rollout_stats["total_rollouts"] += 1
            health = analyze_generation_health(
                text, token_ids=gen_ids, completion_tokens=len(gen_ids), max_tokens=max_rollout_tok,
            )
            is_loop = bool(health.get("is_loop", False))
            is_trunc = bool(health.get("is_truncated", False)) or (len(gen_ids) >= max_rollout_tok - 4)
            if is_loop:
                rollout_stats["loops_zeroed"] += 1
            if is_trunc:
                rollout_stats["truncs_zeroed"] += 1
            final_text = _extract_harmony_final_channel(text)
            if is_loop or is_trunc:
                r_eff = 0.0
            elif p_item["kind"] == "math":
                pred = extract_math_boxed(final_text)
                if pred is None:
                    pred = extract_math_boxed(text)
                gold_raw = str(p_item["answer"])
                r_eff = 1.0 if (pred is not None and math_answers_equiv_v2(pred, gold_raw)) else 0.0
            else:
                r_eff = 1.0 if _grade_ood_code_one(final_text, p_item["test_code"], p_item.get("setup_code", "")) else 0.0
            full_ids = prompt_ids + gen_ids
            if len(full_ids) > max_rollout_tok + 768:
                continue
            scored.append({
                "full_ids": full_ids,
                "prompt_len": len(prompt_ids),
                "gen_len": len(gen_ids),
                "reward": r_eff,
            })
        if len(scored) < 2:
            continue
        r_sum = sum(x["reward"] for x in scored)
        # Keep ONLY variance-active frontier prompts (T17d: 0 < R_bar < 1 => Var_p(R) > 0!)
        if 0.0 < r_sum < float(len(scored)):
            advs = compute_rloo_advantages([x["reward"] for x in scored])
            for x, a in zip(scored, advs):
                x["adv"] = float(a)
            active_groups.append({"kind": p_item["kind"], "rollouts": scored, "mean_r": r_sum / len(scored)})

    rollout_stats["active_prompts"] = len(active_groups)
    print(f"[e22-grpo] Rollout phase done ({time.time()-t0:.1f}s): {rollout_stats}", flush=True)
    if len(active_groups) < 8:
        raise RuntimeError(f"Insufficient variance-active frontier prompts ({len(active_groups)} < 8)")

    # 3. Load Stage-3A GGUF into PyTorch `_ste_fp16` model + cache exact reference `log pi_old` ([P1-T3]!)
    prep_meta = json.loads((prep_dir / "prep_v3_summary.json").read_text(encoding="utf-8"))
    u_val128 = prep_meta["unsloth_val_128"]
    beta_floors_dict = extract_beta_floors_from_val128(u_val128)
    beta_floors_t = _resolve_beta_floors_tensor(beta_floors_dict, device=device)
    beta_targets_dict = compute_beta_targets_by_domain(beta_floors_dict, offset=0.006, cap=0.990)
    beta_targets_t = _resolve_beta_targets_tensor(beta_targets_dict, device=device) if beta_targets_dict else None
    beta_upper = float(getattr(args, "beta_upper", 0.994))

    train_t = load_and_merge_e20_datasets(
        prep_dir,
        onpolicy_dir=str(getattr(args, "onpolicy_dir", "") or "") or None,
        longcot_dir=str(getattr(args, "longcot_dir", "") or "") or None,
        hazard_cache_dir=str(getattr(args, "hazard_cache_dir", "") or "") or None,
    )
    vb = torch.load(prep_dir / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    val_t, val_slices = vb["val"], vb["slices"]
    ctrl_ids = sorted({int(t) for t in vb["ctrl_ids"] if int(t) >= 200000})
    ctrl_t = torch.tensor(ctrl_ids, dtype=torch.long, device=device)
    exit_ids = _extract_harmony_exit_token_ids(src_gguf)

    val_long_dir = str(getattr(args, "val_long_dir", "") or "").strip()
    val_long_raw = torch.load(_resolve_val_long_pt(Path(val_long_dir)), map_location="cpu", weights_only=True) if val_long_dir else None

    ref_norm_str = str(getattr(args, "unsloth_gguf", "") or prep_meta.get("unsloth_xxs_path", "")).strip()
    ref_norm_path = Path(ref_norm_str) if (ref_norm_str and Path(ref_norm_str).is_file()) else src_gguf
    _, ref_tidx = read_gguf_index(ref_norm_path)
    with open(ref_norm_path, "rb") as fr:
        ref_out_norm_l2 = float(np.linalg.norm(read_tensor_raw(fr, ref_tidx["output_norm.weight"]).view(np.float32).copy()))

    model = MuseGlimmerGGUFModel(
        src_gguf, device=device, trainable=True, train_lmhead_subscales=True,
        bottleneck_mode=True, train_lattice_codes=False,
    )
    model.gradient_checkpointing = True
    scale_params, norm_params, iq_sub_mods, part_meta = partition_e20_params(model)
    init_scales = [p.detach().clone() for p in scale_params]
    init_norms = [p.detach().clone() for p in norm_params]
    out_norm_ratio = float(model.gguf_norm_map["output_norm.weight"].detach().float().norm().item()) / max(ref_out_norm_l2, 1e-12)

    # Exact PyTorch `_ste_fp16` reference log pi_old pass ([P1-T3] zero step-0 TIM!, bs=2 length-sorted!)
    model.eval()
    all_ros = [ro for grp in active_groups for ro in grp["rollouts"]]
    all_ros_sorted = sorted(all_ros, key=lambda r: len(r["full_ids"]))
    with torch.no_grad():
        for ri in range(0, len(all_ros_sorted), 2):
            chunk = all_ros_sorted[ri : ri + 2]
            max_l = max(len(r["full_ids"]) for r in chunk)
            x = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            for bi, r in enumerate(chunk):
                x[bi, : len(r["full_ids"])] = torch.tensor(r["full_ids"], dtype=torch.long, device=device)
            logits = model(x)[:, :-1, :]
            lsm = F.log_softmax(logits.float(), dim=-1)
            tgt = x[:, 1:]
            lp = torch.gather(lsm, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
            for bi, r in enumerate(chunk):
                r["logp_old"] = lp[bi, : len(r["full_ids"]) - 1].cpu()
            del x, logits, lsm, tgt, lp
        # Step-0 parity self-audit: recompute first rollout and verify max|r - 1| < 1e-6
        ro0 = active_groups[0]["rollouts"][0]
        x0 = torch.tensor(ro0["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
        lsm0 = F.log_softmax(model(x0)[:, :-1, :].float(), dim=-1)
        lp0 = torch.gather(lsm0, dim=-1, index=x0[:, 1:].unsqueeze(-1)).squeeze(-1).squeeze(0)
        step0_max_dev = float((torch.exp(lp0 - ro0["logp_old"].to(device)) - 1.0).abs().max().item())
        assert step0_max_dev < 1e-6, f"[P1-T3] Step-0 log pi_old parity violated: {step0_max_dev}"
        print(f"[e22-grpo] Step-0 PyTorch _ste_fp16 log pi_old parity PASS: max|r-1|={step0_max_dev:.2e}", flush=True)
        del x0, lsm0, lp0

    init_val128 = _eval_val128(model, val_t, val_slices, ctrl_ids, device=device, bs=4, alpha_skew=0.10, lambda_margin=0.20, margin_cap=2.0)
    init_val_long = eval_val_long_2048(model, val_long_raw, device=device, bs=2, exit_token_ids=exit_ids) if val_long_raw is not None else None
    print(f"[e22-grpo] INIT val128 comp={init_val128['composite']:.6f} fw={init_val128['fw_kl']:.6f} | val_long={init_val_long}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    kl_order = build_stratified_batch_order(
        train_t["domain_ids"].tolist(),
        train_t["is_on_policy"].to(dtype=torch.int64).tolist(),
        macro_bs=8,
        seed=seed,
    )
    vm_kl_all = train_t["valid_mask"]
    pos_kl = torch.arange(1, int(vm_kl_all.shape[1]) + 1, dtype=torch.int32).unsqueeze(0)
    kl_seq_last_t: List[int] = (vm_kl_all.to(torch.int32) * pos_kl).max(dim=1).values.tolist()
    del pos_kl
    kl_cur = 0
    has_t10 = train_t["top10_logits"] is not None
    has_haz = train_t.get("teacher_exit_prob") is not None and train_t.get("think_mask") is not None
    if str(getattr(args, "hazard_cache_dir", "") or "").strip() and not has_haz:
        raise RuntimeError("Fail-closed: --hazard-cache-dir was set for GRPO but teacher_exit_prob/think_mask failed to load!")

    def _next_kl_idxs(k: int) -> List[int]:
        nonlocal kl_cur
        out_i: List[int] = []
        while len(out_i) < k:
            if kl_cur >= len(kl_order):
                kl_cur = 0
            take = min(k - len(out_i), len(kl_order) - kl_cur)
            out_i.extend(kl_order[kl_cur : kl_cur + take])
            kl_cur += take
        return sort_macro_batch_by_length(out_i, kl_seq_last_t)

    rng_tr = random.Random(seed + 7)
    rng_tr.shuffle(active_groups)
    groups_per_step = max(2, min(4, len(active_groups) // 4))
    best_snap = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    best_step = 0
    best_val128 = init_val128
    history: List[Dict[str, Any]] = []

    model.train()
    for step in range(1, total_steps + 1):
        if time.time() >= deadline_ts - 600.0:
            print(f"[e22-grpo] DEADLINE GRACE at step {step}/{total_steps}; stopping cleanly to export+verify+smoke.", flush=True)
            break
        prog = (step - 1) / float(max(1, total_steps - 1))
        lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_scale * lr_mult
        opt.param_groups[1]["lr"] = lr_norm * lr_mult
        opt.zero_grad(set_to_none=True)

        # (A) GRPO-Scale RLVR gradient accumulation (bs=2 length-sorted batching for 2x throughput!)
        picked_grps = [active_groups[((step - 1) * groups_per_step + j) % len(active_groups)] for j in range(groups_per_step)]
        step_ros = sorted([ro for g in picked_grps for ro in g["rollouts"]], key=lambda r: len(r["full_ids"]))
        total_ro = len(step_ros)
        grpo_loss_acc = 0.0
        max_dev_step = 0.0
        for ri in range(0, total_ro, 2):
            chunk = step_ros[ri : ri + 2]
            cb = len(chunk)
            max_l = max(len(r["full_ids"]) for r in chunk)
            max_t = max_l - 1
            x = torch.zeros((cb, max_l), dtype=torch.long, device=device)
            lp_old = torch.zeros((cb, max_t), dtype=torch.float32, device=device)
            gm = torch.zeros((cb, max_t), dtype=torch.bool, device=device)
            adv_l: List[float] = []
            for bi, ro in enumerate(chunk):
                l_i = len(ro["full_ids"])
                x[bi, :l_i] = torch.tensor(ro["full_ids"], dtype=torch.long, device=device)
                lp_old[bi, : l_i - 1] = ro["logp_old"].to(device)
                gm[bi, max(0, ro["prompt_len"] - 1) : l_i - 1] = True
                adv_l.append(float(ro["adv"]))
            logits = model(x)[:, :-1, :]
            lsm = F.log_softmax(logits.float(), dim=-1)
            lp_new = torch.gather(lsm, dim=-1, index=x[:, 1:].unsqueeze(-1)).squeeze(-1)
            adv_t = torch.tensor(adv_l, dtype=torch.float32, device=device)
            l_g, m_g = compute_grpo_token_ppo_loss(lp_new, lp_old, gm, adv_t, eps_clip=eps_clip)
            (l_g * (float(cb) / float(total_ro))).backward()
            grpo_loss_acc += float(m_g["grpo_loss"].item()) * (float(cb) / float(total_ro))
            max_dev_step = max(max_dev_step, float(m_g["max_ratio_dev"].item()))
            del x, logits, lsm, lp_new, lp_old, gm, adv_t, l_g, m_g

        # (B) 1:1 5-Domain Stage-3A Teacher-KL + Hazard-Lock Anchor (`beta_kl`)
        kl_idxs = _next_kl_idxs(8)
        kl_acc = 0.0
        for si in range(0, len(kl_idxs), 2):
            bi = kl_idxs[si : si + 2]
            vm_cpu = train_t["valid_mask"][bi]
            any_v = vm_cpu.any(dim=0)
            last_t = int(torch.nonzero(any_v, as_tuple=False)[-1].item()) + 1 if bool(any_v.any().item()) else int(vm_cpu.shape[1])
            x_k = train_t["input_ids"][bi, : last_t + 1].to(device)
            z_k = model(x_k)[:, :-1, :]
            ti_k = train_t["top_idx"][bi, :last_t].to(device, dtype=torch.long)
            tp_k = train_t["top_prob"][bi, :last_t].to(device)
            tl_k = train_t["tail_prob"][bi, :last_t].to(device)
            vm_k = vm_cpu[:, :last_t].to(device)
            dom_k = train_t["domain_ids"][bi].to(device)
            on_k = train_t["is_on_policy"][bi].to(device)
            t10_k = train_t["top10_logits"][bi, :last_t].to(device) if has_t10 else None
            h_k = train_t["teacher_exit_prob"][bi, :last_t].to(device) if has_haz else None
            tm_k = train_t["think_mask"][bi, :last_t].to(device) if has_haz else None
            _, cm_k = _build_ctrl_boundary_mask(x_k[:, 1:], ti_k, ctrl_t)
            l_kl, _ = e20_loss_and_metrics(
                z_k, ti_k, tp_k, tl_k,
                ctrl_mask=cm_k, valid_mask=vm_k, is_on_policy=on_k, domain_ids=dom_k,
                input_ids=x_k, top10_logits=t10_k,
                beta_floors_by_domain=beta_floors_t, beta_targets_by_domain=beta_targets_t,
                fkl_off_weight=0.50, jsd4_off_weight=0.50, fkl_on_weight=0.75, srkl_on_weight=0.25,
                tail_target="hybrid", beta_tail_fkl=0.25, tau0_fkl=0.40, beta_tail_jsd4=0.20, tau0_jsd4=0.25,
                ctrl_weight=1.5, ctrl_exit_weight=1.0,
                exit_token_ids=exit_ids, teacher_exit_prob=h_k, think_mask=tm_k,
                lambda_fork_ent=0.8, lambda_haz_kl=1.0, lambda_haz_lock=8.0, lambda_haz_antiloop=3.0,
            )
            (beta_kl * l_kl / 4.0).backward()
            kl_acc += float(l_kl.item()) / 4.0
            del x_k, z_k, l_kl

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, max_norm=1.0)
        opt.step()

        # Multiplicative trust-region box around Stage 3A (`±8%` scales, `±1.5%` pre/post norms!)
        with torch.no_grad():
            for p, p0 in zip(scale_params, init_scales):
                lo = p0 * (1.0 - scale_trust)
                hi = p0 * (1.0 + scale_trust)
                p.copy_(torch.clamp(p, lo, hi).clamp(0.5, 2.0))
        apply_decoupled_norm_prox_and_clamp(norm_params, init_norms, lr_norm=lr_norm * lr_mult, wd_prox=20.0, max_rel_drift=norm_trust)

        if step % 6 == 0 or step == total_steps:
            vm = _eval_val128(model, val_t, val_slices, ctrl_ids, device=device, bs=4, alpha_skew=0.10, lambda_margin=0.20, margin_cap=2.0)
            model.train()
            _, g_cur = check_e20_kill_gates(
                vm, u_val128, verify_res=None, smoke_res=None,
                gguf_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
                beta_floors=beta_floors_dict, beta_upper=beta_upper, max_gguf_bytes=max_gguf_bytes,
            )
            g17 = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if g_cur["gates"][k]["passed"])
            history.append({"step": step, "grpo_loss": round(grpo_loss_acc, 5), "kl_anchor": round(kl_acc, 5), "max_dev": round(max_dev_step, 4), "g17": g17, "comp": vm["composite"], "fw_kl": vm["fw_kl"]})
            print(f"[e22-grpo] step={step}/{total_steps} grpo={grpo_loss_acc:.4f} kl={kl_acc:.4f} max_dev={max_dev_step:.4f} G1-7={g17}/7 comp={vm['composite']:.6f} fw={vm['fw_kl']:.6f}", flush=True)
            # Keep latest step that preserves all 7/7 KL/tail/beta gates & bounded KL drift!
            if g17 == 7 and float(vm["fw_kl"]) <= float(u_val128["fw_kl"]) * 0.985 and float(vm["composite"]) <= float(init_val128["composite"]) * 1.03:
                best_step = step
                best_val128 = vm
                best_snap = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    # Restore best gate-passing GRPO snapshot
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in best_snap:
                p.copy_(best_snap[k].to(device))
    final_val128 = _eval_val128(model, val_t, val_slices, ctrl_ids, device=device, bs=4, alpha_skew=0.10, lambda_margin=0.20, margin_cap=2.0)
    final_val_long = eval_val_long_2048(model, val_long_raw, device=device, bs=2, exit_token_ids=exit_ids) if val_long_raw is not None else None

    del best_snap, active_groups, train_t, val_t, vb, opt, scale_params, norm_params, init_scales, init_norms, val_long_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dst_name = str(getattr(args, "dst_name", "") or "Muse-Glimmer-1.5-30B-Nagi-v2-3B-IQ2_XXS.gguf")
    dst_gguf = out_dir / dst_name
    p_stats = stream_export_patched_gguf(model, src_gguf, dst_gguf)
    _patch_gguf_file_type_inplace(dst_gguf, file_type=19)
    dst_bytes = int(dst_gguf.stat().st_size)
    assert dst_bytes <= max_gguf_bytes, f"Exported GRPO GGUF {dst_bytes} > {max_gguf_bytes}"

    del model, iq_sub_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18974)
    if "top1_matches" not in verify_res and "matches" in verify_res:
        verify_res["top1_matches"] = verify_res["matches"]

    sum_path = out_dir / "e22_grpo_scale_summary.json"
    def _write_grpo_sum(smk: Dict[str, Any], g_ok: bool, kg: Dict[str, Any], smk_st: str) -> None:
        payload = {
            "stage": "e22_grpo_scale",
            "smoke_status": smk_st,
            "src_gguf": str(src_gguf),
            "dst_gguf": str(dst_gguf),
            "dst_bytes": dst_bytes,
            "dst_gib": round(dst_bytes / (1024**3), 5),
            "step0_max_ratio_dev": step0_max_dev,
            "rollout_stats": rollout_stats,
            "best_step": best_step,
            "init_val128": init_val128,
            "final_val128": final_val128,
            "init_val_long_2048": init_val_long,
            "final_val_long_2048": final_val_long,
            "patch_stats": p_stats,
            "verify_logits": verify_res,
            "smoke": smk,
            "kill_gates_passed": bool(g_ok),
            "kill_gates": kg,
            "history": history,
            "wall_s": round(time.time() - t0, 2),
        }
        tmp_p = sum_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_p, sum_path)

    if deadline_ts - time.time() < 240.0:
        smoke_res: Dict[str, Any] = {"skipped": True, "reason": "deadline", "total_loops": None, "total_truncs": None, "pass": False}
        smoke_status = "skipped_deadline"
    else:
        pre_smk: Dict[str, Any] = {"skipped": False, "status": "running", "total_loops": None, "total_truncs": None, "pass": False}
        pre_ok, pre_kg = check_e20_kill_gates(
            final_val128, u_val128, verify_res=verify_res, smoke_res=pre_smk,
            gguf_bytes=dst_bytes, output_norm_ratio=out_norm_ratio,
            beta_floors=beta_floors_dict, beta_upper=beta_upper, max_gguf_bytes=max_gguf_bytes,
        )
        _write_grpo_sum(pre_smk, pre_ok, pre_kg, "running")
        smoke_res = run_e20_hard_smoke(
            str(dst_gguf),
            llama_server_bin=str(_find_bin("llama-server")),
            out_dir=str(out_dir / "hard_smoke"),
            bench_cache_dir=str(cache_dir),
            seed=seed,
            deadline_ts=deadline_ts,
            port=18975,
            parallel=64,
        )
        smoke_status = "passed" if smoke_res.get("pass") is True else "failed"
    gates_ok, kill_gates = check_e20_kill_gates(
        final_val128, u_val128, verify_res=verify_res, smoke_res=smoke_res,
        gguf_bytes=dst_bytes, output_norm_ratio=out_norm_ratio,
        beta_floors=beta_floors_dict, beta_upper=beta_upper, max_gguf_bytes=max_gguf_bytes,
    )
    _write_grpo_sum(smoke_res, gates_ok, kill_gates, smoke_status)
    print(f"[e22-grpo] COMPLETE in {round(time.time() - t0, 2)}s | best_step={best_step} | KILL_GATES={gates_ok} ({kill_gates['n_passed']}/8)", flush=True)


def register_e22_parsers(subparsers: Any) -> None:
    """Register `e22-hazard-cache` and `e22-grpo-scale` subcommands on run_sprint."""
    p_hz = subparsers.add_parser("e22-hazard-cache")
    p_hz.add_argument("--out", "--out-dir", dest="out", required=True)
    p_hz.add_argument("--prep-dir", default="/results/e19_prep_v3_gpu")
    p_hz.add_argument("--onpolicy-dir", default="")
    p_hz.add_argument("--longcot-dir", default="")
    p_hz.add_argument("--val-long-dir", default="")
    p_hz.add_argument("--bf16-dir", default="/results/cache/glimmer_ggufs")
    p_hz.add_argument("--cache", default="/results/cache")
    p_hz.set_defaults(func=cmd_e22_hazard_cache)

    p_gr = subparsers.add_parser("e22-grpo-scale")
    p_gr.add_argument("--out", "--out-dir", dest="out", required=True)
    p_gr.add_argument("--prep-dir", default="/results/e19_prep_v3_gpu")
    p_gr.add_argument("--src-gguf", required=True)
    p_gr.add_argument("--onpolicy-dir", default="")
    p_gr.add_argument("--longcot-dir", default="")
    p_gr.add_argument("--val-long-dir", default="")
    p_gr.add_argument("--hazard-cache-dir", default="")
    p_gr.add_argument("--ood-suite", default="/results/e21_ood_suite_v1/suite.json")
    p_gr.add_argument("--unsloth-gguf", default="/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf")
    p_gr.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p_gr.add_argument("--cache", default="/results/cache")
    p_gr.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-v2-3B-IQ2_XXS.gguf")
    p_gr.add_argument("--steps", type=int, default=24)
    p_gr.add_argument("--group-size", type=int, default=6)
    p_gr.add_argument("--n-math-prompts", type=int, default=128)
    p_gr.add_argument("--n-code-prompts", type=int, default=64)
    p_gr.add_argument("--max-rollout-tokens", type=int, default=2048)
    p_gr.add_argument("--beta-kl", type=float, default=0.35)
    p_gr.add_argument("--eps-clip", type=float, default=0.12)
    p_gr.add_argument("--lr-scale", type=float, default=5e-5)
    p_gr.add_argument("--lr-norm", type=float, default=1.5e-5)
    p_gr.add_argument("--scale-trust", type=float, default=0.08)
    p_gr.add_argument("--norm-trust", type=float, default=0.015)
    p_gr.add_argument("--beta-upper", type=float, default=0.994)
    p_gr.add_argument("--max-gguf-bytes", type=int, default=MAX_GGUF_BYTES_V2)
    p_gr.add_argument("--parallel", type=int, default=64)
    p_gr.add_argument("--port", type=int, default=18972)
    p_gr.add_argument("--seed", type=int, default=202622)
    p_gr.add_argument("--work-s", type=int, default=2340)
    p_gr.set_defaults(func=cmd_e22_grpo_scale)
